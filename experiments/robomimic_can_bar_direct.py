#!/usr/bin/env python3
"""Fit a direct action head on frozen Can BAR features and replay paired starts."""

import argparse
import json
from pathlib import Path

import numpy as np
import torch
from torch import nn

from robomimic_actions import DIM, EXECUTE, action_spec, simulator_actions
from robomimic_bar_fitcheck import DEFAULT_ORIENTATION_ENCODING, DEFAULT_STATE_PROMPT_FORMAT, POSITION_OFFSET, Windows, bar_inputs
from robomimic_can_bar_diagnose import action_metrics, validation_windows
from robomimic_can_bar_eval import (
    ChunkPolicy, checked_bar_run, evaluate_policy, evaluation_plan, load_bar_models, reference_bank,
)
from robomimic_can_replay import FULL, lock_output, sha256, write_json


def first_block(model, inputs, dtype):
    with torch.no_grad(), torch.autocast("cuda", dtype=dtype):
        features = model.first_block_features(**inputs, position_offset=POSITION_OFFSET)
    if not torch.isfinite(features).all():
        raise FloatingPointError("Nonfinite frozen BAR features")
    return features.float()


class DirectChunkPolicy(ChunkPolicy):
    def __init__(self, model, processor, head, train, device, dtype):
        super().__init__(model, processor, None, train, device, dtype)
        self.head = head

    def predict_chunk(self, inputs):
        actions = self.head(first_block(self.model, inputs, self.dtype))[0]
        return simulator_actions(actions.cpu().numpy())


def extract(model, processor, windows, keys, device, dtype, split):
    features, targets = [], []
    for i, key in enumerate(keys, 1):
        actions, prompts, images = windows.batch([key])
        inputs = bar_inputs(processor, prompts, images, device, dtype)
        features.append(first_block(model, inputs, dtype)[0].cpu())
        targets.append(torch.from_numpy(actions[0, :EXECUTE]))
        if i % 100 == 0 or i == len(keys):
            print(f"Cached {split} features: {i}/{len(keys)}", flush=True)
    return torch.stack(features).to(device), torch.stack(targets).to(device)


def fit_head(args, setup, model, processor, head, device, dtype, head_path, report, baseline):
    spec = action_spec(setup)
    windows = Windows({"can": args.dataset}, setup["seed"],
                      orientation_encoding=setup.get("orientation_encoding", DEFAULT_ORIENTATION_ENCODING),
                      state_prompt_format=setup.get("state_prompt_format", DEFAULT_STATE_PROMPT_FORMAT),
                      spec=spec, window_horizon=setup.get("window_horizon", spec.horizon))
    if (windows.digests["can"] != setup["dataset_sha256"]
            or windows.episode_splits["can"] != setup["episode_splits"]):
        raise SystemExit("The direct head requires the parent BAR dataset and episode split")
    windows.center = np.asarray(setup["state_center"], dtype=np.float32)
    windows.scale = np.asarray(setup["state_scale"], dtype=np.float32)
    keys = {split: [windows.splits[split][i] for i in validation_windows(windows.splits[split], count)]
            for split, count in (("train", 16), ("valid", 8))}
    valid_selection = [dict(demo=demo, step=t) for _, demo, t in keys["valid"]]
    if baseline.get("selection") != valid_selection:
        raise SystemExit("The token BAR diagnostic must use the same checkpoint and validation windows")
    report.update(status="incomplete", selections=keys, evaluations=[],
                  token_bar_validation=baseline["aggregate"]["commands"]["greedy"])
    write_json(args.out / "train.json", report)
    train_x, train_y = extract(model, processor, windows, keys["train"], device, dtype, "train")
    valid_x, valid_y = extract(model, processor, windows, keys["valid"], device, dtype, "validation")

    optimizer = torch.optim.AdamW(head.parameters(), lr=1e-3)
    criterion = nn.SmoothL1Loss(beta=0.1)
    for step in range(1, args.steps + 1):
        indices = torch.randint(len(train_x), (64,), device=device)
        optimizer.zero_grad(set_to_none=True)
        loss = criterion(head(train_x[indices]), train_y[indices])
        if not torch.isfinite(loss):
            raise FloatingPointError("Nonfinite direct action loss")
        loss.backward()
        optimizer.step()
        if step == 1 or step % 100 == 0 or step == args.steps:
            with torch.no_grad():
                predictions = simulator_actions(head(valid_x).cpu().numpy())
            metrics = action_metrics(valid_y.cpu().numpy(), predictions)
            metrics.pop("rmse_20")  # The direct head predicts only the eight executed commands.
            row = dict(step=step, train_loss=float(loss.detach()), validation=metrics)
            report["evaluations"].append(row)
            if "best" not in report or metrics["rmse_8"] < report["best"]["validation"]["rmse_8"]:
                tmp = head_path.with_suffix(".tmp")
                torch.save(head.state_dict(), tmp)
                tmp.replace(head_path)
                report["best"] = dict(row, head_sha256=sha256(head_path))
            write_json(args.out / "train.json", report)
            print(f"Head {step}/{args.steps}: train loss {row['train_loss']:.5f}, "
                  f"validation RMSE8 {metrics['rmse_8']:.5f}, xyz {metrics['rmse_xyz_8']:.5f}", flush=True)
    report["status"] = "completed"
    write_json(args.out / "train.json", report)


def run(args):
    setup, weights = checked_bar_run(args.bar_run)
    if setup.get("task", "can") != "can":
        raise SystemExit("The direct action pilot expects a Can BAR checkpoint")
    bank, horizon, versions = reference_bank(args.bc_report, args.count, setup["env_metadata"])
    reference = json.loads(args.bar_replay.read_text(encoding="utf-8"))
    parent_sha = setup["best"]["weights_sha256"]
    parent_train_sha = sha256(args.bar_run / "train.json")
    starts = [(row["seed"], row["state_sha256"]) for row in bank]
    if (reference.get("status") != "completed" or reference["plan"]["horizon"] != horizon
            or reference["plan"]["simulator_versions"] != versions
            or reference["plan"]["checkpoint_sha256"] != parent_sha
            or reference["plan"].get("train_sha256") != parent_train_sha
            or reference["plan"].get("execute", EXECUTE) != EXECUTE
            or [(row["seed"], row["state_sha256"]) for row in reference["episodes"]][:len(bank)] != starts):
        raise SystemExit("The token BAR replay must use the parent checkpoint, training manifest and starts")
    baseline = json.loads(args.bar_diagnostics.read_text(encoding="utf-8"))
    diagnostic_train_sha = baseline.get("train_sha256", baseline.get("train_report_sha256"))
    if (baseline.get("status") != "completed" or diagnostic_train_sha != parent_train_sha
            or baseline.get("checkpoint_sha256") != parent_sha
            or baseline.get("dataset_sha256") != setup["dataset_sha256"]):
        raise SystemExit("The token BAR diagnostic must use the parent checkpoint and training manifest")

    torch.manual_seed(args.seed)
    model, processor, _, device, dtype = load_bar_models(args, setup, weights)
    model.requires_grad_(False)
    head = nn.Sequential(nn.Linear(model.action_lm_head.in_features, 32), nn.GELU(), nn.Flatten(1),
                         nn.Linear(model.block_size * 32, 128), nn.GELU(),
                         nn.Linear(128, EXECUTE * DIM), nn.Unflatten(1, (EXECUTE, DIM))).to(device)
    head_path = args.out / "direct_head.pt"
    report_path = args.out / "train.json"
    settings = dict(parent_train_sha256=parent_train_sha, parent_weights_sha256=parent_sha,
                    dataset_sha256=setup["dataset_sha256"], steps=args.steps, seed=args.seed, execute=EXECUTE,
                    baseline_diagnostics_sha256=sha256(args.bar_diagnostics))
    report = json.loads(report_path.read_text(encoding="utf-8")) if report_path.exists() else dict(settings=settings)
    if report["settings"] != settings:
        raise SystemExit(f"{report_path}: settings differ from the existing direct action run")
    if report.get("status") != "completed":
        report = dict(settings=settings)
        fit_head(args, setup, model, processor, head, device, dtype, head_path, report, baseline)
    head_sha = sha256(head_path)
    if head_sha != report["best"]["head_sha256"]:
        raise SystemExit("The direct head checkpoint failed SHA-256 verification")
    head.load_state_dict(torch.load(head_path, map_location=device, weights_only=True))
    policy = DirectChunkPolicy(model, processor, head.eval(), setup, device, dtype)
    plan = evaluation_plan(bank, horizon, device, torch.cuda.get_device_name(device), head_sha,
                           report_path, sha256(args.bc_report), versions)
    plan.update(parent_weights_sha256=parent_sha, token_replay_sha256=sha256(args.bar_replay))
    rollout = evaluate_policy(policy, setup["env_metadata"], bank, plan, args.out / "replay_dev.json", compare_bc=True)
    baseline = [bool(row["success"]) for row in reference["episodes"][:len(bank)]]
    current = [bool(row["success"]) for row in rollout["episodes"]]
    result = dict(count=len(bank), direct_successes=sum(current), token_bar_successes=sum(baseline),
                  bc_successes=rollout["bc_successes"], wins=sum(a and not b for a, b in zip(current, baseline)),
                  losses=sum(b and not a for a, b in zip(current, baseline)))
    write_json(args.out / "comparison.json", result)
    print(f"Direct action vs token BAR: {result}", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("bar-run", "bar-diagnostics", "bar-replay", "bc-report", "out"):
        parser.add_argument(f"--{name}", type=Path, required=True)
    parser.add_argument("--dataset", type=Path, default=FULL)
    parser.add_argument("--device", default="cuda:1")
    parser.add_argument("--count", type=int, default=32)
    parser.add_argument("--steps", type=int, default=2000)
    parser.add_argument("--seed", type=int, default=101)
    args = parser.parse_args()
    args.profile = "v100"
    if not args.device.startswith("cuda:") or min(args.count, args.steps) < 1:
        parser.error("Expected an explicit CUDA device and positive steps and rollout count")
    if args.out.resolve() == args.bar_run.resolve():
        parser.error("Use a separate output directory for the direct head")
    with lock_output(args.out / "train.json"):
        run(args)


if __name__ == "__main__":
    main()
