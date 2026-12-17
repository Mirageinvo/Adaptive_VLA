#!/usr/bin/env python3
"""Fit K-26 tree and flat action heads on Can/PH or Square/PH and replay paired starts."""

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np

import k21_model
import k26_model
from robomimic_tasks import TASKS, task_paths
from robomimic_actions import DEFAULT_ACTION_SPEC, DIM, EXECUTE, HORIZON, action_spec, simulator_actions
from robomimic_bar_fitcheck import (
    DEFAULT_ORIENTATION_ENCODING, DEFAULT_STATE_PROMPT_FORMAT, POSITION_OFFSET, Windows, bar_inputs,
)
from robomimic_can_bar_eval import (
    ChunkPolicy, checked_bar_run, evaluation_plan, load_bar_models, restore_trainable, seeded_bank,
)
from robomimic_can_bar_train import checkpoint_sr, save_trainable
from robomimic_can_replay import FULL, SQUARE_ROOT, lock_output, sha256, write_json


MODEL_SOURCES = ("k26_model.py", "k26_attention.py", "k22_model.py", "k21_model.py", "k21_tree.py", "k16_models.py")
DATASETS = {task: task_paths(task)[0] / "full_image.hdf5" for task in TASKS}


def build_policy(args, base, mode, seed, *, model_builder=k26_model.build, policy_type=None):
    import torch

    parent, weights = checked_bar_run(base)
    if parent.get("task") not in DATASETS or action_spec(parent) != DEFAULT_ACTION_SPEC:
        raise SystemExit("Expected a supported single-arm BAR checkpoint with a 20-command horizon and a three-block codec")
    bar, processor, _, device, dtype = load_bar_models(args, parent, weights)
    lora = [p for p in bar.vlm.text_model.parameters() if p.requires_grad]
    keep = [0, 1, 2, 6, 7]
    shift = np.asarray(parent["state_center"], dtype=np.float32)[keep]
    scale = np.asarray(parent["state_scale"], dtype=np.float32)[keep]
    model = model_builder(torch)["make"](mode, bar, -np.ones(6), np.ones(6), shift, scale,
                                        lora=False, checkpoint=True, seed=seed).to(device)
    for param in lora:
        param.requires_grad_(True)
    return (policy_type or TreePolicy)(model, processor, None, parent, device, dtype), parent


class TreePolicy(ChunkPolicy):
    def rollout_metadata(self):
        return dict(policy_mode=self.model.mode, action_output="continuous_actions", plan_horizon=HORIZON)

    def forward(self, inputs, state):
        import torch

        with torch.autocast(self.device.type, dtype=self.dtype, enabled=self.device.type == "cuda"):
            return self.model(inputs, POSITION_OFFSET, k21_model.state11(state))

    def counter_problems(self):
        return k26_model.counters_problems(self.model.mode, self.model.counters)

    def plan_chunk(self, inputs, state):
        import torch

        with torch.no_grad():
            output = self.forward(inputs, state[None])
        problems = self.counter_problems()
        if problems:
            raise RuntimeError(f"Invalid action head execution counts: {problems}")
        arm, logits = output["arm"], output["grip_logit"]
        if arm.shape != (1, HORIZON, DIM - 1) or logits.shape != (1, HORIZON):
            raise RuntimeError("The action head returned an invalid action shape")
        if not torch.isfinite(logits).all():
            raise FloatingPointError("Nonfinite gripper logits")
        grip = torch.where(logits > 0, 1.0, -1.0).float()
        return simulator_actions(torch.cat((arm.float(), grip[..., None]), -1)[0].cpu().numpy())


def window_inputs(policy, windows, split, index):
    import torch

    actions, prompts, images, states = windows.batch([windows.splits[split][index]], include_state=True)
    inputs = bar_inputs(policy.processor, prompts, images, policy.device, policy.dtype)
    return inputs, states, torch.as_tensor(actions, device=policy.device)


def batch_loss(policy, windows, split, index):
    import torch

    inputs, states, target = window_inputs(policy, windows, split, index)
    output = policy.forward(inputs, states)
    loss = k21_model.loss_fn(torch, output, target)[0].mean()
    if not torch.isfinite(loss):
        raise FloatingPointError("Nonfinite action head training loss")
    return loss


def model_hashes():
    return {name: sha256(Path(__file__).with_name(name)) for name in MODEL_SOURCES}


def rollout_bank(parent, reference, seed_start, count):
    if reference is None:
        bank, horizon, versions = seeded_bank(seed_start, count, parent["env_metadata"])
        return bank, horizon, versions, None
    payload = reference.read_bytes()
    j = json.loads(payload)
    plan, rows = j["plan"], j["episodes"]
    seeds = [row["seed"] for row in rows]
    if not seeds:
        raise SystemExit(f"{reference}: expected at least one evaluated start")
    _, horizon, versions = seeded_bank(seeds[0], count, parent["env_metadata"])
    if (j["status"] != "completed" or count > len(rows) or plan["seeds"] != seeds
            or len({row["state_sha256"] for row in rows}) != len(rows)
            or plan["horizon"] != horizon or plan.get("plan_horizon", HORIZON) != HORIZON
            or plan.get("execute", EXECUTE) != EXECUTE
            or plan.get("temporal_ensemble", False) or action_spec(plan) != DEFAULT_ACTION_SPEC
            or plan["simulator_versions"] != versions):
        raise SystemExit(f"{reference}: expected a completed comparable rollout")
    bank = [dict(seed=row["seed"], state_sha256=row["state_sha256"]) for row in rows[:count]]
    return bank, horizon, versions, dict(j, report_sha256=hashlib.sha256(payload).hexdigest())


def replay(policy, parent, snapshot, bank_info, out):
    import torch

    bank, horizon, versions, reference = bank_info
    plan = evaluation_plan(bank, horizon, policy.device, torch.cuda.get_device_name(policy.device),
                           snapshot["weights_sha256"], snapshot["manifest"], None, versions)
    plan["reference_weights_sha256"] = None if reference is None else reference["plan"]["checkpoint_sha256"]
    plan["reference_report_sha256"] = None if reference is None else reference["report_sha256"]
    with lock_output(out):
        result = checkpoint_sr(policy, parent["env_metadata"], bank, plan, out, compare_bc=False)
        summary = dict(successes=result["successes"], scenes=len(bank), chunk_ms_p50=result["chunk_ms_p50"],
                       chunk_ms_p95=result["chunk_ms_p95"])
        if reference is not None:
            pairs = list(zip(result["episodes"], reference["episodes"]))
            wins = sum(a["success"] and not b["success"] for a, b in pairs)
            losses = sum(b["success"] and not a["success"] for a, b in pairs)
            paired = dict(wins=wins, losses=losses, delta_sr=(wins - losses) / len(bank),
                          reference_successes=sum(b["success"] for _, b in pairs))
            summary.update(paired)
            result.update(paired)
            write_json(out, result)
    return summary


def matched_windows(parent, dataset):
    task = parent["task"]
    windows = Windows({task: dataset or DATASETS[task]}, parent["seed"],
                      orientation_encoding=parent.get("orientation_encoding", DEFAULT_ORIENTATION_ENCODING),
                      state_prompt_format=parent.get("state_prompt_format", DEFAULT_STATE_PROMPT_FORMAT),
                      window_horizon=parent.get("window_horizon", HORIZON))
    counts = {name: len(rows) for name, rows in windows.splits.items()}
    if (windows.digests[task] != parent["dataset_sha256"]
            or windows.episode_splits[task] != parent["episode_splits"] or counts != parent["window_counts"]
            or windows.center.tolist() != parent["state_center"] or windows.scale.tolist() != parent["state_scale"]):
        raise SystemExit(f"{task}: training frames or preprocessing differ from the parent BAR")
    return windows, counts


def train(args):
    import torch

    manifest = args.out / "train.json"
    if manifest.exists():
        raise SystemExit(f"{manifest}: choose a fresh training directory")
    torch.manual_seed(args.seed)
    policy, parent = build_policy(args, args.base_run, args.mode, args.seed)
    task = parent["task"]
    base_manifest = args.base_run / "train.json"
    windows, counts = matched_windows(parent, args.dataset)
    reference_name = "replay_bc32.json" if task == "can" else "replay_dev32.json"
    reference = args.reference or args.base_run / reference_name
    bank_info = rollout_bank(parent, reference, None, args.sr_count) if args.sr_count else None
    if bank_info is not None and bank_info[3]["plan"]["checkpoint_sha256"] != parent["best"]["weights_sha256"]:
        raise SystemExit("Development replay belongs to a different BAR checkpoint")

    params = [p for p in policy.model.parameters() if p.requires_grad]
    optimizer = torch.optim.AdamW(params, lr=args.lr)
    scaler = torch.amp.GradScaler("cuda", init_scale=256, enabled=policy.dtype == torch.float16)
    rng = np.random.default_rng(args.seed)
    valid = np.linspace(0, counts["valid"] - 1, min(args.val_windows, counts["valid"]), dtype=int)
    report = dict(status="incomplete", task=task, mode=args.mode, base_run=str(args.base_run.resolve()),
                  **policy.rollout_metadata(), execute=policy.execute,
                  base_train_sha256=sha256(base_manifest), base_weights_sha256=parent["best"]["weights_sha256"],
                  dataset_sha256=parent["dataset_sha256"], seeds=None if bank_info is None else [x["seed"] for x in bank_info[0]],
                  seed=args.seed, steps=args.steps, lr=args.lr, accumulation=args.accumulate, weights="tree_weights.pt",
                  model_sha256=model_hashes(), trainable_parameters=sum(p.numel() for p in params),
                  window_counts=counts, valid_windows=[windows.splits["valid"][i] for i in valid],
                  dtype=str(policy.dtype), evaluations=[])
    write_json(manifest, report)
    print(f"{task.capitalize()} {args.mode}: {report['trainable_parameters']:,} trainable parameters", flush=True)

    model = policy.model.train()
    model.bar.vlm.vision_model.eval()
    step, retries = 0, 0
    best = None
    while step < args.steps:
        if retries == 0:
            batch = rng.integers(counts["train"], size=args.accumulate)
        optimizer.zero_grad(set_to_none=True)
        losses = []
        for i in batch:
            loss = batch_loss(policy, windows, "train", i)
            scaler.scale(loss / args.accumulate).backward()
            losses.append(loss.detach())
        scaler.unscale_(optimizer)
        norm = torch.nn.utils.clip_grad_norm_(params, 1.0)
        if not torch.isfinite(norm):
            if retries >= 12 or not scaler.is_enabled():
                raise FloatingPointError("Nonfinite action head gradients")
            scaler.update(new_scale=scaler.get_scale() / 2)
            retries += 1
            print(f"Skipped FP16 update at step {step + 1}", flush=True)
            continue
        scaler.step(optimizer)
        scaler.update()
        step += 1
        retries = 0
        if step <= 4 or step % 20 == 0 or step == args.steps:
            print(f"train {step}/{args.steps}: loss={torch.stack(losses).mean():.5f}, grad={norm:.4f}", flush=True)
        if step % args.checkpoint_every != 0 and step != args.steps:
            continue

        model.eval()
        with torch.no_grad():
            valid_loss = float(torch.stack([batch_loss(policy, windows, "valid", i) for i in valid]).mean())
        checkpoint = args.out / "checkpoints" / f"step_{step:06d}"
        checkpoint.mkdir(parents=True)
        weights = checkpoint / report["weights"]
        save_trainable(model, weights)
        snapshot = dict(report, status="completed", step=step, valid_loss=valid_loss, weights_sha256=sha256(weights))
        checkpoint_manifest = checkpoint / "train.json"
        write_json(checkpoint_manifest, snapshot)
        row = dict(step=step, valid_loss=valid_loss, checkpoint=str(checkpoint.relative_to(args.out)))
        if bank_info is not None:
            replay_path = checkpoint / f"replay_dev{args.sr_count}.json"
            row.update(replay(policy, parent, dict(snapshot, manifest=checkpoint_manifest),
                              bank_info, replay_path))
        score = (-row.get("successes", 0), valid_loss)
        if best is None or score < best:
            best, report["best"] = score, row
        report["evaluations"].append(row)
        write_json(manifest, report)
        print(f"checkpoint {step}: {row}", flush=True)
        model.train()
        model.bar.vlm.vision_model.eval()

    report["status"] = "completed"
    write_json(manifest, report)


def checked_tree_run(run):
    manifest = run / "train.json"
    snapshot = json.loads(manifest.read_text(encoding="utf-8"))
    base = Path(snapshot["base_run"])
    weights = run / snapshot["weights"]
    if (snapshot["status"] != "completed" or snapshot["model_sha256"] != model_hashes()
            or sha256(base / "train.json") != snapshot["base_train_sha256"]
            or sha256(weights) != snapshot["weights_sha256"]):
        raise SystemExit("Action head checkpoint, parent or model sources have changed")
    return snapshot, base, weights


def load_tree_policy(args, snapshot, base, weights):
    policy, parent = build_policy(args, base, snapshot["mode"], snapshot["seed"])
    restore_trainable(policy.model, weights)
    policy.model.eval()
    return policy, parent


def evaluate(args):
    manifest = args.run / "train.json"
    snapshot, base, weights = checked_tree_run(args.run)
    protected = {weights.resolve(), manifest.resolve(), (base / "train.json").resolve()}
    if args.reference is not None:
        protected.add(args.reference.resolve())
    if args.out.resolve() in protected:
        raise SystemExit("Use a separate path for the evaluation report")
    policy, parent = load_tree_policy(args, snapshot, base, weights)
    bank = rollout_bank(parent, args.reference, args.seed_start, args.count)
    print(replay(policy, parent, dict(snapshot, manifest=manifest), bank, args.out), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)
    fit = sub.add_parser("train")
    fit.add_argument("--base-run", type=Path, required=True)
    fit.add_argument("--dataset", type=Path, help="Defaults to the full image dataset of the parent BAR task")
    fit.add_argument("--mode", choices=k26_model.MODES, default="parents_attn24")
    fit.add_argument("--reference", type=Path, help="Defaults to the parent checkpoint's dev32 replay")
    fit.add_argument("--seed", type=int, default=101)
    fit.add_argument("--steps", type=int, default=2000)
    fit.add_argument("--lr", type=float, default=3e-5)
    fit.add_argument("--accumulate", type=int, default=4)
    fit.add_argument("--checkpoint-every", type=int, default=1000)
    fit.add_argument("--val-windows", type=int, default=32)
    fit.add_argument("--sr-count", type=int, default=32)
    run = sub.add_parser("evaluate")
    run.add_argument("--run", type=Path, required=True, help="Exact checkpoint folder")
    run.add_argument("--count", type=int, default=32)
    bank = run.add_mutually_exclusive_group(required=True)
    bank.add_argument("--reference", type=Path)
    bank.add_argument("--seed-start", type=int)
    for stage in (fit, run):
        stage.add_argument("--out", type=Path, required=True)
        stage.add_argument("--device", default="cuda:0")
    args = parser.parse_args()
    args.profile = "v100"
    if not args.device.startswith("cuda:"):
        parser.error("Expected an explicit CUDA device")
    if args.command == "train":
        if (min(args.steps, args.accumulate, args.checkpoint_every, args.val_windows) < 1
                or not np.isfinite(args.lr) or args.lr <= 0 or args.sr_count < 0):
            parser.error("Invalid action head training settings")
        with lock_output(args.out / "train.json"):
            train(args)
    else:
        if args.count < 1 or (args.seed_start is not None and not 0 <= args.seed_start <= 2**32 - args.count):
            parser.error("Invalid rollout count or seed range")
        evaluate(args)


if __name__ == "__main__":
    main()
