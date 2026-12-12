#!/usr/bin/env python3
"""Diagnose token prediction and executed action errors on fixed Can validation windows."""

import argparse
from collections import defaultdict
from pathlib import Path

import numpy as np

from robomimic_actions import DEFAULT_ACTION_SPEC, EXECUTE, action_spec
from robomimic_bar_fitcheck import (
    DEFAULT_ORIENTATION_ENCODING, DEFAULT_STATE_PROMPT_FORMAT, POSITION_OFFSET,
    Windows, bar_inputs, checked_tokens, decoded_actions,
)
from robomimic_can_bar_eval import checked_bar_run, load_bar_models
from robomimic_can_codec_eval import ARM_AXES
from robomimic_can_replay import FULL, lock_output, sha256, write_json


ACTION_AXES = (*ARM_AXES, "gripper")
def validation_windows(keys, per_demo):
    by_demo = defaultdict(list)
    for index, (_, demo, _) in enumerate(keys):
        by_demo[demo].append(index)
    return [indices[i] for indices in by_demo.values()
            for i in np.linspace(0, len(indices) - 1, min(per_demo, len(indices)), dtype=int)]


def action_metrics(reference, reconstructed, spec=DEFAULT_ACTION_SPEC):
    error = np.square(reconstructed.astype(np.float64) - reference)
    executed = error[:, :EXECUTE]
    metrics = dict(rmse_8=float(np.sqrt(executed.mean())), rmse_xyz_8=float(np.sqrt(executed[..., :3].mean())),
                   rmse_per_axis_8=dict(zip(ACTION_AXES, np.sqrt(executed.mean(axis=(0, 1))).tolist())),
                   gripper_sign_accuracy_8=float((np.sign(reconstructed[:, :EXECUTE, 6])
                                                   == np.sign(reference[:, :EXECUTE, 6])).mean()))
    if spec.horizon != EXECUTE:
        metrics[f"rmse_{spec.horizon}"] = float(np.sqrt(error.mean()))
    return metrics


def block_ce(logits, target, key, mode, spec=DEFAULT_ACTION_SPEC):
    import torch
    import torch.nn.functional as F

    logits = logits.float()
    if logits.shape != (1, spec.tokens, spec.vocab) or not torch.isfinite(logits).all():
        raise FloatingPointError(f"Invalid {mode} logits for {key}")
    ce = F.cross_entropy(logits[0], target[0], reduction="none")
    return ce.view(spec.blocks, spec.block_size).mean(dim=1).cpu().numpy()


def replace_one_block(oracle, greedy, spec=DEFAULT_ACTION_SPEC):
    variants = np.tile(greedy, (spec.blocks, 1))
    for block in range(spec.blocks):
        indices = slice(block * spec.block_size, (block + 1) * spec.block_size)
        variants[block, indices] = oracle[indices]
    return variants


def summarize(rows, spec=DEFAULT_ACTION_SPEC):
    oracle = np.stack([row["oracle_tokens"] for row in rows]).reshape(-1, spec.blocks, spec.block_size)
    gold_prefix = np.stack([row["gold_prefix_tokens"] for row in rows]).reshape(oracle.shape)
    greedy = np.stack([row["greedy_tokens"] for row in rows]).reshape(oracle.shape)
    gold_ce = np.stack([row["gold_prefix_ce"] for row in rows]).mean(axis=0)
    greedy_ce = np.stack([row["greedy_ce"] for row in rows]).mean(axis=0)
    truth = np.stack([row["actions"] for row in rows])
    decoded = np.stack([row["decoded"] for row in rows]).transpose(1, 0, 2, 3)
    oracle_actions, gold_prefix_actions, greedy_actions, *substituted = decoded
    token_metrics = [dict(block=i + 1, gold_prefix_ce=float(gold_ce[i]), greedy_ce=float(greedy_ce[i]),
                          gold_prefix_accuracy=float((gold_prefix[:, i] == oracle[:, i]).mean()),
                          greedy_accuracy=float((greedy[:, i] == oracle[:, i]).mean()),
                          gold_prefix_greedy_agreement=float((gold_prefix[:, i] == greedy[:, i]).mean()))
                     for i in range(spec.blocks)]
    commands = dict(oracle=action_metrics(truth, oracle_actions, spec),
                    gold_prefix=action_metrics(truth, gold_prefix_actions, spec),
                    greedy=action_metrics(truth, greedy_actions, spec),
                    greedy_vs_oracle=action_metrics(oracle_actions, greedy_actions, spec))
    substitutions = []
    for block, predictions in enumerate(substituted, 1):
        metrics = action_metrics(truth, predictions, spec)
        substitutions.append(dict(block=block, **metrics,
                                  xyz_improvement_8=commands["greedy"]["rmse_xyz_8"] - metrics["rmse_xyz_8"]))
    return dict(windows=len(rows), tokens=token_metrics, commands=commands, oracle_block_substitutions=substitutions)


def diagnose(args):
    import torch

    train, weights = checked_bar_run(args.run)
    if args.out.resolve() == weights.resolve():
        raise SystemExit("Use a separate output path for the BAR diagnostic report")
    task = train.get("task", "can")
    spec = action_spec(train)
    windows = Windows({task: args.dataset}, train["seed"],
                      orientation_encoding=train.get("orientation_encoding", DEFAULT_ORIENTATION_ENCODING),
                      state_prompt_format=train.get("state_prompt_format", DEFAULT_STATE_PROMPT_FORMAT),
                      spec=spec, window_horizon=train.get("window_horizon", spec.horizon))
    cache_path = args.run / "labels.npz"
    if (windows.digests[task] != train["dataset_sha256"] or windows.episode_splits[task] != train["episode_splits"]
            or sha256(cache_path) != train["labels_sha256"]):
        raise SystemExit("BAR diagnostics require the frozen HDF5, episode split and label cache from training")
    windows.center = np.asarray(train["state_center"], dtype=np.float32)
    windows.scale = np.asarray(train["state_scale"], dtype=np.float32)
    keys = windows.splits["valid"]
    with np.load(cache_path, allow_pickle=False) as cache:
        oracle_labels = checked_tokens(cache["valid"], len(keys), spec)
    selected = validation_windows(keys, args.windows_per_demo)
    demos = {keys[index][1] for index in selected}
    model, processor, codec, device, dtype = load_bar_models(args, train, weights)
    report = dict(status="incomplete", train_sha256=sha256(args.run / "train.json"),
                  checkpoint_sha256=train["best"]["weights_sha256"], step=train["best"]["step"],
                  dataset_sha256=train["dataset_sha256"], labels_sha256=train["labels_sha256"],
                  horizon=spec.horizon, execute=spec.execute, action_spec=spec.as_dict(), device=str(device),
                  selection=[dict(demo=keys[index][1], step=keys[index][2]) for index in selected])
    write_json(args.out, report)
    print(f"Diagnosing {len(selected)} windows from {len(demos)} validation demos", flush=True)

    rows = []
    rows_by_demo = defaultdict(list)
    with torch.no_grad():
        for count, index in enumerate(selected, 1):
            key = keys[index]
            actions, prompts, images = windows.batch([key])
            inputs = bar_inputs(processor, prompts, images, device, dtype)
            oracle = oracle_labels[index:index + 1]
            target = torch.as_tensor(oracle, device=device)
            with torch.autocast("cuda", dtype=dtype):
                output = model(**inputs, labels=target, return_dict=True, random_position_offset=False)
                greedy, greedy_logits = model.generate(**inputs, position_offset=POSITION_OFFSET, do_sample=False,
                                                       check_finite_logits=True, return_block_logits=True)
            gold_ce = block_ce(output.logits, target, key, "teacher-forced", spec)
            greedy_ce = block_ce(greedy_logits, target, key, "greedy", spec)
            gold_prefix = checked_tokens(output.logits.argmax(dim=-1).cpu().numpy(), 1, spec)
            greedy = checked_tokens(greedy.cpu().numpy(), 1, spec)
            substitutions = replace_one_block(oracle[0], greedy[0], spec)
            decoded = decoded_actions(codec, np.concatenate((oracle, gold_prefix, greedy, substitutions)), train["embodiment"], spec)
            row = dict(oracle_tokens=oracle[0], gold_prefix_tokens=gold_prefix[0], greedy_tokens=greedy[0],
                       gold_prefix_ce=gold_ce, greedy_ce=greedy_ce, actions=actions[0], decoded=decoded)
            rows.append(row)
            rows_by_demo[key[1]].append(row)
            if count == 1 or count % 20 == 0 or count == len(selected):
                print(f"{count}/{len(selected)} {key[1]} step={key[2]}", flush=True)

    total = summarize(rows, spec)
    report.update(status="completed", aggregate=total,
                  by_demo={demo: summarize(rows, spec) for demo, rows in rows_by_demo.items()})
    write_json(args.out, report)
    for block in total["tokens"]:
        print(f"Block {block['block']}: gold-prefix CE={block['gold_prefix_ce']:.4f}, greedy CE={block['greedy_ce']:.4f}, "
              f"gold-prefix accuracy={block['gold_prefix_accuracy']:.2%}, "
              f"greedy accuracy={block['greedy_accuracy']:.2%}", flush=True)
    for name, metrics in total["commands"].items():
        print(f"{name}: RMSE8={metrics['rmse_8']:.5f}, xyz={metrics['rmse_xyz_8']:.5f}, "
              f"gripper signs={metrics['gripper_sign_accuracy_8']:.2%}", flush=True)
    for item in total["oracle_block_substitutions"]:
        print(f"Replace block {item['block']}: RMSE8={item['rmse_8']:.5f}, xyz={item['rmse_xyz_8']:.5f}, "
              f"xyz reduction vs greedy={item['xyz_improvement_8']:+.5f}", flush=True)
    print(f"Saved {args.out}", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", required=True, type=Path)
    parser.add_argument("--dataset", type=Path, default=FULL)
    parser.add_argument("--out", type=Path)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--windows-per-demo", type=int, default=8)
    args = parser.parse_args()
    args.profile = "v100"
    if not args.device.startswith("cuda:") or args.windows_per_demo < 1:
        parser.error("Expected an explicit CUDA device and a positive number of windows per demo")
    if args.out is None:
        args.out = args.run / "diagnostics.json"
    inputs = [args.dataset, *(args.run / name for name in ("train.json", "bar_weights.pt", "labels.npz", "replay_bc50.json"))]
    if args.out.resolve() in {path.resolve() for path in inputs}:
        parser.error("Use a separate output path for the diagnostic report")
    with lock_output(args.out):
        diagnose(args)


if __name__ == "__main__":
    main()
