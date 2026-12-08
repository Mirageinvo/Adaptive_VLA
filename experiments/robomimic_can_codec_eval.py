#!/usr/bin/env python3
"""Play recorded and ActionCodec-reconstructed Can/PH commands on paired starts."""

import argparse
import json
from pathlib import Path
import sys

import numpy as np

from robomimic_actions import CONTRACT, EXECUTE, HORIZON, codec_actions
from robomimic_bar_fitcheck import CODEC, checked_tokens, decoded_actions
from robomimic_can_replay import (
    CAN_SHA256, MINI, REPLAY_REPORT, REPORTS, SOURCE, checked_source, episode, lock_output,
    raw_replay, require_passed_replay, sha256, source_splits, write_json,
)


ARM_AXES = ("x", "y", "z", "rx", "ry", "rz")


def reconstruct(codec, actions, embodiment):
    starting_steps = np.arange(0, len(actions), EXECUTE)
    indices = starting_steps[:, None] + np.arange(HORIZON)
    valid = indices < len(actions)
    windows = np.zeros((len(indices), HORIZON, actions.shape[-1]), dtype=np.float32)
    windows[valid] = codec_actions(actions)[indices[valid]]
    labels = checked_tokens(codec.encode(windows, embodiment_ids=embodiment, padding_mask=valid),
                            len(windows))
    decoded = decoded_actions(codec, labels, embodiment)
    return decoded[:, :EXECUTE][valid[:, :EXECUTE]]


def hybrid_commands(recorded, decoded):
    decoded_arm = recorded.copy()
    decoded_arm[:, :6] = decoded[:, :6]
    decoded_gripper = recorded.copy()
    decoded_gripper[:, 6] = decoded[:, 6]
    return dict(decoded_arm=decoded_arm, decoded_gripper=decoded_gripper)


def arm_metrics(recorded, decoded):
    recorded = recorded[:, :6].astype(np.float64, copy=False)
    decoded = decoded[:, :6].astype(np.float64, copy=False)
    error = decoded - recorded
    rmse = np.sqrt(np.square(error).mean(axis=0))
    bias = error.mean(axis=0)
    raw_rms = np.sqrt(np.square(recorded).mean(axis=0))
    decoded_rms = np.sqrt(np.square(decoded).mean(axis=0))
    return {axis: dict(rmse=float(rmse[i]), bias=float(bias[i]),
                       raw_rms=float(raw_rms[i]), decoded_rms=float(decoded_rms[i]))
            for i, axis in enumerate(ARM_AXES)}


def analyze_arm(codec, embodiment, demos, names, report, path):
    recorded_chunks, decoded_chunks = [], []
    for index, name in enumerate(names, 1):
        actions = demos[name]["actions"][:]
        reconstructed = reconstruct(codec, actions, embodiment)
        recorded_chunks.append(actions[:, :6])
        decoded_chunks.append(reconstructed[:, :6])
        report["episodes"].append(dict(demo=name, steps=len(actions), axes=arm_metrics(actions, reconstructed)))
        write_json(path, report)
        print(f"{index}/{len(names)} {name}: {len(actions)} commands", flush=True)

    recorded = np.concatenate(recorded_chunks, axis=0)
    summary = arm_metrics(recorded, np.concatenate(decoded_chunks, axis=0))
    report.update(status="completed", steps=len(recorded), arm_errors=summary)
    write_json(path, report)
    for axis, row in summary.items():
        print(f"{axis}: RMSE {row['rmse']:.5f}, bias {row['bias']:+.5f}, "
              f"raw RMS {row['raw_rms']:.5f}, decoded RMS {row['decoded_rms']:.5f}", flush=True)
    print(f"Saved {path}", flush=True)


def load_codec_check(path, replay):
    doc = json.loads(path.read_text(encoding="utf-8"))
    if (doc.get("passed") is not True or doc.get("action_contract") != CONTRACT
            or doc.get("horizon") != HORIZON or doc.get("execute") != EXECUTE
            or doc.get("data", {}).get("can") != replay["mini_sha256"]):
        raise SystemExit(f"{path}: fitcheck must pass on the current Can mini dataset and action contract")
    codec_path = Path(doc["codec"]["snapshot"])
    if sha256(codec_path / "config.json") != doc["codec"]["config_sha256"]:
        raise SystemExit(f"{codec_path}: config SHA-256 changed since the fitcheck")
    return doc, codec_path


def summarize(rows, variant="decoded"):
    original = sum(r["raw"]["success"] for r in rows)
    decoded = sum(r[variant]["success"] for r in rows)
    wins = sum(r[variant]["success"] and not r["raw"]["success"] for r in rows)
    losses = sum(r["raw"]["success"] and not r[variant]["success"] for r in rows)
    return dict(count=len(rows), raw_successes=original, decoded_successes=decoded,
                wins=wins, losses=losses, retained_successes=original - losses,
                delta_sr=(wins - losses) / len(rows))


def run(args):
    write_json(args.out, {"status": "incomplete"})

    import torch

    replay = require_passed_replay(args.replay_report, args.mini, source_sha256=args.source_sha256)
    fit, path = load_codec_check(args.fitcheck, replay)
    device = torch.device(args.device)
    if device.type == "cuda":
        if not torch.cuda.is_available():
            raise SystemExit("CUDA is unavailable in the robomimic environment")
        torch.cuda.set_device(device)
    sys.path.insert(0, str(CODEC))
    from actioncodec import ActionCodec

    weights_sha256 = {p.name: sha256(p) for p in sorted(path.iterdir())
                      if p.is_file() and p.suffix in (".bin", ".safetensors")}
    codec = ActionCodec.from_pretrained(str(path)).to(device=device, dtype=torch.float32).eval()
    rows = []
    with checked_source(args.source, args.source_sha256) as (source, env_meta, digest):
        split, split_source = source_splits(source, args.seed)
        indices = np.linspace(0, len(split["valid"]) - 1, min(args.count, len(split["valid"])), dtype=int)
        names = [split["valid"][i] for i in indices]
        report = dict(status="incomplete", source_sha256=digest, replay=replay, fitcheck_sha256=sha256(args.fitcheck),
                      codec=fit["codec"], weights_sha256=weights_sha256, device=str(device),
                      gpu=torch.cuda.get_device_name(device) if device.type == "cuda" else None,
                      embodiment=fit["embodiment"], horizon=HORIZON, execute=EXECUTE,
                      seed=args.seed, split_source=split_source, selection=names, episodes=rows)
        write_json(args.out, report)
        if args.arm_errors:
            analyze_arm(codec, fit["embodiment"], source["data"], names, report, args.out)
            return
        for name in names:
            actions, states, initial = episode(source["data"], name)
            reconstructed = reconstruct(codec, actions, fit["embodiment"])
            variants = dict(raw=actions, decoded=reconstructed)
            if args.hybrids:
                variants.update(hybrid_commands(actions, reconstructed))
            outcomes = {variant: raw_replay(env_meta, commands, states, initial, args.seed, args.state_atol)
                        for variant, commands in variants.items()}
            arm_diff = reconstructed[:, :6] - actions[:, :6]
            rows.append(dict(demo=name, **outcomes, arm_rmse=float(np.sqrt(np.square(arm_diff).mean())),
                             gripper_sign_changes=int(np.count_nonzero(
                                 np.sign(reconstructed[:, 6]) != np.sign(actions[:, 6])))))
            results = ", ".join(f"{variant}={int(outcome['success'])}" for variant, outcome in outcomes.items())
            print(f"{len(rows)}/{len(names)} {name}: {results}, arm RMSE={rows[-1]['arm_rmse']:.4f}", flush=True)
            write_json(args.out, report)
    summary = summarize(rows)
    report.update(status="completed", summary=summary)
    if args.hybrids:
        report["hybrids"] = {name: summarize(rows, name) for name in ("decoded_arm", "decoded_gripper")}
    write_json(args.out, report)
    for name, row in report.get("hybrids", {}).items():
        print(f"{name}: {row['decoded_successes']}/{row['count']}, W/L={row['wins']}/{row['losses']}", flush=True)
    print(f"raw {summary['raw_successes']}/{len(rows)}, decoded {summary['decoded_successes']}/{len(rows)}, "
          f"W/L={summary['wins']}/{summary['losses']}. Saved {args.out}", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, default=SOURCE)
    parser.add_argument("--source-sha256", default=CAN_SHA256)
    parser.add_argument("--replay-report", type=Path, default=REPLAY_REPORT)
    parser.add_argument("--mini", type=Path, default=MINI)
    parser.add_argument("--fitcheck", type=Path, default=REPORTS / "bar_fitcheck/fitcheck.json")
    parser.add_argument("--out", type=Path, help="Override the report path for the selected mode")
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--hybrids", action="store_true", help="Also decode the arm and gripper separately")
    mode.add_argument("--arm-errors", action="store_true", help="Measure arm reconstruction errors without rollouts")
    parser.add_argument("--count", type=int, default=20)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--seed", type=int, default=101)
    parser.add_argument("--state-atol", type=float, default=1e-6)
    args = parser.parse_args()
    if args.out is None:
        if args.arm_errors:
            args.out = REPORTS / "codec_arm_errors.json"
        elif args.hybrids:
            args.out = REPORTS / "codec_hybrids.json"
        else:
            args.out = REPORTS / "codec_replay.json"
    if args.count < 1 or args.state_atol < 0:
        parser.error("Expected a positive count and a nonnegative state tolerance")
    if any(args.out.resolve() == path.resolve()
           for path in (args.source, args.mini, args.replay_report, args.fitcheck)):
        parser.error("The codec report must be a separate file")
    with lock_output(args.out):
        run(args)


if __name__ == "__main__":
    main()
