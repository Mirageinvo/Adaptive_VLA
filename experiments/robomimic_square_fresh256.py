#!/usr/bin/env python3
"""Freeze and evaluate the final paired Square/PH comparison."""

import argparse
import hashlib
import json
from pathlib import Path
import subprocess
import sys

import numpy as np

from robomimic_actions import DEFAULT_ACTION_SPEC, EXECUTE, HORIZON, action_spec
from robomimic_can_replay import lock_output, sha256, write_json


SEEDS = list(range(55000, 55256))
STEPS = tuple(range(4000, 40001, 4000))
HEADS = {"tree": "parents_attn24", "flat": "flat_attn24"}
CRITERION = dict(comparison="tree_minus_fullbar_16k", lower_bound_gt_pp=-3.0,
                 confidence=0.95, bootstrap_draws=20000, bootstrap_seed=42)


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def checked_episodes(path, seeds):
    report = read(path)
    episodes, plan = report["episodes"], report["plan"]
    if (report["status"] != "completed" or plan["seeds"] != seeds
            or [row["seed"] for row in episodes] != seeds
            or len({row["state_sha256"] for row in episodes}) != len(seeds)
            or plan["horizon"] != 400 or plan.get("execute", EXECUTE) != EXECUTE
            or plan.get("plan_horizon", HORIZON) != HORIZON or plan.get("temporal_ensemble", False)):
        raise SystemExit(f"{path}: expected a completed, comparable rollout on the specified bank")
    return report


def states(report):
    return [row["state_sha256"] for row in report["episodes"]]


def pin(run, manifest, step, dev):
    tree = "weights_sha256" in manifest
    name = manifest["weights"] if tree else manifest["best"]["weights"]
    digest = manifest["weights_sha256"] if tree else manifest["best"]["weights_sha256"]
    path = run / "train.json"
    train_sha = sha256(path)
    if (manifest["status"] != "completed" or sha256(run / name) != digest
            or dev["plan"]["checkpoint_sha256"] != digest or dev["plan"]["train_sha256"] != train_sha):
        raise SystemExit(f"{run}: dev32 and the selected checkpoint disagree")
    return dict(run=str(run.resolve()), weights=name, weights_sha256=digest, train_sha256=train_sha,
                dev_report_sha256=sha256(run / "replay_dev32.json"), step=step,
                dev_successes=sum(row["success"] for row in dev["episodes"]))


def select_head(run, mode, parent, dev):
    train = read(run / "train.json")
    if train["mode"] != mode or train["status"] != "completed" or train["steps"] != STEPS[-1]:
        raise SystemExit(f"{run}: finish the agreed 40k run before selection")
    candidates = []
    for step in STEPS:
        cp = run / "checkpoints" / f"step_{step:06d}"
        snapshot = read(cp / "train.json")
        replay = checked_episodes(cp / "replay_dev32.json", dev["plan"]["seeds"])
        plan = replay["plan"]
        if (snapshot["mode"] != mode or snapshot["step"] != step or plan.get("policy_mode") != mode
                or snapshot["base_train_sha256"] != parent["train_sha256"]
                or plan["reference_weights_sha256"] != parent["weights_sha256"]
                or plan["reference_report_sha256"] != parent["dev_report_sha256"]
                or states(replay) != states(dev) or plan["train_sha256"] != sha256(cp / "train.json")
                or plan["checkpoint_sha256"] != snapshot["weights_sha256"]):
            raise SystemExit(f"{cp}: expected the agreed checkpoint and paired dev32 bank")
        score = (-sum(row["success"] for row in replay["episodes"]), snapshot["valid_loss"], step)
        candidates.append((score, cp, snapshot, replay))
    score, cp, snapshot, replay = min(candidates, key=lambda row: row[0])
    return pin(cp, snapshot, score[2], replay)


def freeze(args):
    if args.out.exists():
        raise SystemExit(f"{args.out}: preserve the frozen manifest and use a new path")
    base = read(args.fullbar_run / "train.json")
    if base.get("task") != "square" or base["best"]["step"] != 16000 or action_spec(base) != DEFAULT_ACTION_SPEC:
        raise SystemExit("The primary reference must be the Square BAR 16k checkpoint")
    earlier = (args.fullbar_run / "replay_dev32.json", args.fresh32, args.fresh64)
    dev, fresh32, fresh64 = [checked_episodes(path, seeds) for path, seeds in zip(
        earlier, (list(range(54000, 54032)), list(range(54100, 54132)), list(range(54200, 54264))),
    )]
    parent = pin(args.fullbar_run, base, 16000, dev)
    if (fresh64["plan"]["checkpoint_sha256"] != parent["weights_sha256"]
            or fresh64["plan"]["train_sha256"] != parent["train_sha256"]):
        raise SystemExit("The prior fresh64 baseline must be the same BAR 16k checkpoint")
    policies = {"fullbar": parent}
    policies.update({label: select_head(args.long_run / mode, mode, parent, dev) for label, mode in HEADS.items()})
    manifest = dict(task="square", seeds=SEEDS, episode_horizon=400, plan_horizon=HORIZON, execute=EXECUTE,
                    selection="max dev32 SR, then min validation loss, then earliest step", selection_steps=list(STEPS),
                    policies=policies, criterion=CRITERION,
                    excluded_reports=[dict(path=str(p.resolve()), sha256=sha256(p)) for p in earlier],
                    excluded_states=sorted(set(states(dev) + states(fresh32) + states(fresh64))))
    write_json(args.out, manifest)
    for name, policy in policies.items():
        print(name, policy["step"], f"{policy['dev_successes']}/32", policy["weights_sha256"], flush=True)


def compare(reports, criterion):
    outcomes = {name: np.array([int(row["success"]) for row in report["episodes"]])
                for name, report in reports.items()}
    count = len(outcomes["fullbar"])
    rng = np.random.default_rng(criterion["bootstrap_seed"])
    samples = rng.integers(0, count, size=(criterion["bootstrap_draws"], count))
    tail = (1 - criterion["confidence"]) * 50
    pairs = {}
    for a, b in (("tree", "fullbar"), ("tree", "flat"), ("flat", "fullbar")):
        diff = outcomes[a] - outcomes[b]
        lo, hi = np.percentile(100 * diff[samples].mean(axis=1), (tail, 100 - tail))
        pairs[f"{a}_minus_{b}"] = dict(wins=int((diff > 0).sum()), losses=int((diff < 0).sum()),
                                       delta_pp=100 * float(diff.mean()), ci_pp=[float(lo), float(hi)])
    return dict(successes={k: int(v.sum()) for k, v in outcomes.items()}, episodes=count, comparisons=pairs,
                noninferior_vs_fullbar=pairs["tree_minus_fullbar"]["ci_pp"][0] > criterion["lower_bound_gt_pp"])


def evaluate(args):
    payload = args.manifest.read_bytes()
    manifest = json.loads(payload)
    if (manifest["task"] != "square" or manifest["criterion"] != CRITERION or manifest["seeds"] != SEEDS
            or set(manifest["policies"]) != {"fullbar", *HEADS}
            or manifest["episode_horizon"] != 400 or manifest["plan_horizon"] != HORIZON or manifest["execute"] != EXECUTE):
        raise SystemExit("Use the frozen Square fresh256 protocol")
    summary = args.out / "summary.json"
    digest = hashlib.sha256(payload).hexdigest()
    if summary.exists():
        if read(summary)["manifest_sha256"] != digest:
            raise SystemExit(f"{args.out}: existing results belong to a different frozen plan")
    else:
        write_json(summary, dict(status="incomplete", manifest_sha256=digest))
    reports = {}
    scripts = Path(__file__).resolve().parent
    reference = args.out / "fullbar.json"
    for label in ("fullbar", *HEADS):
        selected = manifest["policies"][label]
        run = Path(selected["run"])
        if sha256(run / "train.json") != selected["train_sha256"] or sha256(run / selected["weights"]) != selected["weights_sha256"]:
            raise SystemExit(f"{run}: the frozen checkpoint changed")
        output = args.out / f"{label}.json"
        if not output.exists() or read(output)["status"] != "completed":
            if label == "fullbar":
                evaluator = [scripts / "robomimic_can_bar_eval.py", "--seed-start", str(SEEDS[0])]
            else:
                evaluator = [scripts / "robomimic_square_tree.py", "evaluate", "--reference", reference]
            subprocess.run([sys.executable, "-u", *evaluator, "--run", run, "--out", output,
                            "--device", args.device, "--count", str(len(SEEDS))], check=True)
        replay = checked_episodes(output, SEEDS)
        plan = replay["plan"]
        if plan["checkpoint_sha256"] != selected["weights_sha256"] or plan["train_sha256"] != selected["train_sha256"]:
            raise SystemExit(f"{output}: wrong checkpoint for the frozen plan")
        if label == "fullbar":
            if set(states(replay)) & set(manifest["excluded_states"]):
                raise SystemExit("Fresh256 overlaps a previous physical start bank")
        elif (plan.get("policy_mode") != HEADS[label] or plan.get("reference_report_sha256") != sha256(reference)
              or states(replay) != states(reports["fullbar"])):
            raise SystemExit(f"{output}: expected the same 256 initial states and BAR reference")
        reports[label] = replay
    result = dict(status="completed", manifest_sha256=digest, **compare(reports, CRITERION))
    write_json(summary, result)
    print(json.dumps(result, indent=2), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)
    save = sub.add_parser("freeze")
    for name in ("fullbar-run", "long-run", "fresh32", "fresh64", "out"):
        save.add_argument(f"--{name}", type=Path, required=True)
    run = sub.add_parser("evaluate")
    run.add_argument("--manifest", type=Path, required=True)
    run.add_argument("--out", type=Path, required=True)
    run.add_argument("--device", default="cuda:0")
    args = parser.parse_args()
    if args.command == "freeze":
        with lock_output(args.out):
            freeze(args)
    else:
        if not args.device.startswith("cuda:"):
            parser.error("Expected an explicit CUDA device")
        with lock_output(args.out / "summary.json"):
            evaluate(args)


if __name__ == "__main__":
    main()
