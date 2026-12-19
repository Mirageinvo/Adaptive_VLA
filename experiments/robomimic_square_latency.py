#!/usr/bin/env python3
"""Measure the three Square policies evaluated on a common fresh64 or fresh256 bank."""

import argparse
from importlib import metadata
import json
from pathlib import Path
from time import perf_counter_ns

import numpy as np

from robomimic_tasks import camera_keys, proprio_keys
from robomimic_actions import DEFAULT_ACTION_SPEC, EXECUTE, HORIZON, action_spec
from robomimic_can_bar_eval import ChunkPolicy, checked_bar_run, load_bar_models
from robomimic_can_replay import SQUARE_ROOT, TASK_ENVS, lock_output, sha256, source_metadata, write_json
from robomimic_square_tree import checked_tree_run, load_tree_policy


MODES = {"fullbar": None, "tree": "parents_attn24", "flat": "flat_attn24"}


def checked_selection(runs, reports):
    base_manifest = runs["fullbar"] / "train.json"
    base = json.loads(base_manifest.read_text(encoding="utf-8"))
    if base.get("task") != "square" or action_spec(base) != DEFAULT_ACTION_SPEC:
        raise SystemExit("Expected a Square BAR checkpoint with H=20 and R=8")
    base_sha = sha256(base_manifest)
    sources = {}
    reference = reports / "fullbar.json"
    reference_sha = sha256(reference)
    bank = None
    simulator_versions = None
    for label, mode in MODES.items():
        manifest = runs[label] / "train.json"
        report_path = reports / f"{label}.json"
        report = json.loads(report_path.read_text(encoding="utf-8"))
        plan, episodes = report["plan"], report["episodes"]
        starts = [(row["seed"], row["state_sha256"]) for row in episodes]
        seeds = [seed for seed, _ in starts]
        if (report["status"] != "completed" or len(starts) not in (64, 256)
                or plan["seeds"] != seeds or len(set(seeds)) != len(starts)
                or len({state for _, state in starts}) != len(starts) or plan["horizon"] != 400
                or plan["train_sha256"] != sha256(manifest) or plan.get("execute", EXECUTE) != EXECUTE
                or plan.get("plan_horizon", HORIZON) != HORIZON or plan.get("temporal_ensemble", False)):
            raise SystemExit(f"{report_path}: expected a completed comparable fresh64 or fresh256 report for {manifest}")
        if mode is None:
            digest = base["best"]["weights_sha256"]
            bank = starts
            simulator_versions = plan["simulator_versions"]
        else:
            snapshot = json.loads(manifest.read_text(encoding="utf-8"))
            if (snapshot["mode"] != mode or plan.get("policy_mode") != mode or starts != bank
                    or plan.get("simulator_versions") != simulator_versions
                    or plan.get("reference_report_sha256") != reference_sha
                    or plan.get("reference_weights_sha256") != base["best"]["weights_sha256"]
                    or snapshot["base_train_sha256"] != base_sha):
                raise SystemExit(f"{report_path}: wrong head, reference, simulator or startup bank")
            digest = snapshot["weights_sha256"]
        if plan["checkpoint_sha256"] != digest:
            raise SystemExit(f"{report_path}: the evaluated weights differ from the selected checkpoint")
        sources[label] = dict(run=str(runs[label].resolve()), weights_sha256=digest,
                              replay_sha256=sha256(report_path), successes=sum(row["success"] for row in episodes),
                              episodes=len(episodes))
    return base, sources


def observation_bank(dataset, base):
    import h5py

    task = base.get("task", "square")
    if task not in TASK_ENVS:
        raise SystemExit(f"Unsupported timing task: {task}")
    if sha256(dataset) != base["dataset_sha256"]:
        raise SystemExit(f"{dataset}: expected the exact {task} validation dataset from training")
    demos = base["episode_splits"]["valid"]
    if len(demos) != 20 or len(set(demos)) != 20:
        raise SystemExit("Expected 20 distinct validation demonstrations")
    keys = (*proprio_keys(task), *camera_keys(task))
    bank = []
    with h5py.File(dataset, "r") as source:
        source_metadata(source, task)
        lengths = [len(source["data"][demo]["actions"]) for demo in demos]
        fragments = min(4, min(lengths) // EXECUTE)
        if fragments < 1:
            raise SystemExit(f"Each validation demonstration needs at least {EXECUTE} observations")
        for demo in demos:
            episode = source["data"][demo]
            last = len(episode["actions"]) - EXECUTE
            for start in np.linspace(0, last, fragments, dtype=int):
                start = int(start)
                values = {key: episode["obs"][key][start:start + EXECUTE] for key in keys}
                frames = tuple({key: value[i] for key, value in values.items()} for i in range(EXECUTE))
                bank.append((demo, start, frames))
    return bank


def load_policy(args, label, run, source):
    if label == "fullbar":
        manifest, weights = checked_bar_run(run)
        if manifest["best"]["weights_sha256"] != source["weights_sha256"]:
            raise SystemExit(f"{run}: selected BAR weights changed")
        model, processor, codec, device, dtype = load_bar_models(args, manifest, weights)
        return ChunkPolicy(model, processor, codec, manifest, device, dtype)
    snapshot, base, weights = checked_tree_run(run)
    if snapshot["weights_sha256"] != source["weights_sha256"]:
        raise SystemExit(f"{run}: selected action head weights changed")
    return load_tree_policy(args, snapshot, base, weights)[0]


def verify_rollout_calls(policy, frames):
    policy.start_episode()
    first = policy(ob=frames[0])
    expected = np.stack((first, *policy.pending))
    policy.start_episode()
    actual = np.stack([policy(ob=observation) for observation in frames])
    if (expected.ndim != 2 or expected.shape[0] != policy.execute
            or not np.array_equal(expected, actual) or len(policy.chunk_ms) != 1):
        raise RuntimeError("The timing path does not reproduce the commands served by the rollout queue")


def time_calls(policy, frames):
    import torch

    policy.start_episode()
    torch.cuda.synchronize(policy.device)
    start = perf_counter_ns()
    for observation in frames:
        policy(ob=observation)
    torch.cuda.synchronize(policy.device)
    elapsed_ms = (perf_counter_ns() - start) / 1e6
    if len(policy.chunk_ms) != 1:
        raise RuntimeError("Each timed fragment must build exactly one plan")
    return elapsed_ms


def benchmark(args, runs):
    import torch

    if args.out.exists():
        raise SystemExit(f"{args.out}: use a fresh path for the latency report")
    base, sources = checked_selection(runs, args.replays)
    bank = observation_bank(args.dataset, base)
    properties = torch.cuda.get_device_properties(args.device)
    order = np.random.default_rng(args.seed).permutation(tuple(MODES)).tolist()
    orders = [order[i % len(order):] + order[:i % len(order)] for i in range(args.rounds)]
    report = dict(status="incomplete", policies=sources, dataset_sha256=base["dataset_sha256"],
                  fragments=[dict(demo=demo, start=start) for demo, start, _ in bank],
                  setup=dict(gpu=properties.name, gpu_uuid=str(getattr(properties, "uuid", "")),
                             device=args.device, dtype="torch.float16", backend="eager", batch_size=1,
                             plan_horizon=HORIZON, execute=EXECUTE, warmup=args.warmup, seed=args.seed,
                             software={name: metadata.version(name) for name in ("torch", "transformers", "peft", "pillow")},
                             cuda=torch.version.cuda, orders=orders), samples=[])
    write_json(args.out, report)
    with torch.no_grad():
        for repeat, names in enumerate(orders, 1):
            for label in names:
                policy = load_policy(args, label, runs[label], sources[label])
                for _, _, frames in bank[:3]:
                    verify_rollout_calls(policy, frames)
                for i in range(args.warmup):
                    frames = bank[i % len(bank)][2]
                    time_calls(policy, frames[:1])
                    time_calls(policy, frames)
                for demo, start, frames in bank:
                    report["samples"].append(dict(round=repeat, policy=label, demo=demo, start=start,
                                                   plan_ms=time_calls(policy, frames[:1]),
                                                   eight_calls_ms=time_calls(policy, frames)))
                del policy
                torch.cuda.empty_cache()
                write_json(args.out, report)
                print(f"Round {repeat}/{args.rounds} {label}: {len(bank)} fragments", flush=True)
    summary = {}
    for label in MODES:
        samples = [row for row in report["samples"] if row["policy"] == label]
        summary[label] = {key: dict(zip(("p50", "p95"), np.percentile([r[key] for r in samples], (50, 95)).tolist()))
                          for key in ("plan_ms", "eight_calls_ms")}
        print(label, summary[label], flush=True)
    savings = {}
    for key, timing in summary["fullbar"].items():
        reduction = {p: timing[p] - summary["tree"][key][p] for p in timing}
        savings[key] = dict(ms=reduction, percent={p: 100 * value / timing[p] for p, value in reduction.items()})
    report.update(status="completed", latency_ms=summary, tree_savings_vs_fullbar=savings)
    write_json(args.out, report)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for label in MODES:
        parser.add_argument(f"--{label}-run", required=True, type=Path)
    parser.add_argument("--replays", required=True, type=Path, help="Directory with fullbar.json, tree.json and flat.json")
    parser.add_argument("--dataset", type=Path, default=SQUARE_ROOT / "full_image.hdf5")
    parser.add_argument("--out", required=True, type=Path)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--rounds", type=int, default=3)
    parser.add_argument("--warmup", type=int, default=8)
    parser.add_argument("--seed", type=int, default=101)
    args = parser.parse_args()
    if not args.device.startswith("cuda:") or min(args.rounds, args.warmup) < 1:
        parser.error("Expected an explicit CUDA device and positive round and warmup counts")
    args.profile = "v100"
    runs = {label: getattr(args, f"{label}_run") for label in MODES}
    with lock_output(args.out):
        benchmark(args, runs)


if __name__ == "__main__":
    main()
