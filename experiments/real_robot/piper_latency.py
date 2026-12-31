"""Time offline H20 plans from decoded dev observations on one isolated CUDA device."""
import argparse
from copy import copy
import json
from itertools import chain
from pathlib import Path
import subprocess
from time import monotonic_ns

import numpy as np
import torch

from libero_latency_gpu import check_process_list, cuda_driver_uuid
from .data import EXECUTE, Windows, sha256_file, write_new_json
from .observe import Observation, validate_observation, validate_plan
from .offline import ReplayPolicy

ARMS = ("bar", "tree_L8", "tree_L16", "tree_L24")


def gpu_processes(uuid):
    return subprocess.check_output(["nvidia-smi", "-i", uuid, "--query-compute-apps=pid",
                                    "--format=csv,noheader,nounits"], text=True).splitlines()


def schedule(size, count, seed):
    """Randomized Williams design. Balance ordinal position and previous method every four rows."""
    rng = np.random.default_rng(seed)
    order = np.concatenate([rng.permutation(size) for _ in range((count + size - 1) // size)])
    for i, index in enumerate(order[:count]):
        if i % 4 == 0:
            labels = rng.permutation(ARMS).tolist()
        yield int(index), [labels[(i + j) % 4] for j in (0, 1, 3, 2)]


def summarize(rows):
    # Preserve repeated observations and paired calls within each dev episode.
    _, inverse = np.unique([r["episode"] for r in rows], return_inverse=True)
    totals = np.bincount(inverse)
    weights = np.random.default_rng(941).multinomial(len(totals), np.ones(len(totals)) / len(totals), 20000)
    def mean_ci(values):
        means = (weights @ np.bincount(inverse, weights=values)) / (weights @ totals)
        return np.percentile(means, [2.5, 97.5]).tolist()

    values = {arm: np.asarray([row["ms"][arm] for row in rows]) for arm in ARMS}
    result = {}
    for arm, times in values.items():
        result[arm] = dict(mean=float(times.mean()), mean_ci95=mean_ci(times),
                           **dict(zip(("p50", "p90", "p95"), np.percentile(times, (50, 90, 95)).tolist())))
        for base in ("bar", "tree_L24"):
            if arm != base:
                delta = times - values[base]
                result[arm]["minus_" + base] = dict(mean=float(delta.mean()), mean_ci95=mean_ci(delta))
    return result


def benchmark(args):
    uuid = "GPU-" + cuda_driver_uuid(0)
    check_process_list(gpu_processes(uuid), expected=0)
    split = json.loads(args.split.read_text())
    bank = Windows(args.root, split, "dev", stride=EXECUTE)
    args.device = "cuda:0"
    args.policy, args.depth, args.stage = "bar", None, None
    bar = ReplayPolicy(args, split)
    args.policy, args.depth, args.stage = "tree", 24, "joint"
    tree = ReplayPolicy(args, split)
    arms = {"bar": bar}
    for depth in (8, 16, 24):
        arm = copy(tree)
        arm.depth = depth
        arm.manifest = dict(tree.manifest, depth=depth)
        arms[f"tree_L{depth}"] = arm
    if tree.dtype != bar.dtype or bar.digest != tree.manifest["bar_weights_sha256"]:
        raise ValueError("Timing requires one matched BAR and joint Tree")
    active = gpu_processes(uuid)
    check_process_list(active, expected=1)
    stats = dict(task=split["task"], gpu_uuid=uuid, gpu=torch.cuda.get_device_name(0), dtype=str(tree.dtype),
                 batch=1, warmup=args.warmup, samples=args.count, dev_windows=len(bank), seed=args.seed,
                 scope="decoded RGB + state to validated CPU H20 plan, excluding camera IO, RPC and control",
                 bootstrap="20000 paired dev episode resamples of means, fixed checkpoints",
                 checkpoints={k: v.manifest for k, v in arms.items()}, split_sha256=sha256_file(args.split),
                 implementation_sha256=sha256_file(Path(__file__)), telemetry=[], rows=[])
    calls = chain(schedule(len(bank), args.warmup, args.seed + 1), schedule(len(bank), args.count, args.seed))
    for i, (index, order) in enumerate(calls):
        if i % 8 == 0 and gpu_processes(uuid) != active:
            raise RuntimeError("GPU sharing changed during latency measurement")
        if i % 100 == 0:
            fields = "clocks.sm,temperature.gpu,power.draw"
            sample = subprocess.check_output(["nvidia-smi", "-i", uuid, "--query-gpu=" + fields,
                                              "--format=csv,noheader,nounits"], text=True)
            stats["telemetry"].append(dict(index=i, **dict(zip(fields.split(","), sample.strip().split(",")))))
            print(f"{i}/{args.warmup + args.count} paired observations", flush=True)
        item = bank[index]
        observation = Observation("offline_timing", i, bank.task, monotonic_ns(), item["cameras"],
                                  item["images"], item["state"])
        validate_observation(observation)
        measurement = {}
        for label in order:
            arm = arms[label]
            torch.cuda.synchronize()
            start = monotonic_ns()
            plan = arm(observation)
            validate_plan(observation, plan, arm.digest, arm.grip_mode)
            torch.cuda.synchronize()
            measurement[label] = (monotonic_ns() - start) / 1e6
        if i >= args.warmup:
            stats["rows"].append(dict(index=index, episode=item["episode_sha256"], start=item["start"],
                                      order=order, ms=measurement))
    if gpu_processes(uuid) != active:
        raise RuntimeError("GPU sharing changed at the end of timing")
    stats["latency_ms"] = summarize(stats["rows"])
    return stats


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    for field in ("base", "bar-run", "codec-run", "tree-run", "split", "out"):
        parser.add_argument("--" + field, type=Path, required=True)
    parser.add_argument("--count", type=int, default=1000)
    parser.add_argument("--warmup", type=int, default=100)
    parser.add_argument("--seed", type=int, default=791)
    args = parser.parse_args()
    if args.out.exists() or min(args.warmup, args.count) < 1 or args.count % 4 or args.warmup % 4:
        parser.error("Use a new report and positive multiples of four for warmup and sample counts")
    report = benchmark(args)
    write_new_json(args.out, report)
    print(json.dumps(report["latency_ms"]))


if __name__ == "__main__":
    main()
