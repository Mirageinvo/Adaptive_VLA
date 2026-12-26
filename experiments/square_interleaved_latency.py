"""Time Tree and Flat on the same Square inputs with alternating order."""
import argparse
from pathlib import Path
import subprocess

import numpy as np
import torch

from libero_latency_gpu import check_process_list, cuda_driver_uuid
from robomimic_can_replay import sha256, write_json
from robomimic_square_latency import observation_bank, time_calls, verify_rollout_calls
from robomimic_square_tree import DATASETS
from robomimic_square_tree_exits import load_trained


def processes(gpu_uuid):
    return subprocess.check_output(
        ["nvidia-smi", "-i", gpu_uuid, "--query-compute-apps=pid", "--format=csv,noheader,nounits"],
        text=True,
    ).splitlines()


def telemetry(gpu_uuid):
    keys = ("clocks.sm", "clocks.mem", "temperature.gpu", "power.draw")
    sample = subprocess.check_output(["nvidia-smi", "-i", gpu_uuid, "--query-gpu=" + ",".join(keys),
                                      "--format=csv,noheader,nounits"], text=True)
    return dict(zip(keys, map(str.strip, sample.strip().split(",")), strict=True))


def paired_timing(rows):
    demos = np.array([row["demo"] for row in rows])
    differences = np.array([row["ms"]["tree"] - row["ms"]["flat"] for row in rows])
    groups = np.array([differences[demos == demo].mean() for demo in np.unique(demos)])
    draws = np.random.default_rng(614).choice(groups, size=(10000, len(groups))).mean(axis=1)
    return dict(tree_minus_flat_mean_ms=float(groups.mean()), ci95_ms=np.quantile(draws, [.025, .975]).tolist(),
                median_pair_difference_ms=float(np.median(differences)), demos=len(groups))


@torch.inference_mode()
def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("tree", "flat", "out"):
        parser.add_argument(f"--{name}", type=Path, required=True)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--dataset", type=Path)
    parser.add_argument("--rounds", type=int, default=15)
    parser.add_argument("--warmup", type=int, default=50)
    args = parser.parse_args()
    if args.out.exists() or min(args.rounds, args.warmup) < 1:
        parser.error("Use a fresh report and positive timing budgets")
    args.profile = "v100"
    uuid = "GPU-" + cuda_driver_uuid(int(args.device.removeprefix("cuda:")))
    check_process_list(processes(uuid), expected=0)
    records = {}
    for name in ("tree", "flat"):
        args.run = getattr(args, name)
        records[name] = load_trained(args)
    active = processes(uuid)
    check_process_list(active, expected=1)
    tree, tree_base, tree_report = records["tree"]
    flat, flat_base, flat_report = records["flat"]
    if (not tree.model.hierarchical or flat.model.hierarchical or tree.dtype != flat.dtype
            or any(p["task"] != "square" for p in (tree_base, flat_base))
            or any(tree_base[key] != flat_base[key] for key in ("dataset_sha256", "episode_splits", "backend"))
            or any(tree_report.get(key) != flat_report.get(key) for key in ("seed", "effective_loss"))):
        raise ValueError("Use a comparable pair of Square Tree and Flat checkpoints")
    dataset = args.dataset or DATASETS["square"]
    bank = observation_bank(dataset, tree_base)
    order = ("tree", "flat")
    depths = (8, 16, 24)
    result = dict(status="incomplete", gpu_uuid=uuid, dtype=str(tree.dtype), backend=tree_base["backend"],
                  dataset_sha256=tree_base["dataset_sha256"], implementation_sha256=sha256(Path(__file__)),
                  weights_sha256={name: rec[2]["weights_sha256"] for name, rec in records.items()},
                  cuda_context=active, telemetry=[], pairs={d: [] for d in depths})
    for depth in depths:
        for name in order:
            policy = records[name][0]
            policy.model.exit_depth = depth
            verify_rollout_calls(policy, bank[0][2])
            for i in range(args.warmup):
                time_calls(policy, bank[i % len(bank)][2][:1])
        for repeat in range(args.rounds):
            result["telemetry"].append(dict(depth=depth, round=repeat, **telemetry(uuid)))
            for i, (demo, start, frames) in enumerate(bank):
                if i % 8 == 0 and processes(uuid) != active:
                    write_json(args.out, result)
                    raise RuntimeError("CUDA contexts changed during the paired timing series")
                first = (i + repeat) % 2
                timings = {}
                for name in (order[first], order[1 - first]):
                    timings[name] = time_calls(records[name][0], frames[:1])
                result["pairs"][depth].append(dict(round=repeat, demo=demo, start=start,
                                                   first=order[first], ms=timings))
            write_json(args.out, result)
    if processes(uuid) != active:
        raise RuntimeError("CUDA contexts changed before the final audit")
    result["latency_ms"] = {d: {
        name: dict(zip(("p50", "p95"), np.percentile(
            [row["ms"][name] for row in result["pairs"][d]], [50, 95]).tolist(), strict=True))
        for name in order
    } for d in depths}
    result["paired_latency_ms"] = {d: paired_timing(rows) for d, rows in result["pairs"].items()}
    result["status"] = "completed"
    write_json(args.out, result)


if __name__ == "__main__":
    main()
