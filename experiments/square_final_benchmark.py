"""Benchmark the fully trained matched pair and a fixed-query Flat16 on Square."""
import argparse
from pathlib import Path

import numpy as np
import torch

from k34_benchmark_cost import profile
from libero_latency_gpu import check_process_list, cuda_driver_uuid
from robomimic_can_replay import lock_output, sha256, write_json
from robomimic_square_latency import observation_bank, time_calls, verify_rollout_calls
from robomimic_square_tree import DATASETS
from robomimic_square_tree_exits import load_trained
from square_interleaved_latency import paired_timing, processes, telemetry
from square_progressive_flat_eval import ARMS, load_matched_policy


@torch.inference_mode()
def run(args):
    device = torch.device(args.device)
    uuid = "GPU-" + cuda_driver_uuid(device.index)
    if not args.profile_only:
        check_process_list(processes(uuid), expected=0)
    names = ("tree", "flat", "progressive_flat")
    tree, base, tree_report, _, training = load_matched_policy(args, ARMS[0])
    progressive, _, progressive_report, _, _ = load_matched_policy(args, ARMS[1])
    args.run = args.flat
    flat, flat_base, flat_report = load_trained(args)
    if (flat.model.mode != "flat_attn24" or flat_report["seed"] != training["seed"]
            or len({tree.dtype, flat.dtype, progressive.dtype}) != 1
            or any(base[key] != flat_base[key] for key in ("dataset_sha256", "episode_splits", "backend"))):
        raise ValueError("Use the same Square dataset, validation split, seed, backend and precision")
    records = dict(zip(names, (tree, flat, progressive), strict=True))
    active = processes(uuid)
    if not args.profile_only:
        check_process_list(active, expected=1)
    bank = observation_bank(args.dataset or DATASETS["square"], base)
    report = dict(gpu=torch.cuda.get_device_name(device), uuid=uuid, dtype=str(tree.dtype),
                  seed=training["seed"], dataset_sha256=base["dataset_sha256"],
                  implementation_sha256=sha256(Path(__file__)),
                  weights_sha256={name: r["weights_sha256"] for name, r in
                                  zip(names, (tree_report, flat_report, progressive_report), strict=True)},
                  timing_warmup=args.warmup, timing_rounds=args.rounds, batch_size=1,
                  inventory={})
    if args.profile_only:
        for policy in records.values():
            policy.model.cpu()
        torch.cuda.empty_cache()
    for depth in (8, 16, 24):
        result = {}
        report["inventory"][depth] = result
        for policy in records.values():
            policy.model.exit_depth = depth
            if not args.profile_only:
                verify_rollout_calls(policy, bank[0][2])
        if not args.profile_only:
            for i in range(args.warmup):
                for policy in records.values():
                    time_calls(policy, bank[i % len(bank)][2][:1])
            rows, stats = [], []
            for repeat in range(args.rounds):
                stats.append(telemetry(uuid))
                for i, (demo, start, frames) in enumerate(bank):
                    if i % 8 == 0 and processes(uuid) != active:
                        raise RuntimeError("CUDA contexts changed during Square timing")
                    first = (repeat + i) % len(names)
                    order = names[first:] + names[:first]
                    if (repeat + i // len(names)) % 2:
                        order = (order[0], *reversed(order[1:]))
                    timings = {name: time_calls(records[name], frames[:1]) for name in order}
                    rows.append(dict(round=repeat, demo=demo, start=start, order=order, ms=timings))
            result["latency_ms"] = {}
            for name in names:
                values = np.asarray([row["ms"][name] for row in rows])
                result["latency_ms"][name] = dict(zip(("p50", "p90", "p95"),
                                                     np.percentile(values, [50, 90, 95]).tolist(), strict=True),
                                                  mean=float(values.mean()))
            result["paired_latency_ms"] = {
                f"tree_minus_{other}": paired_timing([
                    dict(demo=row["demo"], ms=dict(tree=row["ms"]["tree"], flat=row["ms"][other]))
                    for row in rows]) for other in names[1:]
            }
            result.update(pairs=rows, telemetry=stats)
        result["compute_profile"] = {}
        for name, policy in records.items():
            if args.profile_only:
                policy.model.to(device)
                verify_rollout_calls(policy, bank[0][2])
            result["compute_profile"][name] = profile(
                lambda: time_calls(policy, bank[0][2][:1]), policy.model, device)
            if args.profile_only:
                policy.model.cpu()
                torch.cuda.empty_cache()
        if not args.profile_only and processes(uuid) != active:
            raise RuntimeError("CUDA contexts changed before the final Square timing audit")
        write_json(args.out, dict(report, status="incomplete"))
    write_json(args.out, dict(report, status="completed"))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("pilot", "base", "flat", "out"):
        parser.add_argument(f"--{name}", type=Path, required=True)
    parser.add_argument("--dataset", type=Path)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--warmup", type=int, default=100)
    parser.add_argument("--rounds", type=int, default=15)
    parser.add_argument("--profile-only", action="store_true")
    args = parser.parse_args()
    args.profile = "v100"
    if args.warmup < 100 or args.rounds < 13:
        parser.error("Use at least 100 warmups and 13 rounds on the 80-input validation bank")
    with lock_output(args.out):
        if args.out.exists():
            parser.error("Use a fresh report")
        run(args)


if __name__ == "__main__":
    main()
