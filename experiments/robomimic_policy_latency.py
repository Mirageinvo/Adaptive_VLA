"""Measure exact BAR, K-26 and K-34 rollout policies on one common observation bank."""
import argparse
from datetime import datetime, timezone
from functools import partial
from importlib import metadata
import json
from pathlib import Path
import subprocess

import numpy as np
import torch

from libero_latency_gpu import monitor_idle_context
from robomimic_can_bar_eval import ChunkPolicy, checked_bar_run, load_bar_models, observation_fingerprint
from robomimic_can_replay import lock_output, sha256, write_json
from robomimic_measurements import episodes, policy_contract
from robomimic_square_latency import observation_bank, time_calls, verify_rollout_calls
from robomimic_square_tree import DATASETS, checked_tree_run, load_tree_policy
from robomimic_square_tree_exits import load_trained
from robomimic_tasks import camera_keys, proprio_keys
from smolvla_latency import audit


def audit_timing(uuid, idle_context, *, shared_gpu=False):
    if idle_context is None and not shared_gpu:
        return audit(uuid)
    uuid = "GPU-" + uuid.removeprefix("GPU-")
    if shared_gpu:
        processes = subprocess.check_output(
            ["nvidia-smi", "-i", uuid, "--query-compute-apps=pid,process_name,used_gpu_memory",
             "--format=csv,noheader,nounits"], text=True).strip().splitlines()
        utilization, memory = subprocess.check_output(
            ["nvidia-smi", "-i", uuid, "--query-gpu=utilization.gpu,memory.used",
             "--format=csv,noheader,nounits"], text=True).strip().split(",")
        return dict(timestamp_utc=datetime.now(timezone.utc).isoformat(), processes=processes,
                    gpu_utilization_pct=utilization.strip(), gpu_memory_used_mib=memory.strip())
    rows = subprocess.check_output(["nvidia-smi", "-i", uuid, "--query-compute-apps=pid,process_name",
                                    "--format=csv,noheader"], text=True).strip().splitlines()
    idle_context.check_processes(rows, 1)
    return rows


def policy_for(args, run, plan):
    args.run = run
    depth = plan.get("exit_depth")
    if depth is not None:
        policy, parent, ckpt = load_trained(args)
        valid_depths = ckpt.get("depths", (8, 16, 24))
        if depth not in valid_depths:
            raise ValueError(f"Depth {depth} was not trained")
        policy.model.exit_depth = depth
        weights = ckpt["weights_sha256"]
    elif "policy_mode" in plan:
        ckpt, base, path = checked_tree_run(run)
        policy, parent = load_tree_policy(args, ckpt, base, path)
        weights = ckpt["weights_sha256"]
    else:
        parent, path = checked_bar_run(run)
        model, processor, codec, device, dtype = load_bar_models(args, parent, path)
        policy = ChunkPolicy(model, processor, codec, parent, device, dtype)
        weights = parent["best"]["weights_sha256"]
    meta = policy.rollout_metadata()
    variant_fields = ("parent_feature", "temporal_geometry", "variant_sha256")
    if (plan["train_sha256"] != sha256(run / "train.json") or plan["checkpoint_sha256"] != weights
            or plan.get("execute", 8) != policy.execute or plan.get("temporal_ensemble", False)
            or any(plan.get(k) != v for k, v in meta.items() if k in plan)
            or ("variant_sha256" in plan or "variant_sha256" in meta)
            and any(plan.get(k) != meta.get(k) for k in variant_fields)):
        raise ValueError(f"{run}: rollout and timed policy differ")
    return policy, parent


def main(args, idle_context=None):
    if args.out.exists():
        raise ValueError("Choose a fresh timing output")
    args.profile = "v100"
    torch.cuda.set_device(args.device)
    props = torch.cuda.get_device_properties(args.device)
    if not args.write_reference and "V100" not in props.name:
        raise ValueError("Use the V100 for comparable Robomimic measurements")
    if idle_context is not None:
        host_uuid = subprocess.check_output(["nvidia-smi", "-i", str(idle_context.index), "--query-gpu=uuid",
                                             "--format=csv,noheader"], text=True).strip()
        if host_uuid.removeprefix("GPU-").lower() != str(props.uuid).removeprefix("GPU-").lower():
            raise ValueError("CUDA device and the monitored host GPU differ")
    variants = {}
    for label, run, replay in args.arm:
        if label in variants:
            raise ValueError(f"Duplicate arm {label}")
        plan, _ = episodes(Path(replay))
        variants[label] = Path(run), Path(replay), plan
    reference = json.loads(args.reference_plans.read_text()) if args.reference_plans else None
    report = dict(status="incomplete", gpu=props.name, gpu_uuid=str(props.uuid), device=args.device,
                  setup=dict(dtype="torch.float16", backend="eager", batch_size=1, seed=args.seed,
                             warmup=args.warmup, rounds=args.rounds, cuda=torch.version.cuda,
                             software={key: metadata.version(key) for key in ("torch", "transformers", "peft", "pillow")}),
                  policies={}, samples=[], audits=[], command_probe={},
                  timing_boundary="Preloaded observation to controller command on CPU")
    if args.shared_gpu:
        report["gpu_access"] = "shared"
    timing_audit = partial(audit_timing, str(props.uuid), idle_context, shared_gpu=args.shared_gpu)
    order = np.random.default_rng(args.seed).permutation(list(variants)).tolist()
    rounds = 1 if args.write_reference else args.rounds
    report["setup"]["orders"] = [order[i % len(order):] + order[:i % len(order)] for i in range(rounds)]
    bank = provenance = None
    for repeat, order_for_round in enumerate(report["setup"]["orders"], 1):
        for label in order_for_round:
            run, rollout, plan = variants[label]
            policy, parent = policy_for(args, run, plan)
            current = [parent[k] for k in ("task", "dataset_sha256", "image_size", "env_metadata", "episode_splits")]
            if bank is None:
                bank = observation_bank(args.dataset or DATASETS[parent["task"]], parent)
                provenance = current
                report.update(dataset_sha256=parent["dataset_sha256"],
                              fragments=[dict(demo=d, start=t, observations=[observation_fingerprint(
                                  o, camera_keys(parent["task"]), proprio_keys(parent["task"])) for o in frames])
                                         for d, t, frames in bank])
                if reference and (reference["fragments"] != report["fragments"]
                                  or reference["dataset_sha256"] != report["dataset_sha256"]):
                    raise ValueError("Input fragments differ from the reference device")
            if current != provenance:
                raise ValueError("Policies require different observation banks")
            report["policies"][label] = dict(run=str(run.resolve()), weights_sha256=plan["checkpoint_sha256"],
                                              depth=plan.get("exit_depth"), replay_sha256=sha256(rollout))
            if "variant_sha256" in plan:
                report["policies"][label]["contract"] = policy_contract(plan)
            if not args.write_reference:
                report["audits"].append(timing_audit())
            with torch.no_grad():
                if repeat == 1:
                    probe = []
                    for _, _, frames in bank[:10]:
                        policy.start_episode()
                        commands = np.stack([policy(ob=obs) for obs in frames])
                        if len(policy.chunk_ms) != 1:
                            raise ValueError("Expected one replan and seven reads")
                        probe.append(commands)
                    if reference:
                        other = reference["policies"][label]
                        if any(report["policies"][label][key] != other[key]
                               for key in ("weights_sha256", "depth", "replay_sha256")):
                            raise ValueError(f"{label}: reference executed another policy")
                        agreements = []
                        for actual, saved in zip(probe, reference["command_probe"][label], strict=True):
                            expected = np.asarray(saved)
                            if actual.shape != (8, 7) or expected.shape != actual.shape or not (
                                np.isfinite(actual).all() and np.isfinite(expected).all()
                            ):
                                raise ValueError(f"{label}: invalid controller prefix")
                            difference = actual - expected
                            agreements.append(dict(max_abs=float(np.abs(difference).max()),
                                                   rmse=float(np.sqrt(np.mean(difference**2))),
                                                   grip_sign_match=bool(np.array_equal(np.sign(actual[:, 6]),
                                                                                       np.sign(expected[:, 6])))))
                        if any(not row["grip_sign_match"] or row["max_abs"] > .002 or row["rmse"] > .0005
                               for row in agreements):
                            raise ValueError(f"{label}: plan drift exceeds the cross-GPU tolerance: {agreements}")
                        report.setdefault("command_agreement", {})[label] = agreements
                    report["command_probe"][label] = [x.tolist() for x in probe]
                if args.write_reference:
                    del policy
                    torch.cuda.empty_cache()
                    continue
                for _, _, frames in bank[:3]:
                    verify_rollout_calls(policy, frames)
                for i in range(args.warmup):
                    frames = bank[i % len(bank)][2]
                    time_calls(policy, frames[:1])
                    time_calls(policy, frames)
                for index, (demo, start, frames) in enumerate(bank):
                    if (idle_context is not None or args.shared_gpu) and index % 10 == 0:
                        report["audits"].append(timing_audit())
                    plan_ms = time_calls(policy, frames[:1])
                    plan_calls = len(policy.chunk_ms)
                    eight_calls_ms = time_calls(policy, frames)
                    report["samples"].append(dict(round=repeat, policy=label, demo=demo, start=start,
                                                   plan_calls=plan_calls, eight_calls=len(policy.chunk_ms),
                                                   plan_ms=plan_ms, eight_calls_ms=eight_calls_ms))
            report["audits"].append(timing_audit())
            del policy
            torch.cuda.empty_cache()
            write_json(args.out, report)
    if args.write_reference:
        report["status"] = "completed"
        write_json(args.out, report)
        return
    report["latency_ms"] = {}
    for label in order:
        rows = [r for r in report["samples"] if r["policy"] == label]
        report["latency_ms"][label] = {key: dict(zip(("p50", "p95"), np.percentile(
            [r[key] for r in rows], [50, 95]).tolist())) for key in ("plan_ms", "eight_calls_ms")}
    if idle_context is not None:
        report["idle_context"] = idle_context.report()
    report["status"] = "completed"
    write_json(args.out, report)
    print(json.dumps(report["latency_ms"], indent=2))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--arm", action="append", required=True, nargs=3, metavar=("LABEL", "RUN", "ROLLOUT"))
    parser.add_argument("--dataset", type=Path)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--rounds", type=int, default=3)
    parser.add_argument("--warmup", type=int, default=8)
    parser.add_argument("--seed", type=int, default=101)
    parser.add_argument("--shared-gpu", action="store_true",
                        help="Time the policy on a shared GPU and record process and utilization snapshots")
    parser.add_argument("--allow-idle-pid", type=int, help="Allow one monitored resident CUDA context during timing")
    parser.add_argument("--idle-profiler-log", type=Path, help="Live host nvidia-smi pmon log for the resident process")
    reference = parser.add_mutually_exclusive_group()
    reference.add_argument("--write-reference", action="store_true")
    reference.add_argument("--reference-plans", type=Path)
    a = parser.parse_args()
    if min(a.warmup, a.rounds) < 1:
        parser.error("Expected positive timing parameters")
    if (a.allow_idle_pid is None) != (a.idle_profiler_log is None):
        parser.error("Supply --allow-idle-pid and --idle-profiler-log together")
    if a.shared_gpu and (a.allow_idle_pid is not None or a.write_reference):
        parser.error("--shared-gpu is for timing and cannot be combined with idle-PID admission or reference creation")
    index = None
    if a.allow_idle_pid is not None:
        device = torch.device(a.device)
        if a.allow_idle_pid <= 0 or a.write_reference or device.type != "cuda" or device.index is None:
            parser.error("Expected a positive PID and an explicit CUDA index for monitored timing")
        index = device.index
    with lock_output(a.out), monitor_idle_context(index, a.allow_idle_pid, a.idle_profiler_log) as idle:
        main(a, idle)
