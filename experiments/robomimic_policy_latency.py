"""Measure exact BAR, K-26 and K-34 rollout policies on one common observation bank."""
import argparse
from importlib import metadata
import json
from pathlib import Path

import numpy as np
import torch

from robomimic_can_bar_eval import ChunkPolicy, checked_bar_run, load_bar_models
from robomimic_can_replay import lock_output, sha256, write_json
from robomimic_measurements import episodes
from robomimic_square_latency import observation_bank, time_calls, verify_rollout_calls
from robomimic_square_tree import DATASETS, checked_tree_run, load_tree_policy
from robomimic_square_tree_exits import load_trained
from smolvla_latency import audit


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
    if (plan["train_sha256"] != sha256(run / "train.json") or plan["checkpoint_sha256"] != weights
            or plan.get("execute", 8) != policy.execute or plan.get("temporal_ensemble", False)
            or any(plan.get(k) != v for k, v in policy.rollout_metadata().items() if k in plan)):
        raise ValueError(f"{run}: rollout and timed policy differ")
    return policy, parent


def main(args):
    if args.out.exists():
        raise ValueError("Choose a fresh timing output")
    args.profile = "v100"
    torch.cuda.set_device(args.device)
    props = torch.cuda.get_device_properties(args.device)
    if "V100" not in props.name:
        raise ValueError("Use the V100 for comparable Robomimic measurements")
    variants = {}
    for label, run, replay in args.arm:
        if label in variants:
            raise ValueError(f"Duplicate arm {label}")
        plan, _ = episodes(Path(replay))
        variants[label] = Path(run), Path(replay), plan
    report = dict(status="incomplete", gpu=props.name, gpu_uuid=str(props.uuid), device=args.device,
                  setup=dict(dtype="torch.float16", backend="eager", batch_size=1, seed=args.seed,
                             warmup=args.warmup, rounds=args.rounds, cuda=torch.version.cuda,
                             software={key: metadata.version(key) for key in ("torch", "transformers", "peft", "pillow")}),
                  policies={}, samples=[], audits=[],
                  timing_boundary="Preloaded observation to controller command on CPU")
    order = np.random.default_rng(args.seed).permutation(list(variants)).tolist()
    report["setup"]["orders"] = [order[i % len(order):] + order[:i % len(order)] for i in range(args.rounds)]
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
                              fragments=[dict(demo=d, start=t) for d, t, _ in bank])
            if current != provenance:
                raise ValueError("Policies require different observation banks")
            report["policies"][label] = dict(run=str(run.resolve()), weights_sha256=plan["checkpoint_sha256"],
                                              depth=plan.get("exit_depth"), replay_sha256=sha256(rollout))
            report["audits"].append(audit(str(props.uuid)))
            with torch.no_grad():
                for _, _, frames in bank[:3]:
                    verify_rollout_calls(policy, frames)
                for i in range(args.warmup):
                    frames = bank[i % len(bank)][2]
                    time_calls(policy, frames[:1])
                    time_calls(policy, frames)
                for demo, start, frames in bank:
                    plan_ms = time_calls(policy, frames[:1])
                    plan_calls = len(policy.chunk_ms)
                    eight_calls_ms = time_calls(policy, frames)
                    report["samples"].append(dict(round=repeat, policy=label, demo=demo, start=start,
                                                   plan_calls=plan_calls, eight_calls=len(policy.chunk_ms),
                                                   plan_ms=plan_ms, eight_calls_ms=eight_calls_ms))
            report["audits"].append(audit(str(props.uuid)))
            del policy
            torch.cuda.empty_cache()
            write_json(args.out, report)
    report["latency_ms"] = {}
    for label in order:
        rows = [r for r in report["samples"] if r["policy"] == label]
        report["latency_ms"][label] = {key: dict(zip(("p50", "p95"), np.percentile(
            [r[key] for r in rows], [50, 95]).tolist())) for key in ("plan_ms", "eight_calls_ms")}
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
    a = parser.parse_args()
    if min(a.warmup, a.rounds) < 1:
        parser.error("Expected positive timing parameters")
    with lock_output(a.out):
        main(a)
