"""Offline cache_check follow-up. Run in the 3c48844 archive with kit/ and the four JSONL logs."""
import argparse
import json
from collections import Counter
from pathlib import Path

import h5py
import numpy as np
import torch

from experiments.real_robot.data import sha256_file
from experiments.real_robot.grip_refit import restore
from experiments.real_robot.grip_refit_cache import DEPTHS
from experiments.real_robot.piper_control import Limits, tree_gripper_goals
from experiments.real_robot.piper_execution_audit import direction_class
from experiments.real_robot.piper_execution_optimizer import optimized_prefix
from experiments.real_robot.piper_grip_audit import grip_crossing

PROFILE = Path("experiments/real_robot/piper_dry_run_limits.json")
PINNED = {8: "e0136a7a62e230c1883be2972b31fb0531baa1955ddd4abe3f7cbda150bda83c",
          16: "f4e512d9124eb7c59f8f79ce8b110fb2ff0f77f00140ee38405a98c3911b7f2c"}


def describe(values):
    return dict(n=len(values), mean=float(np.mean(values)), minimum=float(min(values)), maximum=float(max(values)),
                **{f"p{p}": float(np.percentile(values, p)) for p in (50, 90, 95, 99)})


def read_log(depth, age):
    path = Path(f"l{depth}-{age}.jsonl")
    *data, meta = map(json.loads, path.read_text().splitlines())
    if (len(data), meta["count"], meta["head"], meta["age_ms"], meta["depth"]) != (545, 545, PINNED[depth], age, depth):
        raise ValueError("Run identity mismatch")
    parts = {}
    for r in data:
        items = parts.setdefault(r["episode"], [])
        if r["t"] != 8 * len(items):
            raise ValueError("Broken timeline")
        items.append(r)
    summary = dict(log_sha256=sha256_file(path), methods={})
    for kind in ("raw", "retimed", "offline8"):
        first = {}
        for ep, items in parts.items():
            stop = next((i for i, r in enumerate(items) if r[kind]["result"] != "accepted"), len(items))
            first[ep] = dict(windows=len(items), accepted_from_start=stop,
                             first_failure=None if stop == len(items) else items[stop][kind]["result"],
                             failure_t=None if stop == len(items) else items[stop]["t"])
        summary["methods"][kind] = dict(counts=Counter(r[kind]["result"] for r in data), episodes=first,
            start_counts=Counter(r[kind]["result"] for r in data if r["phase"] == "start"))
    summary["offline8_accepted"] = {
        field: describe([r["offline8"][field] for r in data if r["offline8"]["result"] == "accepted"])
        for field in ("cpu_ms", "margin_ms", "max_joint_distortion_rad")}
    return parts, summary


def load_dev(args, info, limit):
    split = json.loads(args.split.read_text())
    if split["task"] != "stack_cans" or sha256_file(args.split) != info["split"]:
        raise ValueError("Wrong split")
    dev, initial = {}, {}
    for ep in split["partitions"]["dev"]:
        name = ep["file"]
        item = info["episodes"][name]
        path = args.bank / (Path(name).stem + ".pt")
        if (item["partition"] != "dev" or item["episode_hash"] != ep["sha256"] or
                sha256_file(path) != item["file_hash"] or sha256_file(args.root / name) != ep["sha256"]):
            raise ValueError("Changed demonstration or bank")
        row = torch.load(path, map_location="cpu", weights_only=True)
        with h5py.File(args.root / name) as f:
            q = f["observations/qpos"][:, 7:].astype(float)
            expert = f["action"][:, 7:13].astype(float)
            dt = np.diff(f["timestamps"][:, 5])
        v = np.vstack((np.zeros(6), np.diff(q[:, :6], axis=0) / dt[:, None]))
        dev[name] = row, q.astype(np.float32).astype(float), v, expert
        initial[name] = dict(position=q[0].tolist(),
            below_min=np.maximum(0, limit.lower - q[0]).tolist(), above_max=np.maximum(0, q[0] - limit.upper).tolist())
    return dev, initial


def rejected_windows(dev, parts, limits):
    bounds, speeds = Counter(), Counter()
    rejected_widths = []
    for name, (row, q, velocity, expert) in dev.items():
        for r in parts[name]:
            t = r["t"]
            if r["offline8"]["result"] == "start_bounds":
                indices = np.where((q[t] < limits.lower) | (q[t] > limits.upper))[0]
                if not len(indices):
                    raise ValueError("Bounds rejection mismatch")
                bounds[",".join("gripper" if i == 6 else f"J{i+1}" for i in indices)] += 1
                if 6 in indices:
                    rejected_widths.append(q[t, 6] * 1000)
            if r["offline8"]["result"] == "start_velocity":
                joints = np.where(np.abs(velocity[t]) > limits.max_velocity[:6])[0]
                if not len(joints):
                    raise ValueError("Velocity rejection mismatch")
                speeds.update(f"J{i+1}" for i in joints)
    return dict(outside_channels=bounds, outside_width_mm=describe(rejected_widths) if rejected_widths else None,
                overspeed_channels_nonexclusive=speeds)


@torch.inference_mode()
def compare(dev, parts, head, depth, limits):
    j = DEPTHS.index(depth)
    transitions, accepted, progress, ratio, next_error, raw_error = Counter(), [], [], [], [], []
    goal_norms, step_norms, deviation, cosine = [], [], [], []
    moving_total, opening, closing, stops, start_events = 0, {}, {}, [], {}
    if set(parts) != set(dev):
        raise ValueError("Incomplete dev bank")
    for name, (row, q, velocity, expert) in dev.items():
        starts = {t: i for i, t in enumerate(row["starts"])}
        probs = head(row["x"][:, j], row["logits"][:, j]).sigmoid().numpy()
        for r in parts[name]:
            t = r["t"]
            goal = expert[t+7] - q[t, :6]
            moving = bool(abs(goal).max() > .01)
            moving_total += moving
            if r["offline8"]["result"] != "accepted":
                continue
            i = starts[t]
            desired = row["joints"][i, j, :8].numpy().astype(float)
            grip = tree_gripper_goals(probs[i, :8], q[t, 6], limits)
            commands = optimized_prefix(np.column_stack((desired, grip)), q[t], velocity[t], limits)
            delta = commands[:, :6] - desired
            if abs(abs(delta).max() - r["offline8"]["max_joint_distortion_rad"]) > 1e-8:
                raise ValueError("Replay mismatch")
            accepted.append((name, t))
            change = commands[-1, :6] - q[t, :6]
            raw = desired[-1] - q[t, :6]
            deviation.append(abs(delta).mean())
            next_error.append(abs(commands[-1, :6] - q[t+8, :6]).mean())
            raw_error.append(abs(desired[-1] - q[t+8, :6]).mean())
            if not t:
                start_events[name] = dict(raw_first_delta=(desired[0] - q[0, :6]).tolist(),
                                          optimized_first_delta=(commands[0, :6] - q[0, :6]).tolist(),
                                          expert_r8_delta=goal.tolist(), optimized_r8_delta=change.tolist())
            for e in row["events"]:
                if t <= e["action_index"] < t+8:
                    crossing = grip_crossing(np.r_[q[t, 6], commands[:, 6]], e)
                    (opening if e["direction"] == "open" else closing)[name] = crossing
            if not moving:
                continue
            transitions[f"{direction_class(raw, goal)}_to_{direction_class(change, goal)}"] += 1
            g, c = np.linalg.norm(goal), np.linalg.norm(change)
            progress.append(change @ goal / g**2)
            ratio.append(c / g)
            step_norms.append(c)
            goal_norms.append(g)
            if abs(change).max() >= .001:
                cosine.append(change @ goal / (c*g))
            else:
                stops.append((name, t))
    return dict(accepted=len(accepted), moving_reference=moving_total, moving_accepted=len(progress),
                moving_stopped=len(stops), direction_transitions=transitions, moving_cosine=describe(cosine),
                moving_progress=describe(progress), moving_length_ratio=describe(ratio),
                expert_rad_l2=describe(goal_norms), projected_rad_l2=describe(step_norms),
                prefix_joint_mae_vs_raw_rad=describe(deviation), endpoint_mae_vs_qpos_t8_rad=describe(next_error),
                raw_endpoint_mae_vs_qpos_t8_rad=describe(raw_error), open_tick=opening, close_tick=closing,
                both=sorted(n for n, i in opening.items() if i is not None and closing.get(n) is not None),
                initial_projections=start_events)


def main(args):
    info = json.loads((args.bank / "manifest.json").read_text())
    limit = Limits.from_mapping(json.loads(PROFILE.read_text()))
    dev, initial = load_dev(args, info, limit)
    result = dict(commit="3c4884441a4d27f06bdc2502600fae8c52ab74c5", parent=info["parent"], split=info["split"],
                  limits=sha256_file(PROFILE), initial=initial, cache=sha256_file(args.bank/"manifest.json"),
                  sources={str(p): sha256_file(p) for p in [Path("kit/cache_check.py"), Path("kit/preflight.py"),
                           Path(__file__).resolve().relative_to(Path.cwd())]}, models={})
    for depth, fit in ((8, args.l8), (16, args.l16)):
        head = restore(fit / "best.pt", PINNED[depth], info["parent"], depth, "cpu")
        record = result["models"][depth] = dict(head=PINNED[depth], runs={})
        reference = None
        for age in (120, 200):
            parts, report = read_log(depth, age)
            record["runs"][age] = report
            flags = [(name, r["t"], r["offline8"]["result"]) for name, rows in parts.items() for r in rows]
            if reference is None:
                record["rejections"] = rejected_windows(dev, parts, limit)
                record["projection"] = compare(dev, parts, head, depth, limit)
                reference = flags
            elif flags != reference:
                report["projection"] = compare(dev, parts, head, depth, limit)
    with args.out.open("x") as f:
        json.dump(result, f, indent=2, allow_nan=False)
        f.write("\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for arg in ("root", "split", "bank", "l8", "l16", "out"):
        parser.add_argument("--" + arg, required=True, type=Path)
    main(parser.parse_args())
