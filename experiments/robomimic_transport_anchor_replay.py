"""Measure Transport codec errors over recorded-state segments and continuous replay."""

import argparse
import json
import os
from pathlib import Path
import sys

import numpy as np

from robomimic_actions import CODEC_SPECS, action_spec
from robomimic_bar_fitcheck import CODEC
from robomimic_can_codec_eval import codec_dev_scenes, codec_weight_hashes, load_trained_codec, reconstruct
from robomimic_can_replay import checked_source, environment, episode, lock_output, source_splits, write_json
from robomimic_tasks import TASKS, task_paths


PERIODS = (8, 16, 32)
CARRY_DISTANCE_M = .02
TASK = TASKS["transport"]


def segment_plan(state_count):
    """Every end indexes a recorded state after the last command in its segment."""
    return {
        start: [start + period for period in PERIODS if start % period == 0 and start + period < state_count]
        for start in range(0, state_count - PERIODS[0], PERIODS[0])
    }


def snapshot(sim):
    group = sim.transport
    return dict(state=sim.sim.get_state().flatten().copy(), pos=group.payload_pos, quat=group.payload_quat,
                grasp=[bool(sim._check_grasp(robot.gripper, group.payload)) for robot in sim.robots],
                trash=bool(group.trash_in_trash_bin), payload=bool(group.payload_in_target_bin))


def differences(actual, expected):
    qa, qe = actual["quat"], expected["quat"]
    cosine = np.clip(abs(np.dot(qa, qe)) / (np.linalg.norm(qa) * np.linalg.norm(qe)), 0., 1.)
    return dict(state_max_abs=float(np.max(np.abs(actual["state"] - expected["state"]))),
                payload_position_mm=1000 * float(np.linalg.norm(actual["pos"] - expected["pos"])),
                payload_rotation_deg=float(np.degrees(2 * np.arccos(cosine))),
                grasp=actual["grasp"], trash=actual["trash"], payload=actual["payload"])


def restore(env, initial, state):
    # Reload the same scene for each branch so controller and gripper state is reset in both.
    env.reset_to(dict(initial, states=state))
    restored = snapshot(env.env)
    if not np.array_equal(restored["state"], state):
        raise ValueError("The restored simulator state differs from the recorded state")
    return restored


def rollout(env, commands, start, reference, *, trace_phases=False):
    phases = dict(trash=None, payload=None, payload_grasp=None, payload_carry=None, payload_grasp_by_arm=[None, None])
    grasp_position = None
    results = {}
    for step, command in enumerate(commands, start + 1):
        _, _, done, _ = env.step(command.copy())
        if step in reference or trace_phases:
            actual = snapshot(env.env)
        if step in reference:
            results[step] = differences(actual, reference[step])
        if trace_phases:
            for event in ("trash", "payload"):
                if phases[event] is None and actual[event]:
                    phases[event] = step
            for arm, held in enumerate(actual["grasp"]):
                if held and phases["payload_grasp_by_arm"][arm] is None:
                    phases["payload_grasp_by_arm"][arm] = step
            if any(actual["grasp"]):
                if grasp_position is None:
                    grasp_position = actual["pos"]
                    if phases["payload_grasp"] is None:
                        phases["payload_grasp"] = step
                if phases["payload_carry"] is None and np.linalg.norm(actual["pos"] - grasp_position) >= CARRY_DISTANCE_M:
                    phases["payload_carry"] = step
            else:
                grasp_position = None
        if done:
            break
    return results, phases


def analyze_demo(meta, initial, states, raw, decoded, seed):
    plan = segment_plan(len(states))
    if not plan:
        raise ValueError("Transport trajectory is shorter than one complete comparison segment")
    # One recorded reference per sampled boundary, shared by every intervention.
    checkpoints = sorted({*plan, *(end for ends in plan.values() for end in ends)})
    with environment(meta, seed) as env:
        restore(env, initial, states[0])
        reference = {}
        for step in checkpoints:
            env.reset_to({"states": states[step]})
            reference[step] = snapshot(env.env)

        continuous = {}
        for label, actions in (("raw", raw), ("decoded", decoded)):
            restore(env, initial, states[0])
            continuous[label], phases = rollout(env, actions, 0, reference, trace_phases=label == "raw")
            if label == "raw":
                raw_phases = phases

        rows = []
        for start, ends in plan.items():
            stop = ends[-1]
            target = {step: reference[step] for step in ends}
            restore(env, initial, states[start])
            baseline, _ = rollout(env, raw[start:stop], start, target)
            restore(env, initial, states[start])
            reconstructed, _ = rollout(env, decoded[start:stop], start, target)
            for end in ends:
                rows.append(dict(start=start, end=end, period=end - start,
                                 start_grasp=reference[start]["grasp"],
                                 recorded_grasp=reference[end]["grasp"],
                                 recorded_trash=reference[end]["trash"], recorded_payload=reference[end]["payload"],
                                 raw=baseline.get(end), decoded=reconstructed.get(end),
                                 continuous_raw=continuous["raw"].get(end),
                                 continuous_decoded=continuous["decoded"].get(end)))
    return dict(phases=raw_phases, segments=rows)


def summarize(episodes):
    report = {}
    for period in PERIODS:
        rows = [row for demo in episodes for row in demo["segments"] if row["period"] == period]
        variants = {}
        for name in ("raw", "decoded", "continuous_raw", "continuous_decoded"):
            reached = [row for row in rows if row[name] is not None]
            stable_grasps = [(row, arm) for row in reached for arm, held in enumerate(row["start_grasp"])
                             if held and row["recorded_grasp"][arm]]
            variants[name] = dict(
                endpoints=len(reached),
                **{key: dict(zip(("p50", "p95"), np.percentile([row[name][key] for row in reached], (50, 95)).tolist()))
                   if reached else None for key in ("state_max_abs", "payload_position_mm", "payload_rotation_deg")},
                grasp_lost=sum(not row[name]["grasp"][arm] for row, arm in stable_grasps),
                recorded_stable_grasps=len(stable_grasps),
                **{f"{key}_matches": sum(row[name][key] == row[f"recorded_{key}"] for row in reached)
                   for key in ("trash", "payload")},
            )
        report[period] = dict(planned_endpoints=len(rows), variants=variants)
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    root, _ = task_paths("transport")
    parser.add_argument("--source", type=Path, default=root / "source/demo_v15.hdf5")
    parser.add_argument("--codec-run", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--eval-split", choices=("dev", "valid"), default="dev")
    parser.add_argument("--count", type=int)
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--seed", type=int, default=101)
    args = parser.parse_args()
    if args.count is not None and args.count < 1:
        parser.error("Use a positive demonstration count")
    os.environ.setdefault("MUJOCO_GL", "disable")
    if os.environ["MUJOCO_GL"] == "disable":
        os.environ.pop("PYOPENGL_PLATFORM", None)

    import torch

    sys.path.insert(0, str(CODEC))
    from actioncodec import ActionCodec

    source_sha = TASK.source_sha256
    fit, path = load_trained_codec(args.codec_run, source_sha)
    spec = action_spec(fit)
    if spec != CODEC_SPECS["rvq20_two_arm"]:
        raise ValueError("Expected the joint Transport codec")
    with lock_output(args.out), checked_source(args.source, source_sha, "transport") as (source, meta, _):
        if args.out.exists():
            raise FileExistsError(f"Choose a fresh report path: {args.out}")
        split, _ = source_splits(source, fit["split_seed"])
        dev = codec_dev_scenes("transport", split["train"], fit["split_seed"])
        if (dev != fit["dev"] or split["valid"] != fit["validation"]
                or set(fit["train"]) != set(split["train"]) - set(dev)):
            raise ValueError("Codec demonstration split differs from the source")
        names = (dev if args.eval_split == "dev" else split["valid"])[:args.count]
        codec = ActionCodec.from_pretrained(str(path)).to(device=args.device, dtype=torch.float32).eval()
        rows = []
        report = dict(status="incomplete", diagnostic="transport_recorded_state_segments", codec=fit["codec"],
                      weights_sha256=codec_weight_hashes(path), source_sha256=source_sha, selection=names,
                      split=args.eval_split, device=args.device, seed=args.seed, carry_distance_m=CARRY_DISTANCE_M,
                      periods=PERIODS, episodes=rows)
        write_json(args.out, report)
        for demo in names:
            raw, states, initial = episode(source["data"], demo, action_dim=spec.action_dim)
            with torch.inference_mode():
                decoded = reconstruct(codec, raw, fit["embodiment"], spec=spec)
            rows.append(dict(demo=demo, **analyze_demo(meta, initial, states, raw, decoded, args.seed)))
            report["summary"] = summarize(rows)
            write_json(args.out, report)
            print(f"{len(rows)}/{len(names)} {demo}: {rows[-1]['phases']}", flush=True)
        report["status"] = "completed"
        write_json(args.out, report)
    print(json.dumps(report["summary"], indent=2))


if __name__ == "__main__":
    main()
