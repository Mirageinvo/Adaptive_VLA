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
TASK = TASKS["transport"]
CARRY_DISTANCE_M = .02


class TransportProgress:
    """Record the first observed Transport milestones without changing the rollout."""

    def __init__(self, sim):
        self.sim = sim
        self.phases = dict(trash=None, payload=None, payload_grasp=None, payload_carry=None,
                           payload_grasp_by_arm=[None, None])
        self.grasp_position = None

    def step(self, index):
        group = self.sim.transport
        self.observe(index, group.payload_pos,
                     [self.sim._check_grasp(robot.gripper, group.payload) for robot in self.sim.robots],
                     trash=group.trash_in_trash_bin, payload=group.payload_in_target_bin)

    def observe(self, index, position, grasp, *, trash, payload):
        for event, reached in (("trash", trash), ("payload", payload)):
            if reached and self.phases[event] is None:
                self.phases[event] = index
        first_grasps = self.phases["payload_grasp_by_arm"]
        for arm, held in enumerate(grasp):
            if held and first_grasps[arm] is None:
                first_grasps[arm] = index
        if not any(grasp):
            self.grasp_position = None
            return False
        if self.grasp_position is None:
            self.grasp_position = position.copy()
            if self.phases["payload_grasp"] is None:
                self.phases["payload_grasp"] = index
        carrying = bool(np.linalg.norm(position - self.grasp_position) >= CARRY_DISTANCE_M)
        if carrying and self.phases["payload_carry"] is None:
            self.phases["payload_carry"] = index
        return carrying


def segment_plan(state_count):
    """Every end indexes a recorded state after the last command in its segment."""
    return {
        start: [start + period for period in PERIODS if start % period == 0 and start + period < state_count]
        for start in range(0, state_count - PERIODS[0], PERIODS[0])
    }


def snapshot(sim):
    group = sim.transport
    return dict(state=sim.sim.get_state().flatten().copy(), pos=group.payload_pos.copy(), quat=group.payload_quat.copy(),
                grasp=[bool(sim._check_grasp(robot.gripper, group.payload)) for robot in sim.robots],
                trash=bool(group.trash_in_trash_bin), payload=bool(group.payload_in_target_bin))


def differences(actual, expected):
    qa, qe = actual["quat"], expected["quat"]
    cosine = 1. if np.array_equal(qa, qe) else np.clip(
        abs(np.dot(qa, qe)) / (np.linalg.norm(qa) * np.linalg.norm(qe)), 0., 1.,
    )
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


def restore_by_prefix(env, initial, initial_state, prefix, expected_start):
    restore(env, initial, initial_state)
    for command in prefix:
        _, _, done, _ = env.step(command.copy())
        if done:
            raise RuntimeError(f"Reference replay ended before the branch at step {len(prefix)}")
    if not np.array_equal(snapshot(env.env)["state"], expected_start["state"]):
        raise RuntimeError(f"Replaying the recorded prefix changed the branch state at step {len(prefix)}")


def rollout(env, commands, start, reference, *, trace_phases=False, capture=None):
    progress = TransportProgress(env.env) if trace_phases else None
    results = {}
    for step, command in enumerate(commands, start + 1):
        _, _, done, _ = env.step(command.copy())
        if step in reference or trace_phases or capture is not None:
            actual = snapshot(env.env)
        if step in reference:
            results[step] = differences(actual, reference[step])
        if progress is not None:
            actual["carrying"] = progress.observe(step, actual["pos"], actual["grasp"],
                                                  trash=actual["trash"], payload=actual["payload"])
        if capture is not None:
            capture[step] = actual
        if done:
            break
    return results, progress.phases if progress is not None else None


def analyze_demo(meta, initial, states, raw, decoded, seed, *, replay_prefix=False):
    if replay_prefix and (raw.dtype.kind != "f" or raw.dtype.itemsize != 8):
        raise ValueError("Recorded commands must retain their original float64 precision for prefix replay")
    plan = segment_plan(len(states))
    if not plan:
        raise ValueError("Transport trajectory is shorter than one complete comparison segment")
    # One recorded reference per sampled boundary, shared by every intervention.
    checkpoints = sorted({*plan, *(end for ends in plan.values() for end in ends)})
    reference_label = "reference" if replay_prefix else "recorded"
    with environment(meta, seed) as env:
        restore(env, initial, states[0])
        recorded = {}
        for step in checkpoints:
            env.reset_to({"states": states[step]})
            recorded[step] = snapshot(env.env)

        start_state = restore(env, initial, states[0])
        original_trace = {0: start_state} if replay_prefix else None
        raw_vs_recorded, raw_phases = rollout(env, raw, 0, recorded, trace_phases=True, capture=original_trace)
        reference = ({step: original_trace[step] for step in checkpoints if step in original_trace}
                     if replay_prefix else recorded)
        continuous_raw = ({end: differences(state, state) for end, state in reference.items()}
                          if replay_prefix else raw_vs_recorded)
        restore(env, initial, states[0])
        continuous_decoded, _ = rollout(env, decoded, 0, reference)

        rows = []
        for start, ends in plan.items():
            if replay_prefix:
                ends = [step for step in ends if step in reference]
            if not ends:
                continue
            stop = ends[-1]
            target = {step: reference[step] for step in ends}
            if replay_prefix:
                restore_by_prefix(env, initial, states[0], raw[:start], reference[start])
                baseline, _ = rollout(env, raw[start:stop], start, target)
                restore_by_prefix(env, initial, states[0], raw[:start], reference[start])
            else:
                restore(env, initial, states[start])
                baseline, _ = rollout(env, raw[start:stop], start, target)
                restore(env, initial, states[start])
            reconstructed, _ = rollout(env, decoded[start:stop], start, target)
            for end in ends:
                row = dict(start=start, end=end, period=end - start, start_grasp=reference[start]["grasp"],
                           **{f"{reference_label}_{key}": reference[end][key] for key in ("grasp", "trash", "payload")},
                           raw=baseline.get(end), decoded=reconstructed.get(end),
                           continuous_raw=continuous_raw.get(end), continuous_decoded=continuous_decoded.get(end))
                if replay_prefix:
                    span = [original_trace[step] for step in range(start + 1, end + 1)]
                    row["grasp_steps"] = sum(any(frame["grasp"]) for frame in span)
                    row["carry_steps"] = sum(frame["carrying"] for frame in span)
                rows.append(row)
    report = dict(phases=raw_phases, segments=rows)
    if replay_prefix:
        report["raw_action_dtype"] = str(raw.dtype)
        report["original_vs_recorded"] = raw_vs_recorded
        report["endpoints_after_original_termination"] = sum(len(ends) for ends in plan.values()) - len(rows)
    return report


def summarize_segments(rows, *, replay_prefix=False):
    reference_label = "reference" if replay_prefix else "recorded"
    variants = {}
    for name in ("raw", "decoded", "continuous_raw", "continuous_decoded"):
        reached = [row for row in rows if row[name] is not None]
        stable_grasps = [(row, arm) for row in reached for arm, held in enumerate(row["start_grasp"])
                         if held and row[f"{reference_label}_grasp"][arm]]
        stats = dict(
            endpoints=len(reached),
            **{key: dict(zip(("p50", "p95"), np.percentile([row[name][key] for row in reached], (50, 95)).tolist()))
               if reached else None for key in ("state_max_abs", "payload_position_mm", "payload_rotation_deg")},
            grasp_lost=sum(not row[name]["grasp"][arm] for row, arm in stable_grasps),
            **{f"{reference_label}_stable_grasps": len(stable_grasps)},
            **{f"{key}_matches": sum(row[name][key] == row[f"{reference_label}_{key}"] for row in reached)
               for key in ("trash", "payload")},
        )
        if replay_prefix:
            stats["exact_state_endpoints"] = sum(row[name]["state_max_abs"] == 0 for row in reached)
            stats["grasp_by_arm"] = {}
            for arm in range(2):
                expected = [row for row, robot in stable_grasps if robot == arm]
                stats["grasp_by_arm"][f"robot{arm}"] = dict(
                    reference_stable=len(expected), lost=sum(not row[name]["grasp"][arm] for row in expected),
                )
            stats["subtasks"] = {}
            for subtask in ("trash", "payload"):
                expected = [row for row in reached if row[f"reference_{subtask}"]]
                stats["subtasks"][subtask] = dict(reference_completed=len(expected),
                                                  retained=sum(row[name][subtask] for row in expected))
        variants[name] = stats
    return dict(planned_endpoints=len(rows), variants=variants)


def summarize(episodes, *, replay_prefix=False):
    report = {}
    for period in PERIODS:
        rows = [row for demo in episodes for row in demo["segments"] if row["period"] == period]
        report[period] = summarize_segments(rows, replay_prefix=replay_prefix)
        if replay_prefix:
            report[period]["by_phase"] = {
                phase: summarize_segments([row for row in rows if row[f"{phase}_steps"]], replay_prefix=True)
                for phase in ("grasp", "carry")
            }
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
    parser.add_argument("--replay-prefix", action="store_true",
                        help="Replay original commands up to each branch to preserve controller history")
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
        reference = "continuous_raw" if args.replay_prefix else "recorded_state"
        diagnostic = "transport_prefix_segments" if args.replay_prefix else "transport_recorded_state_segments"
        report = dict(status="incomplete", diagnostic=diagnostic, reference=reference, codec=fit["codec"],
                      weights_sha256=codec_weight_hashes(path), source_sha256=source_sha, selection=names,
                      split=args.eval_split, device=args.device, seed=args.seed, carry_distance_m=CARRY_DISTANCE_M,
                      periods=PERIODS, episodes=rows)
        write_json(args.out, report)
        for demo in names:
            raw, states, initial = episode(source["data"], demo, action_dim=spec.action_dim)
            with torch.inference_mode():
                decoded = reconstruct(codec, raw, fit["embodiment"], spec=spec)
            rows.append(dict(demo=demo, **analyze_demo(meta, initial, states, raw, decoded, args.seed,
                                                      replay_prefix=args.replay_prefix)))
            report["summary"] = summarize(rows, replay_prefix=args.replay_prefix)
            write_json(args.out, report)
            print(f"{len(rows)}/{len(names)} {demo}: {rows[-1]['phases']}", flush=True)
        report["status"] = "completed"
        write_json(args.out, report)
    print(json.dumps(report["summary"], indent=2))


if __name__ == "__main__":
    main()
