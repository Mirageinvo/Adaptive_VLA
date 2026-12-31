"""Offline PiPER feasibility audit for expert actions and checked policies."""

from argparse import ArgumentParser
from collections import Counter
import json
from pathlib import Path
from time import monotonic_ns
from types import SimpleNamespace

import h5py
import numpy as np

from .data import SCHEMA, Windows, check_header, sha256_file, write_new_json
from .observe import Observation, validate_plan
from .piper_control import Limits, checked_measurement, plan_targets, retimed_targets
from .piper_prefix_audit import PrefixAudit
from .piper_trajectory import MotionRejected
from .protocol import EXECUTE, FREQUENCY_HZ, HORIZON, TASKS


DURATION_BUDGETS = (.5, 1., 2., 3., 10.)


def evaluate_window(plan, grip, measured, velocity, limits):
    try:
        position = checked_measurement(measured, limits)
    except ValueError:
        return "feedback_bounds", "feedback_bounds", None
    try:
        plan_targets(plan, grip, position, velocity, limits)
        raw = "accepted"
    except MotionRejected as error:
        raw = error.reason
    try:
        result = retimed_targets(plan, grip, position, velocity, limits, int(DURATION_BUDGETS[-1] * FREQUENCY_HZ))
        return raw, "accepted", result
    except MotionRejected as error:
        return raw, error.reason, None


class Scores:
    def __init__(self):
        self.raw, self.retimed = Counter(), Counter()
        self.trajectories = []
        self.paired_500ms = Counter()

    def add(self, result):
        raw, retimed, trajectory = result
        self.raw[raw] += 1
        self.retimed[retimed] += 1
        raw_accepted = raw == "accepted"
        retimed_accepted = trajectory is not None and trajectory.seconds <= .5
        self.paired_500ms[(raw_accepted, retimed_accepted)] += 1
        if trajectory is not None:
            self.trajectories.append((trajectory.seconds, trajectory.seconds - EXECUTE / FREQUENCY_HZ,
                                      trajectory.joint_interpolation_error_rad, 1000 * trajectory.width_interpolation_error_m,
                                      trajectory.joint_braking_excursion_rad, trajectory.brake_ticks / FREQUENCY_HZ))

    def report(self):
        data = np.asarray(self.trajectories).reshape(-1, 6)
        fields = ("duration_s", "added_duration_s", "max_joint_chord_deviation_rad", "max_width_chord_deviation_mm",
                  "max_joint_braking_excursion_rad", "braking_duration_s")
        metrics = {key: dict(zip(("p50", "p95", "max"), np.percentile(values, [50, 95, 100]).tolist(), strict=True))
                   for key, values in zip(fields, data.T, strict=True)} if len(data) else {}
        pairs = {name: self.paired_500ms[key] for name, key in zip(
            ("raw_only", "retimed_only", "both", "neither"), ((True, False), (False, True), (True, True), (False, False)),
            strict=True)}
        return dict(windows=sum(self.raw.values()), raw=dict(self.raw), retimed=dict(self.retimed),
                    retimed_within_trajectory_duration={f"{s:g}s": int(np.count_nonzero(data[:, 0] <= s))
                                                        for s in DURATION_BUDGETS},
                    paired_500ms=pairs, retimed_metrics=metrics)


def reconstruct_velocities(position, timestamps):
    # Right joint feedback has its own recorded clock. The first row has no past sample.
    interval = np.diff(timestamps)
    if not np.isfinite(interval).all() or np.any(interval <= 0):
        raise ValueError("Right joint timestamps must increase strictly")
    return np.vstack((np.zeros(6), np.diff(position[:, :6], axis=0) / interval[:, None]))


def audit_episode(path, task, limits, scores, predictor=None, windows=None, first_index=0, expected_rows=None,
                  prefix_audit=None, capture_actions=False):
    with h5py.File(path, "r") as file:
        rows = check_header(file, task)
        state = file["observations/qpos"][:, 7:].astype(float)
        actions = file["action"][:, 7:] if predictor is None else None
        joint_time = file["timestamps"][:, 5]
    if (expected_rows is not None and expected_rows != rows) or not np.isfinite(state).all():
        raise ValueError(f"Unexpected record count or feedback in {path}")
    velocity = reconstruct_velocities(state, joint_time)
    episode_scores = {group: Scores() for group in scores}
    episode_prefix = PrefixAudit() if prefix_audit is not None else None
    captured = []
    for offset in range(0, rows - HORIZON + 1, EXECUTE):
        if predictor is None:
            target = actions[offset:offset + HORIZON]
            if not np.isfinite(target).all():
                raise ValueError(f"Nonfinite expert target in {path} at {offset}")
            plan = SimpleNamespace(joints_rad=target[:, :6], grip_mode="width_m")
            grip = target[:, 6]
        else:
            index = first_index + offset // EXECUTE
            sample = windows[index]
            obs = Observation("offline_feasibility", index, task, monotonic_ns(), sample["cameras"],
                              sample["images"], sample["state"])
            plan = predictor(obs)
            grip = validate_plan(obs, plan, predictor.digest, predictor.grip_mode)
        if capture_actions:
            captured.append(np.column_stack((plan.joints_rad, grip)).tolist())
        elif prefix_audit is not None:
            prefix_audit.evaluate(plan, grip, state[offset], velocity[offset], limits, episode_prefix)
        else:
            for mode, initial in (("zero", np.zeros(6)), ("backward_difference", velocity[offset])):
                result = evaluate_window(plan, grip, state[offset], initial, limits)
                scores[mode].add(result)
                episode_scores[mode].add(result)
    if capture_actions:
        return captured
    if episode_prefix is not None:
        return episode_prefix.report()
    return {mode: score.report() for mode, score in episode_scores.items()}


def audit(args):
    limits = Limits.from_mapping(json.loads(args.limits.read_text()))
    predictor = windows = None
    if args.split is None:
        task = args.task
        entries = [(args.root, None)]
        partition = "single_episode"
    else:
        split = json.loads(args.split.read_text())
        if split["schema"] != SCHEMA or split["task"] not in TASKS:
            raise ValueError("Expected a frozen Cobot Magic split")
        task = split["task"]
        partition = args.partition or ("all" if args.policy == "expert" else "dev")
        selected = [entry for split_part, subset in split["partitions"].items()
                    if partition in ("all", split_part) for entry in subset]
        entries = [(args.root / entry["file"], entry["rows"]) for entry in selected]
        if any(Path(entry["file"]).name != entry["file"] for entry in selected):
            raise ValueError("Invalid episode filename in split")
        if args.policy != "expert":
            from .offline import ReplayPolicy

            windows = Windows(args.root, split, partition, stride=EXECUTE)
            predictor = ReplayPolicy(args, split)
        else:
            for (path, _), entry in zip(entries, selected, strict=True):
                if sha256_file(path) != entry["sha256"]:
                    raise ValueError(f"Episode changed after split: {path}")

    scores = {key: Scores() for key in ("zero", "backward_difference")}
    prefix_audit = PrefixAudit() if args.variable_study else None
    episodes, first_index = {}, 0
    for path, rows in entries:
        result = audit_episode(path, task, limits, scores, predictor, windows, first_index, rows, prefix_audit,
                               capture_actions=args.capture_actions)
        episodes[path.name] = result
        if args.capture_actions:
            count = len(result)
        else:
            count = result["first_action"]["windows"] if args.variable_study else result["zero"]["windows"]
        print(f"Audited {task} {args.policy} {path.name}, {count} windows", flush=True)
        if windows is not None:
            first_index += (rows + EXECUTE - 1) // EXECUTE
    if args.capture_actions:
        aggregate = {"windows": sum(map(len, episodes.values()))}
        retiming = None
    elif prefix_audit is not None:
        aggregate = prefix_audit.report()
        retiming = "uniform_and_variable_cubic_30hz"
    else:
        aggregate = {mode: score.report() for mode, score in scores.items()}
        retiming = "synchronized_monotone_cubic_30hz"
    return dict(task=task, policy=args.policy, partition=partition, horizon=HORIZON, stride=EXECUTE,
                limits_sha256=sha256_file(args.limits), split_sha256=sha256_file(args.split) if args.split else None,
                source_sha256=sha256_file(args.root) if not args.split else None,
                checkpoint_id=predictor.digest if predictor else None, stage=args.stage, depth=args.depth,
                checkpoint_provenance=predictor.manifest if predictor else None,
                capture_contract="h20_right_six_rad_and_grip" if args.capture_actions else None,
                grip_mode=predictor.grip_mode if predictor else "width_m",
                retiming=retiming,
                gripper_waypoints="slew_limited_intent" if args.policy == "tree" else "absolute_width",
                scope="trajectory duration only, excludes sensor age and inference",
                first_window_velocity="zero when a prior feedback sample is unavailable",
                aggregate=aggregate, episodes=episodes)


def main():
    p = ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path, help="An episode HDF5, or dataset root when a split is specified")
    p.add_argument("--task", choices=TASKS, default="stack_cans")
    p.add_argument("--split", type=Path)
    p.add_argument("--policy", choices=("expert", "bar", "tree"), default="expert")
    p.add_argument("--partition", choices=("all", "train", "dev", "test"))
    p.add_argument("--limits", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    mode = p.add_mutually_exclusive_group()
    mode.add_argument("--variable-study", action="store_true", help="Compare uniform and variable timing for R1/R2/R4/R8")
    mode.add_argument("--capture-actions", action="store_true", help="Cache unmodified model actions, without retiming")
    for key in ("base", "bar-run", "codec-run", "tree-run"):
        p.add_argument(f"--{key}", type=Path)
    p.add_argument("--stage", choices=("final_only", "joint"))
    p.add_argument("--depth", type=int, choices=(8, 16, 24))
    p.add_argument("--device", default="cuda:0")
    args = p.parse_args()
    if args.partition is not None and args.split is None:
        p.error("--partition requires a frozen split")
    if args.policy != "expert" and (args.split is None or args.partition == "all"):
        p.error("A prediction audit requires one frozen partition")
    if args.capture_actions and args.policy == "expert":
        p.error("Expert actions are already available in the HDF5 episodes")
    if args.out.exists():
        raise FileExistsError(args.out)
    report = audit(args)
    write_new_json(args.out, report)
    if args.capture_actions:
        print(json.dumps({"windows": report["aggregate"]["windows"], "report": str(args.out)}))
    elif args.variable_study:
        print(json.dumps({"windows": report["aggregate"]["first_action"]["windows"], "report": str(args.out)}))
    else:
        print(json.dumps(report["aggregate"], allow_nan=False))


if __name__ == "__main__":
    main()
