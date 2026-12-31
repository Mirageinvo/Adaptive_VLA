"""Compare offline PiPER prefixes on matching frozen dev scenes and action caches."""

from argparse import ArgumentParser
from collections import Counter
import json
from pathlib import Path
from types import SimpleNamespace

import h5py
import numpy as np

from .data import SCHEMA, check_header, sha256_file, write_new_json
from .piper_control import (Limits, check_plan_bounds, checked_measurement, check_targets, prefix_dynamics,
                            proposed_waypoints, verify_prefix)
from .piper_execution_optimizer import DT, limited_gripper_widths, optimized_prefix
from .piper_feasibility import reconstruct_velocities
from .piper_grip_audit import (GRIP_VARIANTS, PrematureWidthAudit, grip_crossing, oracle_event, tree_probability_trace,
                               tree_width_references)
from .piper_trajectory import MotionRejected, retime_variable
from .protocol import EXECUTE, FREQUENCY_HZ, HORIZON


BUDGETS_MS = (100, 200, 300, 400, 500)
METHODS = ("variable", "first_anchor", "hold", "optimized")


def retimed_prefix(target, measured, velocity, limits, ticks):
    check_targets(target, limits.lower, limits.upper, "Audit waypoints")
    result = retime_variable(np.vstack((measured, target)), velocity, limits.lower, limits.upper,
                             limits.max_velocity, limits.max_joint_acceleration, ticks)
    verify_prefix(result.targets, measured, velocity, limits)
    return result.targets


def pad(sequence, ticks):
    return sequence[np.minimum(np.arange(ticks), len(sequence) - 1)]


def candidates(target, measured, velocity, limits, ticks, raw_bounds_ok, optimized_reference):
    for method in METHODS:
        try:
            checked_measurement(measured, limits)
        except MotionRejected:
            yield method, "feedback_bounds", None
            continue
        try:
            if method == "hold":
                commands = np.broadcast_to(measured, (ticks, 7))
                verify_prefix(commands, measured, velocity, limits)
            elif method == "optimized":
                commands = optimized_prefix(optimized_reference, measured, velocity, limits)
            else:
                if not raw_bounds_ok:
                    raise MotionRejected("plan_bounds", "An original H20 target is outside the command envelope")
                goals = target.copy()
                if method == "first_anchor":
                    goals[:, :6] += measured[:6] - goals[0, :6]
                commands = retimed_prefix(goals, measured, velocity, limits, ticks)
            yield method, "accepted", commands
        except MotionRejected as exc:
            yield method, exc.reason, None


def summary(values):
    return dict(count=len(values), mean=float(np.mean(values)), median=float(np.median(values)),
                p90=float(np.percentile(values, 90))) if values else dict(count=0)


def direction_class(change, expert):
    product = float(np.dot(change, expert))
    if np.max(np.abs(change)) < .001 or abs(product) < 1e-12:
        return "neutral"
    return "aligned" if product > 0 else "opposite"


class Metrics:
    def __init__(self):
        self.counts = Counter()
        self.deviation, self.width_deviation = [], []
        self.progress, self.length_ratio, self.cosine = [], [], []
        self.offsets = {event: [] for event in ("open", "close")}
        self.events = {event: Counter() for event in self.offsets}
        self.directions = Counter()

    def add(self, reason, commands, reference, measured, expert, events, offset, raw_bounds_ok):
        self.counts[reason] += 1
        if raw_bounds_ok:
            self.counts["h20_in_bounds"] += 1
        accepted = commands is not None
        goal = expert[-1, :6] - measured[:6]
        actual = np.zeros(6)
        if accepted:
            if raw_bounds_ok:
                self.counts["accepted_h20_in_bounds"] += 1
            actual = commands[-1, :6] - measured[:6]
            change = pad(commands, len(reference)) - reference
            self.deviation.append(float(np.mean(np.abs(change[:, :6]))))
            self.width_deviation.append(float(np.mean(np.abs(change[:, 6])) * 1000))
        if np.max(np.abs(goal)) > .01:
            self.counts["moving_reference"] += 1
            goal_norm, actual_norm = np.linalg.norm(goal), np.linalg.norm(actual)
            signed = float(np.dot(actual, goal) / goal_norm**2)
            self.progress.append(signed)
            self.length_ratio.append(float(actual_norm / goal_norm))
            stopped = np.max(np.abs(actual)) < .001
            if stopped:
                self.counts["stopped"] += 1
                if accepted:
                    self.counts["accepted_stopped"] += 1
            else:
                self.cosine.append(float(np.clip(np.dot(actual, goal) / (actual_norm * goal_norm), -1., 1.)))
                if signed < 0:
                    self.counts["opposite"] += 1
            if accepted:
                raw = direction_class(reference[-1, :6] - measured[:6], goal)
                corrected = direction_class(actual, goal)
                self.directions[f"{raw}_to_{corrected}"] += 1
        for event in events:
            kind = event["direction"]
            self.events[kind]["eligible"] += 1
            if not accepted:
                self.events[kind]["rejected_plan"] += 1
                continue
            crossing = grip_crossing(np.r_[measured[6], commands[:, 6]], event)
            if crossing is None:
                self.events[kind]["no_crossing"] += 1
            else:
                self.events[kind]["detected"] += 1
                self.offsets[kind].append(1000 * DT * (crossing + offset - event["action_index"]))

    def report(self):
        return dict(counts=dict(self.counts), reference_joint_mae_rad=summary(self.deviation),
                    reference_gripper_mae_mm=summary(self.width_deviation),
                    signed_progress_vs_expert=summary(self.progress), distance_ratio_vs_expert=summary(self.length_ratio),
                    direction_cosine_moving=summary(self.cosine),
                    paired_direction=dict(windows=sum(self.directions.values()), transitions=dict(self.directions),
                                          corrected=self.directions["opposite_to_aligned"],
                                          spoiled=self.directions["aligned_to_opposite"]),
                    gripper_events={kind: dict(counts=dict(self.events[kind]), signed_error_ms=summary(values),
                                               absolute_error_ms=summary(list(map(abs, values))))
                                    for kind, values in self.offsets.items()})


def validate_capture(path, limits_path, split_path, split, policy, *, stage="final_only", depth=24):
    capture = json.loads(path.read_text())
    if (capture["capture_contract"], capture["task"], capture["policy"], capture["partition"],
            capture["horizon"], capture["stride"], capture["grip_mode"], capture["split_sha256"],
            capture["limits_sha256"]) != ("h20_right_six_rad_and_grip", split["task"], policy, "dev", HORIZON,
                                          EXECUTE, "width_m" if policy == "bar" else "open_probability",
                                          sha256_file(split_path), sha256_file(limits_path)):
        raise ValueError(f"Prediction cache has a different experiment contract: {path}")
    provenance = capture["checkpoint_provenance"]
    if (capture["checkpoint_id"] != provenance[f"{policy}_weights_sha256"]
            or policy == "tree" and (
                (capture["stage"], capture["depth"]) != (stage, depth)
                or (provenance["stage"], provenance["depth"]) != (stage, depth))):
        raise ValueError(f"Prediction cache has a different checkpoint: {path}")
    if set(capture["episodes"]) != {entry["file"] for entry in split["partitions"]["dev"]}:
        raise ValueError("Prediction bank must cover the entire frozen dev split")
    return capture


def check_replay(captures, replay):
    """Bind both caches to the selected full-dev checkpoints, including the shared BAR."""
    bar, tree = captures["bar"], captures["tree"]
    for field in ("bar_weights_sha256", "bar_report_sha256"):
        if bar["checkpoint_provenance"][field] != tree["checkpoint_provenance"][field]:
            raise ValueError("Tree did not start from the audited BAR")
    if replay is None:
        if tree["stage"] == "joint":
            raise ValueError("Joint audit requires the full-dev replay summary")
        return
    if (replay["split_sha256"], replay["partition"], replay["horizon"], replay["execute"]) != (
            tree["split_sha256"], "dev", HORIZON, EXECUTE):
        raise ValueError("Different replay bank")
    label = f'tree_L{tree["depth"]}' if tree["stage"] == "joint" else "tree_final_only_L24"
    for name, capture in (("bar", bar), (label, tree)):
        expected = dict(checkpoint_id=capture["checkpoint_id"], **capture["checkpoint_provenance"])
        if expected != replay["checkpoints"][name]:
            raise ValueError(f"{name} capture and full-dev report have different checkpoints")


def audit(args):
    split = json.loads(args.split.read_text())
    if split["schema"] != SCHEMA:
        raise ValueError("Expected a frozen Cobot Magic split")
    annotation = json.loads(args.events.read_text())
    if (annotation["task"], annotation["partition"], annotation["split_sha256"]) != (
            split["task"], "dev", sha256_file(args.split)):
        raise ValueError("Gripper events must match the frozen dev split")
    limits = Limits.from_mapping(json.loads(args.limits.read_text()))
    captures = {policy: validate_capture(path, args.limits, args.split, split, policy,
                                         stage=args.stage, depth=args.depth)
                for policy, path in (("bar", args.bar), ("tree", args.tree))}
    check_replay(captures, json.loads(args.replay_summary.read_text()) if args.replay_summary else None)
    policies = ("expert", "bar", "tree")
    aggregate = {policy: {str(ms): {m: Metrics() for m in METHODS} for ms in BUDGETS_MS} for policy in policies}
    acceleration = {policy: {str(ms): Counter() for ms in BUDGETS_MS} for policy in policies}
    tree_grippers = {str(ms): {m: Metrics() for m in GRIP_VARIANTS} for ms in BUDGETS_MS}
    premature_width = {str(ms): {m: PrematureWidthAudit() for m in GRIP_VARIANTS} for ms in BUDGETS_MS}
    reviewed, oracles, event_windows = {}, [], []
    windows = 0

    for entry in split["partitions"]["dev"]:
        file, digest = entry["file"], entry["sha256"]
        path = args.root / file
        if Path(file).name != file or sha256_file(path) != digest:
            raise ValueError(f"Episode changed after split: {file}")
        with h5py.File(path, "r") as episode:
            rows = check_header(episode, split["task"])
            measured = episode["observations/qpos"][:, 7:].astype(float)
            expert = episode["action"][:, 7:].astype(float)
            velocities = reconstruct_velocities(measured, episode["timestamps"][:, 5])
        offsets = range(0, rows - HORIZON + 1, EXECUTE)
        plans = {key: np.asarray(capture["episodes"][file]) for key, capture in captures.items()}
        if (rows != entry["rows"] or not all(np.isfinite(v).all() for v in (measured, expert, velocities))
                or any(a.shape != (len(offsets), HORIZON, 7) or not np.isfinite(a).all() for a in plans.values())):
            raise ValueError(f"Invalid positions, actions or count for {file}")
        if np.any((plans["tree"][..., 6] < 0) | (plans["tree"][..., 6] > 1)):
            raise ValueError(f"Invalid Tree grip probability for {file}")
        events = annotation["episodes"].get(digest, [])
        if any(event["direction"] not in ("open", "close") or type(event["action_index"]) is not int
               or not 0 <= event["action_index"] < rows or not np.isfinite(event["width_before_mm"])
               for event in events):
            raise ValueError(f"Invalid reviewed gripper event for {file}")
        hold = settled = None
        if digest in annotation.get("hold_intervals", {}):
            settled, end = annotation["hold_intervals"][digest]
            close = next((e["action_index"] for e in events if e["direction"] == "close"), None)
            opening = next((e["action_index"] for e in events if e["direction"] == "open"), None)
            if close is None or opening is None or not 0 <= close < settled < end <= opening < len(offsets) * EXECUTE:
                raise ValueError(f"Invalid reviewed hold interval for {file}")
            hold = (close, end)
        if events:
            reviewed[file] = tree_probability_trace(plans["tree"][..., 6], events, hold, limits)
            for event in events:
                offset = event["action_index"] // EXECUTE * EXECUTE
                if offset not in offsets:
                    raise ValueError(f"Reviewed event has no complete H20 window: {file}")
                oracles.append(dict(file=file, event=event, measured_start_width_mm=1000 * measured[offset, 6],
                                    variants=oracle_event(event, measured[offset, 6], limits)))
        for i, offset in enumerate(offsets):
            for policy in policies:
                values = expert[offset:offset + HORIZON] if policy == "expert" else plans[policy][i]
                mode = "open_probability" if policy == "tree" else "width_m"
                plan = SimpleNamespace(joints_rad=values[:, :6], grip_mode=mode)
                try:
                    check_plan_bounds(plan, values[:, 6], limits)
                    raw_bounds_ok = True
                except MotionRejected:
                    raw_bounds_ok = False
                initial, velocity = measured[offset], velocities[offset]
                waypoints = proposed_waypoints(plan, values[:, 6], initial, limits)
                _, nominal_accel = prefix_dynamics(waypoints, initial, velocity)
                axis_violation = (np.abs(nominal_accel) > limits.max_joint_acceleration + 1e-12).any(axis=1)
                for ms in BUDGETS_MS:
                    ticks = ms * FREQUENCY_HZ // 1000
                    n = min(EXECUTE, ticks)
                    reference, expert_prefix = waypoints[:n], expert[offset:offset + n]
                    selected = [e for e in events if offset <= e["action_index"] < offset + n]
                    comparison_reference = pad(reference, ticks)
                    optimization_reference = comparison_reference.copy()
                    if policy == "tree":
                        widths = tree_width_references(values[:n, 6], initial[6], limits, ticks)
                        widths["legacy_slew_hold"] = comparison_reference[:, 6]
                        optimization_reference[:, 6] = widths["continued_intent"]
                    counts = acceleration[policy][str(ms)]
                    counts["first"] += int(axis_violation[0])
                    counts["second"] += int(axis_violation[1])
                    counts["later"] += int(axis_violation[2:n].any())
                    for method, reason, commands in candidates(reference, initial, velocity, limits, ticks,
                                                               raw_bounds_ok, optimization_reference):
                        aggregate[policy][str(ms)][method].add(reason, commands, comparison_reference, initial,
                                                               expert_prefix, selected, offset, raw_bounds_ok)
                        if policy == "tree" and method == "optimized":
                            if ms == 500:
                                for event in selected:
                                    signal = values[:n, 6]
                                    opening = event["direction"] == "open"
                                    triggered = signal >= limits.open_probability if opening else signal <= limits.close_probability
                                    projected = limited_gripper_widths(widths["continued_intent"], initial[6], limits)
                                    cross = grip_crossing(np.r_[initial[6], projected], event)
                                    event_windows.append(dict(
                                        file=file, action_index=event["action_index"], direction=event["direction"],
                                        offset=offset, p_open_min=float(signal.min()), p_open_max=float(signal.max()),
                                        intent_tick=int(np.argmax(triggered)) if triggered.any() else None,
                                        initial_width_mm=1000 * float(initial[6]), width_before_mm=event["width_before_mm"],
                                        width_only_tick=cross, plan_status=reason,
                                        accepted_crossing_tick=cross if commands is not None else None))
                            for variant, desired in widths.items():
                                probe, status = commands, reason
                                if commands is not None and variant != "continued_intent":
                                    probe = commands.copy()
                                    probe[:, 6] = limited_gripper_widths(desired, initial[6], limits)
                                    try:
                                        verify_prefix(probe, initial, velocity, limits)
                                    except MotionRejected as exc:
                                        probe, status = None, exc.reason
                                tree_grippers[str(ms)][variant].add(status, probe, comparison_reference, initial,
                                                                   expert_prefix, selected, offset, raw_bounds_ok)
                                premature_width[str(ms)][variant].add(file, offset, initial[6], probe, hold, ticks, settled)
            windows += 1
        print(f"Compared {file}, {len(offsets)} windows, cumulative {windows}", flush=True)

    return dict(task=split["task"], partition="dev", windows=windows, episodes=len(split["partitions"]["dev"]),
                tree_stage=args.stage, tree_depth=args.depth,
                replay_summary_sha256=sha256_file(args.replay_summary) if args.replay_summary else None,
                split_sha256=sha256_file(args.split), limits_sha256=sha256_file(args.limits),
                reviewed_events_sha256=sha256_file(args.events),
                checkpoints={p: c["checkpoint_id"] for p, c in captures.items()},
                prediction_cache_sha256={p: sha256_file(getattr(args, p)) for p in captures},
                velocity="right_joint_timestamp_backward_difference", source_acceleration_violations=acceleration,
                tree_gripper=dict(variants={ms: {k: v.report() for k, v in methods.items()}
                                            for ms, methods in tree_grippers.items()},
                                  premature_width={ms: {k: v.report() for k, v in methods.items()}
                                                   for ms, methods in premature_width.items()},
                                  oracle_500ms=oracles, event_windows_500ms=event_windows, probability_traces=reviewed,
                                  thresholds=dict(open=limits.open_probability, close=limits.close_probability)),
                policies={p: {ms: {m: data.report() for m, data in methods.items()} for ms, methods in budgets.items()}
                          for p, budgets in aggregate.items()})


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    for key in ("split", "limits", "events", "bar", "tree", "out"):
        parser.add_argument(f"--{key}", required=True, type=Path)
    parser.add_argument("--stage", choices=("final_only", "joint"), default="final_only")
    parser.add_argument("--depth", type=int, choices=(8, 16, 24), default=24)
    parser.add_argument("--replay-summary", type=Path, help="Paired full-dev summary, required for joint weights")
    args = parser.parse_args()
    if args.stage == "final_only" and args.depth != 24:
        parser.error("final_only requires depth 24")
    if args.out.exists():
        raise FileExistsError(args.out)
    write_new_json(args.out, audit(args))


if __name__ == "__main__":
    main()
