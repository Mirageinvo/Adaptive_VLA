"""Offline duration and constraint diagnostics on the same predicted waypoints."""

from collections import Counter

import numpy as np

from .piper_control import checked_measurement, prefix_dynamics, proposed_waypoints, verify_prefix
from .piper_trajectory import MotionRejected, retime, retime_variable
from .protocol import FREQUENCY_HZ


PREFIXES = (1, 2, 4, 8)
BUDGETS = (.5, 1., 2., 3., 10.)
QUANTILES = (50, 90, 95, 99)
START_MODES = ("zero", "backward_difference")


def quantiles(values):
    return dict(zip((f"p{q}" for q in QUANTILES), np.percentile(values, QUANTILES).tolist(), strict=True))


def exceeds_bounds(values, lower, upper):
    return bool(np.any((values < lower) | (values > upper)))


def raw_reasons(speeds, acceleration, prefix, bounds, limits):
    joint = np.abs(speeds[:prefix, :6]) > limits.max_velocity[:6] + 1e-12
    grip = np.abs(speeds[:prefix, 6]) > limits.max_velocity[6] + 1e-12
    accel = np.abs(acceleration[:prefix]) > limits.max_joint_acceleration + 1e-12
    # Independent flags preserve overlapping violations in the same window.
    return [name for name, flag in (
        *bounds.items(),
        ("first_joint_velocity", joint[0].any()), ("first_joint_acceleration", accel[0].any()),
        ("first_gripper_velocity", grip[0]), ("later_joint_velocity", joint[1:].any()),
        ("later_joint_acceleration", accel[1:].any()), ("later_gripper_velocity", grip[1:].any()),
    ) if flag]


def first_target_reachability(delta, velocity, limits):
    """Necessary 500 ms bound without stopping, braking detours or later goals."""
    v_max, a_max = limits.max_velocity[:6], limits.max_joint_acceleration
    if np.any(np.abs(velocity) > v_max):
        return "start_velocity"
    speed_toward_goal = np.sign(delta[:6]) * velocity
    ramp = np.minimum(.5, (v_max - speed_toward_goal) / a_max)
    reach = speed_toward_goal * ramp + .5 * a_max * ramp**2 + (.5 - ramp) * v_max
    joint = np.any((delta[:6] != 0) & (np.abs(delta[:6]) > reach + 1e-12))
    grip = abs(delta[6]) > .5 * limits.max_velocity[6] + 1e-12
    if joint and grip:
        return "joints_and_gripper"
    if joint or grip:
        return "joints" if joint else "gripper"
    return "within_bound"


def compute_schedule(waypoints, measured, velocity, limits, algorithm):
    try:
        result = algorithm(np.vstack((measured, waypoints)), velocity, limits.lower, limits.upper,
                           limits.max_velocity, limits.max_joint_acceleration, int(BUDGETS[-1] * FREQUENCY_HZ))
        verify_prefix(result.targets, measured, velocity, limits)
        return "accepted", result
    except MotionRejected as exc:
        return exc.reason, None


class PrefixScores:
    def __init__(self):
        self.windows = 0
        self.raw_violations = Counter()
        self.raw_accepted = 0
        self.reasons = {name: Counter() for name in ("uniform", "variable")}
        self.trajectories = {name: [] for name in self.reasons}
        self.paired_500ms = Counter()

    def add(self, flags, schedules, prefix):
        self.windows += 1
        self.raw_violations.update(flags)
        self.raw_accepted += not flags
        within_deadline = []
        for name, (reason, result) in schedules.items():
            self.reasons[name][reason] += 1
            within_deadline.append(result is not None and result.seconds <= .5)
            if result is not None:
                self.trajectories[name].append((result.seconds, result.seconds - prefix / FREQUENCY_HZ,
                                                result.joint_interpolation_error_rad,
                                                1000 * result.width_interpolation_error_m,
                                                result.joint_braking_excursion_rad,
                                                result.brake_ticks / FREQUENCY_HZ))
        self.paired_500ms[tuple(within_deadline)] += 1

    def report(self):
        result = dict(windows=self.windows, raw_accepted=self.raw_accepted, raw_violations=dict(self.raw_violations))
        fields = ("duration_s", "added_duration_s", "max_joint_chord_deviation_rad", "max_width_chord_deviation_mm",
                  "max_joint_braking_excursion_rad", "braking_duration_s")
        for name, data in self.trajectories.items():
            values = np.asarray(data).reshape(-1, len(fields))
            result[name] = dict(reasons=dict(self.reasons[name]),
                                within_duration={f"{s:g}s": int(np.count_nonzero(values[:, 0] <= s)) for s in BUDGETS},
                                metrics={k: quantiles(v) for k, v in zip(fields, values.T, strict=True)} if data else {})
        result["paired_500ms"] = {label: self.paired_500ms[key] for label, key in (
            ("both", (True, True)), ("uniform_only", (True, False)),
            ("variable_only", (False, True)), ("neither", (False, False)))}
        return result


class PrefixAudit:
    def __init__(self):
        self.first_actions = []
        self.first_bound = {mode: Counter() for mode in START_MODES}
        self.scores = {mode: {p: PrefixScores() for p in PREFIXES} for mode in START_MODES}

    def evaluate(self, plan, grip, measured, velocity, limits, episode):
        waypoints = proposed_waypoints(plan, grip, measured, limits)
        delta = waypoints[0] - measured
        for owner in (self, episode):
            owner.first_actions.append(np.abs(delta))
        try:
            checked_measurement(measured, limits)
            feedback_outside = False
        except ValueError:
            feedback_outside = True
        arm_outside = exceeds_bounds(plan.joints_rad, limits.lower[:6], limits.upper[:6])
        gripper_outside = plan.grip_mode == "width_m" and exceeds_bounds(grip, limits.lower[6], limits.upper[6])
        for mode, initial in zip(START_MODES, (np.zeros(6), velocity), strict=True):
            bound = first_target_reachability(delta, initial, limits)
            for owner in (self, episode):
                owner.first_bound[mode][bound] += 1
            speeds, acceleration = prefix_dynamics(waypoints, measured, initial)
            for n in PREFIXES:
                bounds = dict(feedback_bounds=feedback_outside, joint_bounds=arm_outside,
                              gripper_bounds=gripper_outside or exceeds_bounds(waypoints[:n, 6],
                                                                               limits.lower[6], limits.upper[6]))
                flags = raw_reasons(speeds, acceleration, n, bounds, limits)
                invalid = next((name for name, flag in bounds.items() if flag), None)
                schedules = {name: (invalid, None) if invalid else
                             compute_schedule(waypoints[:n], measured, initial, limits, algorithm)
                             for name, algorithm in (("uniform", retime), ("variable", retime_variable))}
                for owner in (self, episode):
                    owner.scores[mode][n].add(flags, schedules, n)

    @property
    def windows(self):
        return len(self.first_actions)

    def report(self):
        first = np.asarray(self.first_actions)
        first_report = dict(windows=self.windows)
        if self.windows:
            first_report.update(max_joint_delta_rad=quantiles(first[:, :6].max(axis=1)),
                                pooled_joint_delta_rad=quantiles(first[:, :6]),
                                per_joint_delta_rad={f"j{i + 1}": quantiles(v) for i, v in enumerate(first[:, :6].T)},
                                gripper_width_delta_mm=quantiles(1000 * first[:, 6]))
        return dict(first_action=first_report, first_target_500ms_necessary_bound=self.first_bound,
                    prefixes={mode: {f"R{p}": score.report() for p, score in scores.items()}
                              for mode, scores in self.scores.items()})
