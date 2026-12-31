"""Offline checks for the conversion of Tree gripper intent into width commands."""

from collections import Counter

import numpy as np

from .piper_control import tree_gripper_goals, verify_prefix
from .piper_execution_optimizer import limited_gripper_widths
from .piper_trajectory import MotionRejected
from .protocol import EXECUTE, FREQUENCY_HZ


GRIP_VARIANTS = ("legacy_slew_hold", "continued_intent", "hold_width")
EVENT_THRESHOLD_MM = 2.
EVENT_CONTEXT_TICKS = 15
GRIP_STABLE_TICKS = 3


def grip_crossings(widths, event):
    sign = 1 if event["direction"] == "open" else -1
    change = sign * (1000 * widths - event["width_before_mm"])
    return np.flatnonzero((change[:-1] < EVENT_THRESHOLD_MM - 1e-9)
                          & (change[1:] >= EVENT_THRESHOLD_MM - 1e-9))


def grip_crossing(widths, event):
    crossed = grip_crossings(widths, event)
    return int(crossed[0]) if len(crossed) else None


def tree_width_references(probabilities, measured_width, limits, ticks):
    """Hold the latest requested width beyond R8 without reading unissued probabilities."""
    intent = tree_gripper_goals(probabilities, measured_width, limits)
    nominal = limited_gripper_widths(intent, measured_width, limits)
    source = np.minimum(np.arange(ticks), len(intent) - 1)
    return dict(legacy_slew_hold=nominal[source], continued_intent=intent[source],
                hold_width=np.full(ticks, measured_width))


def oracle_event(event, measured_width, limits):
    """Switch from hold at the reviewed index inside its nominal stride-eight window."""
    index = event["action_index"] % EXECUTE
    probabilities = np.full(EXECUTE, .5)
    probabilities[index:] = 1. if event["direction"] == "open" else 0.
    initial = np.r_[.5 * (limits.lower[:6] + limits.upper[:6]), measured_width]
    ticks = FREQUENCY_HZ // 2
    result = {}
    for name, desired in tree_width_references(probabilities, measured_width, limits, ticks).items():
        widths = limited_gripper_widths(desired, measured_width, limits)
        targets = np.tile(initial, (ticks, 1))
        targets[:, 6] = widths
        try:
            verify_prefix(targets, initial, np.zeros(6), limits)
            crossing = grip_crossing(np.r_[measured_width, widths], event)
            result[name] = dict(accepted=True, crossing_tick=crossing, final_width_mm=1000 * float(widths[-1]))
        except MotionRejected as exc:
            result[name] = dict(accepted=False, reason=exc.reason, crossing_tick=None)
    return result


def tree_probability_trace(probabilities, events, hold, limits):
    nominal = probabilities[:, :EXECUTE].reshape(-1)
    states, state = np.zeros(len(nominal), dtype=int), 0
    for i, value in enumerate(nominal):
        if value >= limits.open_probability:
            state = 1
        elif value <= limits.close_probability:
            state = -1
        states[i] = state
    previous = np.r_[0, states[:-1]]
    opens = [int(i) for i in np.flatnonzero((states == 1) & (previous != 1))
             if i + GRIP_STABLE_TICKS <= len(states) and np.all(states[i:i + GRIP_STABLE_TICKS] == 1)]
    traces = []
    for event in events:
        index = event["action_index"]
        start = max(0, index - EVENT_CONTEXT_TICKS)
        stop = min(len(nominal), index + EVENT_CONTEXT_TICKS + 1)
        traces.append(dict(event, first_index=start, probabilities=nominal[start:stop].tolist()))
    return dict(events=traces, premature_open_indices=[i for i in opens if hold and hold[0] <= i < hold[1]],
                open_commands_in_hold=int(np.count_nonzero(states[hold[0]:hold[1]] == 1)) if hold else 0,
                above_open_threshold_in_hold=int(np.count_nonzero(nominal[hold[0]:hold[1]] >= limits.open_probability))
                if hold else 0, hold_commands=hold[1] - hold[0] if hold else 0,
                premature_scope=hold)


class PrematureWidthAudit:
    def __init__(self):
        self.counts = Counter()
        self.episodes = {"eligible": set(), "nominal_crossing": set(), "additional_only_crossing": set()}
        self.crossing_windows = []

    def add(self, file, offset, before, commands, hold, ticks, settled=None):
        if hold is None or not (offset < hold[1] and offset + ticks > hold[0]):
            return
        self.episodes["eligible"].add(file)
        self.counts["eligible_windows"] += 1
        if commands is None:
            self.counts["rejected_windows"] += 1
            return
        event = dict(direction="open", width_before_mm=1000 * before)
        crossings = grip_crossings(np.r_[before, commands[:, 6]], event)
        within = crossings[(hold[0] <= offset + crossings) & (offset + crossings < hold[1])]
        if len(within):
            self.crossing_windows.append(dict(file=file, offset=offset, ticks=within.tolist(),
                                              stable_hold_start=settled, onset=hold[0], end=hold[1]))
        for scope, present in (("nominal_crossing", np.any(within < EXECUTE)),
                                ("additional_only_crossing", len(within) and np.all(within >= EXECUTE))):
            if present:
                self.episodes[scope].add(file)
                self.counts[scope] += 1

    def report(self):
        return dict(windows=dict(self.counts), episodes={k: sorted(v) for k, v in self.episodes.items()},
                    crossing_windows=self.crossing_windows)
