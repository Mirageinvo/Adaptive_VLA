"""Validate and execute only the checked R8 right-arm prefix."""

from dataclasses import dataclass
import threading
from time import monotonic_ns

import numpy as np

from .observe import validate_observation, validate_plan
from .protocol import EXECUTE, FREQUENCY_HZ


# Right-side bounds from the existing pi05-inference controller profile.
PIPER_LOWER = (-2.617994, 0., -2.96706, -1.745329, -1.22173, -2.96706, 0.)
PIPER_UPPER = (2.617994, 3.141593, 0., 1.745329, 1.22173, 2.96706, .1)
TICK_NS = round(1e9 / FREQUENCY_HZ)


@dataclass(frozen=True)
class Limits:
    lower: np.ndarray
    upper: np.ndarray
    max_velocity: np.ndarray
    max_joint_acceleration: np.ndarray
    measurement_tolerance: np.ndarray
    drift_tolerance: np.ndarray
    tracking_tolerance: np.ndarray
    close_width_m: float
    open_width_m: float
    close_probability: float
    open_probability: float
    speed_percent: int
    grip_force: float

    @classmethod
    def from_mapping(cls, data):
        arrays = {}
        for key in ("lower", "upper", "max_velocity", "max_joint_acceleration", "measurement_tolerance",
                    "drift_tolerance", "tracking_tolerance"):
            values = np.asarray(data[key], dtype=float)
            if values.shape != ((6,) if key == "max_joint_acceleration" else (7,)) or not np.isfinite(values).all():
                raise ValueError(f"Invalid PiPER limit {key}")
            values.setflags(write=False)
            arrays[key] = values
        lower, upper = arrays["lower"], arrays["upper"]
        if np.any(lower < PIPER_LOWER) or np.any(upper > PIPER_UPPER) or np.any(lower >= upper):
            raise ValueError("Command bounds must stay inside the existing PiPER envelope")
        if (np.any(arrays["measurement_tolerance"] < 0)
                or any(np.any(arrays[key] <= 0) for key in ("max_velocity", "max_joint_acceleration",
                                                          "drift_tolerance", "tracking_tolerance"))):
            raise ValueError("Invalid tolerance, speed or acceleration limit")
        scalars = {name: float(data[name]) for name in ("close_width_m", "open_width_m", "close_probability",
                                                        "open_probability", "grip_force")}
        if (not lower[6] <= scalars["close_width_m"] < scalars["open_width_m"] <= upper[6]
                or not 0 <= scalars["close_probability"] < scalars["open_probability"] <= 1
                or not .5 <= scalars["grip_force"] <= 3):
            raise ValueError("Invalid right-gripper settings")
        speed = data["speed_percent"]
        if type(speed) is not int or not 1 <= speed <= 100:
            raise ValueError("PiPER speed percent must be an integer in [1, 100]")
        return cls(**arrays, **scalars, speed_percent=speed)


def check_targets(values, lower, upper, label):
    outside = np.argwhere((values < lower) | (values > upper))
    if len(outside):
        row, channel = map(int, outside[0])
        name = f"J{channel + 1}" if channel < 6 else "gripper"
        raise ValueError(f"{label} row {row + 1} {name}={values[row, channel]:.6f} outside "
                         f"[{lower[channel]:.6f}, {upper[channel]:.6f}]")


def checked_measurement(values, limits):
    measured = np.asarray(values, dtype=float)
    if measured.shape != (7,) or not np.isfinite(measured).all():
        raise ValueError("Invalid right-arm feedback")
    check_targets(measured[None, :], limits.lower - limits.measurement_tolerance,
                  limits.upper + limits.measurement_tolerance, "Measured state")
    return measured


def plan_targets(plan, grip, measured, velocity, limits):
    """Validate H20, then prepare eight synchronous ticks in driver units."""
    arm = plan.joints_rad.astype(float)
    if plan.grip_mode == "width_m":
        full = np.column_stack((arm, grip))
        check_targets(full, limits.lower, limits.upper, "Raw BAR plan")
        prefix = full[:EXECUTE]
    else:
        check_targets(arm, limits.lower[:6], limits.upper[:6], "Raw Tree plan")
        width, desired = measured[6], measured[6]
        limit = limits.max_velocity[6] / FREQUENCY_HZ
        widths = []
        for probability in grip[:EXECUTE]:
            if probability >= limits.open_probability:
                desired = limits.open_width_m
            elif probability <= limits.close_probability:
                desired = limits.close_width_m
            width += float(np.clip(desired - width, -limit, limit))
            widths.append(width)
        prefix = np.column_stack((arm[:EXECUTE], widths))
    check_targets(prefix, limits.lower, limits.upper, "Command prefix")
    speeds = np.diff(np.vstack((measured, prefix)), axis=0) * FREQUENCY_HZ
    if np.any(np.abs(speeds) > limits.max_velocity + 1e-12):
        raise ValueError("Command prefix exceeds the velocity limit, including its first step")
    velocity = np.asarray(velocity, dtype=float)
    if velocity.shape != (6,) or not np.isfinite(velocity).all():
        raise ValueError("Six measured joint velocities are required to check acceleration")
    acceleration = np.diff(np.vstack((velocity, speeds[:, :6])), axis=0) * FREQUENCY_HZ
    if np.any(np.abs(acceleration) > limits.max_joint_acceleration + 1e-12):
        raise ValueError("Command prefix exceeds the joint acceleration limit")
    return prefix


class Controller:
    """Local guard. With no publisher it evaluates targets without sending commands."""

    def __init__(self, *, limits, session_id, checkpoint_id, grip_mode, task, max_plan_age_ns,
                 max_tick_lateness_ns, io, publish=None, clock=monotonic_ns, wait=None):
        if (max_plan_age_ns <= 0 or not 0 < max_tick_lateness_ns < TICK_NS
                or grip_mode not in ("width_m", "open_probability")):
            raise ValueError("Invalid local plan deadline or tick tolerance")
        self.limits, self.session_id, self.task = limits, session_id, task
        self.checkpoint_id, self.grip_mode = checkpoint_id, grip_mode
        self.max_plan_age_ns, self.max_tick_lateness_ns = max_plan_age_ns, max_tick_lateness_ns
        self.io, self.publish, self.clock = io, publish, clock
        self.stopped = threading.Event()
        self.wait = self.stopped.wait if wait is None else wait
        self.guard, self.busy = threading.Lock(), threading.Lock()
        self.last_observation = self.last_plan = -1

    def stop(self):
        with self.guard:
            self.stopped.set()

    def check_deadline(self, observation):
        if self.stopped.is_set():
            raise ValueError("Session stopped")
        if not 0 <= self.clock() - observation.received_ns <= self.max_plan_age_ns:
            raise ValueError("Observation expired on the robot clock")

    def run(self, observation, plan):
        if not self.busy.acquire(blocking=False):
            raise ValueError("Another prefix is executing")
        try:
            return self._run(observation, plan)
        except Exception:
            self.stop()
            raise
        finally:
            self.busy.release()

    def _run(self, observation, plan):
        validate_observation(observation)
        self.check_deadline(observation)
        if ((observation.session_id, observation.task) != (self.session_id, self.task)
                or observation.observation_id <= self.last_observation):
            raise ValueError("Wrong session, wrong task or duplicate observation")
        grip = validate_plan(observation, plan, self.checkpoint_id, self.grip_mode, self.last_plan)
        position, velocity = self.io()
        measured = checked_measurement(position, self.limits)
        original = checked_measurement(observation.state[7:], self.limits)
        if np.any(np.abs(measured - original) > self.limits.drift_tolerance):
            raise ValueError("Right arm moved since its planning observation")
        prefix = plan_targets(plan, grip, measured, velocity, self.limits)
        self.check_deadline(observation)
        start = self.clock()
        if start + EXECUTE * TICK_NS > observation.received_ns + self.max_plan_age_ns:
            raise ValueError("There is no time to finish R8 inside the observation deadline")
        self.last_plan, self.last_observation = plan.plan_id, observation.observation_id
        if self.publish is None:
            return prefix

        previous = measured
        for index, target in enumerate(prefix, start=1):
            due = start + index * TICK_NS
            self.wait(max(0., (due - self.clock()) / 1e9))
            with self.guard:
                self.check_deadline(observation)
                position, _ = self.io()
                actual = checked_measurement(position, self.limits)
                if np.any(np.abs(actual - previous) > self.limits.tracking_tolerance):
                    raise ValueError("Right arm stopped following the command prefix")
                if not 0 <= self.clock() - due <= self.max_tick_lateness_ns:
                    raise ValueError("Command tick missed its local deadline")
                self.publish(target)
                previous = target
        return prefix
