"""Validate and execute only the checked R8 right-arm prefix."""

from dataclasses import dataclass
import threading
from time import monotonic_ns

import numpy as np

from .observe import validate_observation, validate_plan
from .piper_trajectory import MotionRejected, retime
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
        raise MotionRejected("bounds", f"{label} row {row + 1} {name}={values[row, channel]:.6f} outside "
                             f"[{lower[channel]:.6f}, {upper[channel]:.6f}]")


def checked_measurement(values, limits):
    measured = np.asarray(values, dtype=float)
    if measured.shape != (7,) or not np.isfinite(measured).all():
        raise ValueError("Invalid right-arm feedback")
    check_targets(measured[None, :], limits.lower - limits.measurement_tolerance,
                  limits.upper + limits.measurement_tolerance, "Measured state")
    return measured


def check_plan_bounds(plan, grip, limits):
    if plan.grip_mode == "width_m":
        check_targets(np.column_stack((plan.joints_rad, grip)), limits.lower, limits.upper, "Raw BAR plan")
    else:
        check_targets(plan.joints_rad, limits.lower[:6], limits.upper[:6], "Raw Tree plan")


def tree_gripper_goals(probabilities, width, limits):
    """Return latched target widths, before applying the per-tick slew limit."""
    desired = width
    goals = []
    for probability in probabilities:
        if probability >= limits.open_probability:
            desired = limits.open_width_m
        elif probability <= limits.close_probability:
            desired = limits.close_width_m
        goals.append(desired)
    return np.asarray(goals)


def proposed_waypoints(plan, grip, measured, limits):
    arm = plan.joints_rad.astype(float)
    if plan.grip_mode == "width_m":
        return np.column_stack((arm[:EXECUTE], grip[:EXECUTE]))
    width = measured[6]
    width_step = limits.max_velocity[6] / FREQUENCY_HZ
    widths = []
    for desired in tree_gripper_goals(grip[:EXECUTE], width, limits):
        width += float(np.clip(desired - width, -width_step, width_step))
        widths.append(width)
    return np.column_stack((arm[:EXECUTE], widths))


def requested_waypoints(plan, grip, measured, limits):
    check_plan_bounds(plan, grip, limits)
    return proposed_waypoints(plan, grip, measured, limits)


def checked_velocity(velocity):
    velocity = np.asarray(velocity, dtype=float)
    if velocity.shape != (6,) or not np.isfinite(velocity).all():
        raise MotionRejected("feedback_velocity", "Six measured joint velocities are required to check acceleration")
    return velocity


def prefix_dynamics(prefix, measured, velocity):
    speeds = np.diff(np.vstack((measured, prefix)), axis=0) * FREQUENCY_HZ
    acceleration = np.diff(np.vstack((checked_velocity(velocity), speeds[:, :6])), axis=0) * FREQUENCY_HZ
    return speeds, acceleration


def verify_prefix(prefix, measured, velocity, limits):
    if not np.isfinite(prefix).all():
        raise MotionRejected("nonfinite", "Nonfinite command prefix")
    check_targets(prefix, limits.lower, limits.upper, "Command prefix")
    speeds, acceleration = prefix_dynamics(prefix, measured, velocity)
    if np.any(np.abs(speeds) > limits.max_velocity + 1e-12):
        raise MotionRejected("velocity", "Command prefix exceeds the velocity limit, including its first step")
    if np.any(np.abs(acceleration) > limits.max_joint_acceleration + 1e-12):
        raise MotionRejected("acceleration", "Command prefix exceeds the joint acceleration limit")


def plan_targets(plan, grip, measured, velocity, limits):
    """Validate H20, then prepare eight synchronous ticks in driver units."""
    prefix = requested_waypoints(plan, grip, measured, limits)
    verify_prefix(prefix, measured, velocity, limits)
    return prefix


def retimed_targets(plan, grip, measured, velocity, limits, max_ticks):
    waypoints = requested_waypoints(plan, grip, measured, limits)
    check_targets(waypoints, limits.lower, limits.upper, "Requested waypoints")
    result = retime(np.vstack((measured, waypoints)), checked_velocity(velocity), limits.lower, limits.upper,
                    limits.max_velocity, limits.max_joint_acceleration, max_ticks)
    verify_prefix(result.targets, measured, velocity, limits)
    return result


def load_projector():
    """Load scipy outside the timed plan path and only for projected timing."""
    from .piper_execution_optimizer import optimized_prefix

    return optimized_prefix


def warm_projector(limits):
    """Exercise the real R8 solver using synthetic state before opening a trial."""
    project = load_projector()
    position = (limits.lower + limits.upper) / 2
    goals = np.repeat(position[None], EXECUTE, axis=0)
    step = np.minimum((limits.upper[:6] - limits.lower[:6]) / 8,
                      limits.max_joint_acceleration / FREQUENCY_HZ**2)
    goals[:, :6] += np.linspace(0., 1., EXECUTE)[:, None] * step
    project(goals, position, np.zeros(6), limits, end_at_rest=True)


class Controller:
    """Local guard. With no publisher it evaluates targets without sending commands."""

    def __init__(self, *, limits, session_id, checkpoint_id, grip_mode, task, max_plan_age_ns,
                 max_tick_lateness_ns, io, prepare_publish=None, commit=None, timing="raw",
                 clock=monotonic_ns, wait=None, continue_after_rejection=False):
        if (max_plan_age_ns <= 0 or not 0 < max_tick_lateness_ns < TICK_NS
                or grip_mode not in ("width_m", "open_probability") or timing not in ("raw", "retimed", "projected")):
            raise ValueError("Invalid local plan deadline or tick tolerance")
        self.limits, self.session_id, self.task = limits, session_id, task
        self.checkpoint_id, self.grip_mode = checkpoint_id, grip_mode
        self.max_plan_age_ns, self.max_tick_lateness_ns = max_plan_age_ns, max_tick_lateness_ns
        self.io, self.prepare_publish, self.clock = io, prepare_publish, clock
        if continue_after_rejection and prepare_publish is not None:
            raise ValueError("Only observation sessions can continue after a rejected plan")
        self.continue_after_rejection = continue_after_rejection
        self.commit = (lambda send: send(self.io()[0])) if commit is None else commit
        self.timing, self.last_retimed = timing, None
        self.project_prefix = load_projector() if timing == "projected" else None
        self.stopped = threading.Event()
        self.wait = self.stopped.wait if wait is None else wait
        self.guard, self.busy = threading.Lock(), threading.Lock()
        self.last_observation = self.last_plan = -1
        self.last_command = None
        self.last_budget_ns = None

    def stop(self):
        with self.guard:
            self.stopped.set()

    def check_deadline(self, observation, now=None):
        if self.stopped.is_set():
            raise ValueError("Session stopped")
        if not 0 <= (self.clock() if now is None else now) - observation.received_ns <= self.max_plan_age_ns:
            raise ValueError("Observation expired on the robot clock")

    def check_tracking(self, position, previous):
        actual = checked_measurement(position, self.limits)
        if np.any(np.abs(actual - previous) > self.limits.tracking_tolerance):
            raise ValueError("Right arm stopped following the command prefix")

    def run(self, observation, plan):
        if not self.busy.acquire(blocking=False):
            raise ValueError("Another prefix is executing")
        try:
            return self._run(observation, plan)
        except MotionRejected:
            if not self.continue_after_rejection:
                self.stop()
            raise
        except Exception:
            self.stop()
            raise
        finally:
            self.busy.release()

    def _run(self, observation, plan):
        self.last_budget_ns = None
        validate_observation(observation)
        self.check_deadline(observation)
        if ((observation.session_id, observation.task) != (self.session_id, self.task)
                or observation.observation_id <= self.last_observation):
            raise ValueError("Wrong session, wrong task or duplicate observation")
        grip = validate_plan(observation, plan, self.checkpoint_id, self.grip_mode, self.last_plan)
        position, velocity = self.io()
        try:
            measured = checked_measurement(position, self.limits)
            original = checked_measurement(observation.state[7:], self.limits)
            checked_velocity(velocity)
        except MotionRejected as exc:
            raise ValueError(str(exc)) from exc
        if np.any(np.abs(measured - original) > self.limits.drift_tolerance):
            raise ValueError("Right arm moved since its planning observation")
        self.last_plan, self.last_observation = plan.plan_id, observation.observation_id
        if self.timing == "projected":
            if self.last_command is not None:
                self.check_tracking(measured, self.last_command)
            check_plan_bounds(plan, grip, self.limits)
            goals = (tree_gripper_goals(grip[:EXECUTE], measured[6], self.limits)
                     if self.grip_mode == "open_probability" else grip[:EXECUTE])
            desired = np.column_stack((plan.joints_rad[:EXECUTE], goals))
            prefix = self.project_prefix(desired, measured, checked_velocity(velocity), self.limits, end_at_rest=True)
        elif self.timing == "retimed":
            remaining = observation.received_ns + self.max_plan_age_ns - self.clock()
            self.last_retimed = retimed_targets(plan, grip, measured, velocity, self.limits, remaining // TICK_NS)
            prefix = self.last_retimed.targets
        else:
            prefix = plan_targets(plan, grip, measured, velocity, self.limits)
        self.check_deadline(observation)
        start = self.clock()
        self.last_budget_ns = observation.received_ns + self.max_plan_age_ns - start - len(prefix) * TICK_NS
        if self.last_budget_ns < 0:
            raise MotionRejected("duration", "There is no time to finish R8 inside the observation deadline")
        if self.prepare_publish is None:
            return prefix

        previous = measured
        for index, target in enumerate(prefix, start=1):
            due = start + index * TICK_NS
            self.wait(max(0., (due - self.clock()) / 1e9))
            self.check_deadline(observation)
            position, speed = self.io()
            if self.timing == "projected" and np.any(np.abs(checked_velocity(speed)) > self.limits.max_velocity[:6]):
                raise MotionRejected("feedback_velocity", "Velocity limit exceeded during execution")
            self.check_tracking(position, previous)
            send = self.prepare_publish(target)

            def guarded_send(latest_position):
                self.check_tracking(latest_position, previous)
                now = self.clock()
                self.check_deadline(observation, now)
                if not 0 <= now - due <= self.max_tick_lateness_ns:
                    raise ValueError("Command tick missed its local deadline")
                send()

            with self.guard:
                self.commit(guarded_send)
            previous = target
            self.last_command = target.copy()
        return prefix
