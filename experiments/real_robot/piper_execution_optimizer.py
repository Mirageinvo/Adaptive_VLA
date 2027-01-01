"""Projection onto a checked 30 Hz trajectory, optionally ending at rest."""

from functools import lru_cache

import numpy as np
from scipy.optimize import LinearConstraint, minimize

from .piper_control import check_targets, verify_prefix
from .piper_trajectory import MotionRejected
from .protocol import FREQUENCY_HZ


DT = 1 / FREQUENCY_HZ


def braking_displacement(velocity, acceleration, time):
    elapsed = np.minimum(time, np.abs(velocity) / acceleration)
    return elapsed * (velocity - .5 * elapsed * np.sign(velocity) * acceleration)


def verify_stoppable(position, velocity, limits):
    end = position + velocity * np.abs(velocity) / (2 * limits.max_joint_acceleration)
    if np.any(end < limits.lower[:6]) or np.any(end > limits.upper[:6]):
        raise MotionRejected("braking_bounds", "The joint braking trajectory would leave command bounds")


@lru_cache(maxsize=8)
def integration_matrices(n):
    eye = np.eye(n)
    previous = np.eye(n, k=-1)
    position = np.tril(np.ones((n, n)), k=-1) + .5 * eye
    midpoint = position - .5 * eye
    difference = eye - previous
    return eye, position, midpoint, difference


def solve_joint(target, start, initial_velocity, lower, upper, v_max, acceleration, *, end_at_rest=False):
    n = len(target)
    eye, position, midpoint, difference = integration_matrices(n)
    distance_unit = DT * v_max
    initial = initial_velocity / v_max
    initial_difference = np.r_[initial, np.zeros(n - 1)]
    lo, hi = (lower - start) / distance_unit, (upper - start) / distance_unit
    desired = (target - start) / distance_unit - .5 * initial
    accel_tick = DT * acceleration / v_max
    objective_scale = max(1., float(np.max(np.abs(desired))))

    # Per-tick velocity is linear and position is quadratic. The quadratic
    # Bezier control positions bound the entire segment, including reversals.
    rows = [eye, difference, position, midpoint]
    lb = [np.full(n, -1. + 1e-8), initial_difference - accel_tick, np.full(n, lo - .5 * initial + 1e-8),
          np.full(n, lo - .5 * initial)]
    ub = [np.full(n, 1. - 1e-8), initial_difference + accel_tick, np.full(n, hi - .5 * initial - 1e-8),
          np.full(n, hi - .5 * initial)]

    # Upper piecewise-linear envelope of the distance to brake from positive
    # speed. Apply it in both directions at every tick where a prefix can end.
    brake_scale = v_max / (2 * acceleration * DT)
    partitions = np.linspace(0., 1., 5)
    for a, b in zip(partitions[:-1], partitions[1:], strict=True):
        slope, intercept = brake_scale * (a + b), -brake_scale * a * b
        rows.append(position + slope * eye)
        lb.append(np.full(n, lo - .5 * initial + intercept))
        ub.append(np.full(n, hi - .5 * initial - intercept))

    def objective(vel):
        error = position @ vel - desired
        return .5 * (error @ error) / objective_scale, (position.T @ error) / objective_scale

    guess = np.sign(initial) * np.maximum(0., abs(initial) - accel_tick * np.arange(1, n + 1))
    constraints = [LinearConstraint(np.vstack(rows), np.concatenate(lb), np.concatenate(ub))]
    if end_at_rest:
        constraints.append(LinearConstraint(eye[-1:], 0., 0.))
    result = minimize(objective, guess, jac=True, method="SLSQP",
                      constraints=constraints,
                      options={"ftol": 1e-9, "maxiter": 100})
    if not result.success or not np.isfinite(result.x).all():
        raise MotionRejected("optimizer", "The joint solver did not find a checked trajectory")
    return start + distance_unit * (position @ result.x + .5 * initial), v_max * result.x


def limited_gripper_widths(reference, measured_width, limits):
    gripper = np.empty(len(reference))
    width, step = measured_width, DT * limits.max_velocity[6]
    for index, target in enumerate(reference):
        width = np.clip(target, max(limits.lower[6], width - step), min(limits.upper[6], width + step))
        gripper[index] = width
    return gripper


def optimized_prefix(reference, measured, velocity, limits, *, end_at_rest=False):
    try:
        check_targets(measured[None, :], limits.lower, limits.upper, "Measured start")
    except MotionRejected as exc:
        raise MotionRejected("start_bounds", str(exc)) from exc
    if np.any(np.abs(velocity) > limits.max_velocity[:6]):
        raise MotionRejected("start_velocity", "Measured start is above the joint velocity limit")
    verify_stoppable(measured[:6], velocity, limits)
    joints, velocities = [], []
    for joint in range(6):
        # The tiny interior margin prevents numerical solver tolerance from
        # turning a saturated acceleration into a validator failure.
        position, endpoint_speed = solve_joint(reference[:, joint], measured[joint], velocity[joint],
                                               limits.lower[joint], limits.upper[joint], limits.max_velocity[joint],
                                               limits.max_joint_acceleration[joint] - 1e-9, end_at_rest=end_at_rest)
        joints.append(position)
        velocities.append(endpoint_speed)
    joints, velocities = np.asarray(joints).T, np.asarray(velocities).T

    gripper = limited_gripper_widths(reference[:, 6], measured[6], limits)
    positions = np.column_stack((joints, gripper))
    verify_prefix(positions, measured, velocity, limits)

    segment_start_v = np.vstack((velocity, velocities[:-1]))
    segment_start_q = np.vstack((measured[:6], joints[:-1]))
    control_points = segment_start_q + .5 * DT * segment_start_v
    if (np.any(control_points < limits.lower[:6] - 1e-12)
            or np.any(control_points > limits.upper[:6] + 1e-12)
            or np.any(np.abs(velocities) > limits.max_velocity[:6] + 1e-12)
            or np.any(np.abs(velocities - segment_start_v) > DT * limits.max_joint_acceleration + 1e-12)):
        raise MotionRejected("continuous_limits", "Continuous joint position or rate is outside the limit")
    verify_stoppable(joints, velocities, limits)

    end_v = velocities[-1]
    if end_at_rest:
        if np.any(np.abs(end_v) > 1e-10):
            raise MotionRejected("terminal_velocity", "Plan does not stop before replanning")
        verify_prefix(np.vstack((positions, positions[-1])), measured, velocity, limits)
        return positions
    stop_ticks = int(np.ceil(np.max(np.abs(end_v) / limits.max_joint_acceleration) / DT))
    time = DT * np.arange(1, stop_ticks + 1)[:, None]
    stop = np.broadcast_to(positions[-1], (stop_ticks, 7)).copy()
    stop[:, :6] += braking_displacement(end_v, limits.max_joint_acceleration, time)
    verify_prefix(np.vstack((positions, stop)), measured, velocity, limits)
    return positions
