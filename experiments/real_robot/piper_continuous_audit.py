"""Offline projection of a moving R8 hand-off with a reserved braking tail."""
from dataclasses import dataclass

import numpy as np

from .piper_control import TICK_NS, check_targets, verify_prefix
from .piper_execution_optimizer import DT, limited_gripper_widths, solve_joint, verify_stoppable
from .piper_trajectory import MotionRejected
from .protocol import EXECUTE


@dataclass(frozen=True)
class PlannedHandoff:
    prefix: np.ndarray
    end_velocity: np.ndarray
    braking: np.ndarray


def project_handoff(reference, q, velocity, limits, remaining_ns, *, maximum_braking_ticks=3):
    """Numerical witness only. A subsequent plan must be ready by the hand-off."""
    reference = np.asarray(reference, dtype=float)
    q, velocity = np.asarray(q, dtype=float), np.asarray(velocity, dtype=float)
    if (reference.shape != (EXECUTE, 7) or q.shape != (7,) or velocity.shape != (6,)
            or not np.isfinite(reference).all() or not np.isfinite(q).all() or not np.isfinite(velocity).all()
            or type(maximum_braking_ticks) is not int or maximum_braking_ticks < 0):
        raise ValueError("Expected a finite R8 reference and an integer braking budget")
    available = remaining_ns // TICK_NS
    if available < EXECUTE:
        raise MotionRejected("deadline", "The fresh plan has no space for R8")
    ticks = min(maximum_braking_ticks, available-EXECUTE)
    check_targets(q[None, :], limits.lower, limits.upper, "Measured start")
    check_targets(reference, limits.lower, limits.upper, "Requested R8")
    if (np.abs(velocity) > limits.max_velocity[:6]).any():
        raise MotionRejected("velocity", "The initial motion exceeds joint velocity limits")
    verify_stoppable(q[:6], velocity, limits)

    destination = np.vstack((reference, np.repeat(reference[-1:], ticks, axis=0)))
    position, speed = [], []
    for axis in range(6):
        p, v = solve_joint(destination[:,axis], q[axis], velocity[axis], limits.lower[axis],
                           limits.upper[axis], limits.max_velocity[axis],
                           limits.max_joint_acceleration[axis]-1e-9, end_at_rest=True)
        position.append(p)
        speed.append(v)
    position, speed = np.asarray(position).T, np.asarray(speed).T
    previous_position = np.vstack((q[:6], position[:-1]))
    previous_speed = np.vstack((velocity, speed[:-1]))
    bezier_mid = previous_position + .5 * DT * previous_speed
    if (np.any(bezier_mid < limits.lower[:6]-1e-12)
            or np.any(bezier_mid > limits.upper[:6]+1e-12)
            or np.any(np.abs(speed) > limits.max_velocity[:6]+1e-12)
            or np.any(np.abs(speed-previous_speed) > DT * limits.max_joint_acceleration+1e-12)
            or np.any(np.abs(speed[-1]) > 1e-10)):
        raise MotionRejected("braking_limits", "Combined trajectory does not admit a checked stop")
    verify_stoppable(position, speed, limits)
    width = limited_gripper_widths(reference[:,6], q[6], limits)
    width = np.r_[width, np.repeat(width[-1], ticks)]
    joined = np.column_stack((position, width))
    verify_prefix(np.vstack((joined, joined[-1])), q, velocity, limits)
    return PlannedHandoff(joined[:EXECUTE], speed[EXECUTE-1], joined[EXECUTE:])
