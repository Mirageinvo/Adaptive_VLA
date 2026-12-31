"""Bounded common-clock interpolation for the PiPER right-arm waypoints."""

from dataclasses import dataclass
import math

import numpy as np

from .protocol import FREQUENCY_HZ


class MotionRejected(ValueError):
    def __init__(self, reason, detail):
        super().__init__(detail)
        self.reason = reason


@dataclass(frozen=True)
class RetimedPrefix:
    targets: np.ndarray
    waypoint_ticks: tuple[int, ...]
    brake_ticks: int
    joint_interpolation_error_rad: float
    width_interpolation_error_m: float
    joint_braking_excursion_rad: float

    @property
    def seconds(self):
        return len(self.targets) / FREQUENCY_HZ


def monotone_coefficients(points):
    slopes = np.diff(points, axis=0)
    tangents = np.zeros_like(points)
    left, right = slopes[:-1], slopes[1:]
    same_direction = left * right > 0
    np.divide(2 * left * right, left + right, out=tangents[1:-1], where=same_direction)
    a = tangents[:-1] + tangents[1:] - 2 * slopes
    b = 3 * slopes - 2 * tangents[:-1] - tangents[1:]
    return a, b, tangents[:-1]


def retime(points, velocity, lower, upper, max_velocity, max_acceleration, max_ticks):
    """Brake to rest, then interpolate on a common grid through every waypoint.

    Cubics are monotone per channel on each interval, with continuous velocity.
    Peak velocity and one-sided acceleration are checked in continuous time.
    """
    initial = points[0]
    if np.any((initial < lower) | (initial > upper)):
        raise MotionRejected("start_bounds", "Retiming requires a measured start inside command bounds")
    if np.any(np.abs(velocity) > max_velocity[:6]):
        raise MotionRejected("start_velocity", "Measured start is already above the joint velocity limit")
    brake_ticks = math.ceil(FREQUENCY_HZ * float(np.max(np.abs(velocity) / max_acceleration)))
    brake_seconds = brake_ticks / FREQUENCY_HZ
    brake_end = initial.copy()
    brake_end[:6] += velocity * brake_seconds / 2
    if np.any((brake_end < lower) | (brake_end > upper)):
        raise MotionRejected("braking_bounds", "Braking the measured motion would leave command bounds")
    points = np.vstack((brake_end, points[1:]))
    a, b, c = monotone_coefficients(points)
    critical = np.zeros_like(a)
    np.divide(-b, 3 * a, out=critical, where=a != 0)
    critical = np.clip(critical, 0, 1)
    peak_velocity = np.maximum.reduce((np.abs(c), np.abs(3 * a + 2 * b + c),
                                       np.abs((3 * a * critical + 2 * b) * critical + c)))
    peak_acceleration = np.maximum(np.abs(2 * b[:, :6]), np.abs(6 * a[:, :6] + 2 * b[:, :6]))
    time_per_interval = max(float(np.max(peak_velocity / max_velocity)),
                            float(np.sqrt(np.max(peak_acceleration / max_acceleration))))
    interval_ticks = max(1, math.ceil(FREQUENCY_HZ * time_per_interval))
    total_ticks = brake_ticks + interval_ticks * len(a)
    if total_ticks > max_ticks:
        raise MotionRejected("duration", f"Retimed prefix requires {total_ticks} ticks, budget is {max_ticks}")

    grid = np.arange(1, interval_ticks + 1)[:, None] / interval_ticks
    interpolated = points[:-1, None] + grid * ((a[:, None] * grid + b[:, None]) * grid + c[:, None])
    interpolated[:, -1] = points[1:]  # Preserve the original waypoints exactly.
    linear = points[:-1, None] + grid * np.diff(points, axis=0)[:, None]
    error = np.abs(interpolated - linear)
    targets = interpolated.reshape(-1, len(initial))
    if brake_ticks:
        time = np.arange(1, brake_ticks + 1) / FREQUENCY_HZ
        brake = np.tile(initial, (brake_ticks, 1))
        brake[:, :6] += (time * (1 - time / (2 * brake_seconds)))[:, None] * velocity
        brake[-1] = brake_end
        targets = np.vstack((brake, targets))
    return RetimedPrefix(targets, tuple(brake_ticks + interval_ticks * i for i in range(1, len(points))),
                         brake_ticks, float(error[..., :6].max()), float(error[..., 6].max()),
                         float(np.abs(brake_end[:6] - initial[:6]).max()))
