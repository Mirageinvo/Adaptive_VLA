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
    waypoint_times_s: tuple[float, ...] = ()

    @property
    def seconds(self):
        return len(self.targets) / FREQUENCY_HZ


def monotone_coefficients(points, durations):
    delta = np.diff(points, axis=0)
    slopes = delta / durations[:, None]
    tangents = np.zeros_like(points)
    left, right = slopes[:-1], slopes[1:]
    same_direction = left * right > 0
    np.divide(2 * left * right, left + right, out=tangents[1:-1], where=same_direction)
    start = tangents[:-1] * durations[:, None]
    end = tangents[1:] * durations[:, None]
    return start + end - 2 * delta, 3 * delta - 2 * start - end, start


def braking_start(initial, velocity, lower, upper, max_velocity, max_acceleration):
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
    return brake_end, brake_ticks


def with_braking(targets, initial, velocity, brake_end, brake_ticks):
    if not brake_ticks:
        return targets
    time = np.arange(1, brake_ticks + 1) / FREQUENCY_HZ
    brake = np.tile(initial, (brake_ticks, 1))
    brake[:, :6] += (time * (1 - time / (2 * brake_ticks / FREQUENCY_HZ)))[:, None] * velocity
    brake[-1] = brake_end
    return np.vstack((brake, targets))


def polynomial_peaks(a, b, c):
    critical = np.zeros_like(a)
    np.divide(-b, 3 * a, out=critical, where=a != 0)
    critical = np.clip(critical, 0, 1)
    peak_velocity = np.maximum.reduce((np.abs(c), np.abs(3 * a + 2 * b + c),
                                       np.abs((3 * a * critical + 2 * b) * critical + c)))
    peak_acceleration = np.maximum(np.abs(2 * b[:, :6]), np.abs(6 * a[:, :6] + 2 * b[:, :6]))
    return peak_velocity, peak_acceleration


def retime(points, velocity, lower, upper, max_velocity, max_acceleration, max_ticks):
    """Brake to rest, then interpolate through equally spaced waypoint ticks."""
    initial = points[0]
    brake_end, brake_ticks = braking_start(initial, velocity, lower, upper, max_velocity, max_acceleration)
    points = np.vstack((brake_end, points[1:]))
    a, b, c = monotone_coefficients(points, np.ones(len(points) - 1))
    peak_velocity, peak_acceleration = polynomial_peaks(a, b, c)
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
    targets = with_braking(interpolated.reshape(-1, len(initial)), initial, velocity, brake_end, brake_ticks)
    return RetimedPrefix(targets, tuple(brake_ticks + interval_ticks * i for i in range(1, len(points))),
                         brake_ticks, float(error[..., :6].max()), float(error[..., 6].max()),
                         float(np.abs(brake_end[:6] - initial[:6]).max()))


def retime_variable(points, velocity, lower, upper, max_velocity, max_acceleration, max_ticks):
    """Stretch segments independently in continuous time, then sample a shared clock.

    The curve passes through all waypoints with continuous velocity. Interior
    waypoints may fall between transmission ticks. The last goal is sampled.
    """
    initial = points[0]
    brake_end, brake_ticks = braking_start(initial, velocity, lower, upper, max_velocity, max_acceleration)
    points = np.vstack((brake_end, points[1:]))
    displacement = np.diff(points, axis=0)
    durations = np.maximum(1 / FREQUENCY_HZ, np.max(np.abs(displacement) / max_velocity, axis=1))

    def required_scale(coefficients):
        v, acc = polynomial_peaks(*coefficients)
        return np.maximum(np.max(v / max_velocity, axis=1) / durations,
                          np.sqrt(np.max(acc / max_acceleration, axis=1)) / durations)

    for _ in range(8):
        scale = required_scale(monotone_coefficients(points, durations))
        if scale.max() <= 1.000001:
            break
        durations *= np.maximum(1, scale)

    a, b, c = monotone_coefficients(points, durations)
    scale = max(1., float(required_scale((a, b, c)).max()))
    # Uniform stretching preserves the normalized cubics and can only reduce
    # their derivatives. Round just the terminal time to the transmission grid.
    ticks = math.ceil(FREQUENCY_HZ * durations.sum() * scale - 1e-12)
    total_ticks = brake_ticks + ticks
    if total_ticks > max_ticks:
        raise MotionRejected("duration", f"Retimed prefix requires {total_ticks} ticks, budget is {max_ticks}")
    durations *= ticks / (FREQUENCY_HZ * durations.sum())
    knots = np.r_[0., np.cumsum(durations)]
    sample_time = np.arange(1, ticks + 1) / FREQUENCY_HZ
    segment = np.minimum(np.searchsorted(knots, sample_time, side="right") - 1, len(durations) - 1)
    u = np.clip((sample_time - knots[segment]) / durations[segment], 0., 1.)[:, None]
    offsets = u * ((a[segment] * u + b[segment]) * u + c[segment])
    interpolated = points[segment] + offsets
    interpolated[-1] = points[-1]
    error = np.abs(offsets - u * displacement[segment])
    targets = with_braking(interpolated, initial, velocity, brake_end, brake_ticks)
    return RetimedPrefix(targets, (), brake_ticks, float(error[:, :6].max()), float(error[:, 6].max()),
                         float(np.abs(brake_end[:6] - initial[:6]).max()),
                         tuple(knots[1:] + brake_ticks / FREQUENCY_HZ))
