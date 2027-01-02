"""Prepare numeric controller-aligned Stack Cans labels without changing HDF5 or the robot profile.

Each input JSONL episode has right-arm qpos, recorded timestamps, an intent
per source action, and the indices of three reviewed transitions. The result
is an offline bank of projected positions and source RGB frame indices.
"""
from argparse import ArgumentParser
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass
import json
from operator import index as integer_index
from pathlib import Path
import re

import h5py
import numpy as np

from .data import check_header, decoded_rgb, right_channels, sha256_file, write_new_json
from .piper_control import Limits
from .piper_execution_optimizer import DT, optimized_prefix
from .piper_trajectory import MotionRejected
from .protocol import EXECUTE, FREQUENCY_HZ, HORIZON, MODEL_CAMERAS, TASKS


PROFILE = Path(__file__).with_name("piper_dry_run_limits.json")
STAGES = ("first_open", "close", "release")
EXPECTED_INTENTS = (1, -1, 1)
TICKS = np.linspace(0, 1, EXECUTE + 1)[1:]
STOP_TO_STOP = np.where(TICKS <= .5, 2 * TICKS**2, 1 - 2 * (1 - TICKS)**2)


@dataclass(frozen=True)
class Teacher:
    states: np.ndarray
    source_position: np.ndarray
    rgb_frame: np.ndarray
    intent: np.ndarray
    event_tick: dict

    def window(self, start):
        if not 0 <= start < len(self.intent) or start % EXECUTE:
            raise ValueError("Window start must be an issued R8 boundary")
        indices = start + np.arange(HORIZON)
        valid = indices < len(self.intent)
        action = self.states[np.minimum(indices + 1, len(self.intent))]
        intent = np.zeros(HORIZON, dtype=np.int8)
        intent[valid] = self.intent[indices[valid]]
        state = self.states[start]
        return dict(state=state, target=action, delta=action[:, :6]-state[:6], valid=valid,
                    intent=intent, rgb_frame=int(self.rgb_frame[start]))


class RetimedEpisode:
    """Resolve RGB from an original HDF5 without copying or rewriting images."""

    def __init__(self, original, bank, record):
        if record["status"] != "verified" or original.name != record["file"]:
            raise ValueError("Use an original, strictly admitted episode")
        arrays = bank / (original.stem + ".npz")
        if sha256_file(original) != record["sha256"] or sha256_file(arrays) != record["arrays_sha256"]:
            raise ValueError("Episode or teacher checksum mismatch")
        event_tick = {name: info["tick"] for name, info in record["events"].items()}
        with np.load(arrays, allow_pickle=False) as data:
            self.teacher = Teacher(data["states"], data["source_position"], data["rgb_frame"],
                                   data["intent"], event_tick)
        self.original = original
        self.task = "stack_cans"

    def __len__(self):
        return len(self.teacher.intent) // EXECUTE

    def __getitem__(self, index):
        index = integer_index(index)
        if not 0 <= index < len(self):
            raise IndexError("R8 sample outside episode")
        start = index * EXECUTE
        sample = self.teacher.window(start)
        frame = sample["rgb_frame"]
        with h5py.File(self.original, "r") as original:
            if frame >= check_header(original, self.task):
                raise ValueError("RGB index exceeds episode")
            images = np.stack([decoded_rgb(original[f"observations/images/{camera}"][frame].tobytes())
                               for camera in MODEL_CAMERAS])
            sample["recorded_state"] = right_channels(original["observations/qpos"][frame])
            sample["recorded_timestamps"] = original["timestamps"][frame]
        return dict(sample, images=images, cameras=MODEL_CAMERAS, instruction=TASKS[self.task],
                    state=sample["state"].astype(np.float32), target=sample["target"].astype(np.float32),
                    delta=sample["delta"].astype(np.float32), start=start)


def motion_capacity(limits):
    """Per-channel reference distance for one R8 from rest to rest."""
    t = np.arange(EXECUTE + 1)[:, None] * DT
    speed = np.minimum(limits.max_velocity[:6],
                       np.minimum(t, t[-1]-t)*limits.max_joint_acceleration)
    # Integrate the continuous, piecewise-linear velocities at the tick nodes.
    joint = ((speed[:-1] + speed[1:])*0.5).sum(axis=0) * DT
    # Half the jaw's linear travel because the shared progress curve has peak slope 2.
    return np.r_[joint, .5 * EXECUTE * DT * limits.max_velocity[6]]


def make_teacher(qpos, intent, events, limits, *, utilization=.9):
    qpos = np.asarray(qpos, dtype=np.float64)
    intent = np.asarray(intent)
    if (qpos.ndim != 2 or qpos.shape[1] != 7 or not np.isfinite(qpos).all()
            or intent.shape != (len(qpos),) or not np.isin(intent, (-1, 0, 1)).all()
            or not 0 < utilization <= 1):
        raise ValueError("Malformed source state, intent or utilization")
    if np.any(qpos[0] < limits.lower) or np.any(qpos[0] > limits.upper):
        raise MotionRejected("start_bounds", "Recorded initial query remains outside nominal bounds")
    if np.any(qpos < limits.lower-limits.measurement_tolerance) or np.any(qpos > limits.upper+limits.measurement_tolerance):
        raise MotionRejected("demonstration_bounds", "Recorded path leaves the measurement envelope")
    event_indices = [events.get(name) for name in STAGES]
    if any(type(idx) is not int for idx in event_indices):
        raise MotionRejected("event_unreviewed", "All three grip transitions require a source marker")
    cuts = [0, *event_indices, len(qpos)-1]
    if not all(a < b for a, b in zip(cuts[:-1], cuts[1:], strict=True)):
        raise MotionRejected("event_order", "Grip events are outside the episode or out of order")
    if any(intent[idx] != sign for idx, sign in zip(event_indices, EXPECTED_INTENTS, strict=True)):
        raise MotionRejected("event_label", "A marked transition does not have its reviewed intent")

    path = np.clip(qpos, limits.lower, limits.upper)
    capacity = motion_capacity(limits)
    states = [qpos[:1].copy()]
    source = [np.zeros(1)]
    zero_velocity = np.zeros(6)
    step = np.max(np.abs(np.diff(path, axis=0)) / capacity, axis=1)
    # Keep source time even when the expert holds still. Without this floor
    # repeated equal poses would erase camera frames and task dwell.
    distance = np.r_[0., np.cumsum(np.maximum(step, 1/EXECUTE))]
    cycles = max(1, int(np.ceil(distance[-1] / utilization)))
    boundaries = np.linspace(0, distance[-1], cycles+1)
    source_knots = np.arange(len(path))
    for left, right in zip(boundaries[:-1], boundaries[1:], strict=True):
        progress = left + STOP_TO_STOP * (right-left)
        wanted = np.column_stack([np.interp(progress, distance, channel) for channel in path.T])
        projected = optimized_prefix(wanted, states[-1][-1], zero_velocity, limits, end_at_rest=True)
        states.append(projected)
        source.append(np.interp(progress, distance, source_knots))
    t = np.concatenate(source)
    rgb = np.floor(t + 1e-9).astype(np.int32)
    # action[i] in the HDF5 reaches qpos[i+1]. When a target sits exactly
    # on i+1 it therefore takes the label at i, not that of the next action.
    action = np.clip(np.ceil(t[1:] - 1e-9).astype(int) - 1, 0, len(intent)-2)
    remapped = intent[action].astype(np.int8)
    # Preserve transitions within an R8. Forcing each marked event to a fresh
    # boundary would remove all executed supervision from earlier RGB frames.
    ticks = np.searchsorted(action, event_indices)
    if np.any(ticks >= len(action)) or any(a >= b for a, b in zip(ticks, ticks[1:])):
        raise MotionRejected("event_remap", "A transition was lost after resampling")
    if not np.array_equal(remapped[ticks], EXPECTED_INTENTS):
        raise MotionRejected("event_remap", "Remapping changed the intent at a marked transition")
    return Teacher(np.concatenate(states), t, rgb, remapped, dict(zip(STAGES, map(int, ticks), strict=True)))


def diagnostics(teacher, qpos, stamps, limits):
    if stamps.shape != (len(qpos), 7) or not np.isfinite(stamps).all() or np.any(np.diff(stamps[:, 5]) <= 0):
        raise ValueError("Invalid source timestamps")
    indices = np.arange(0, len(teacher.intent), EXECUTE)
    start = teacher.states[indices]
    end = teacher.states[indices+EXECUTE]
    frame = teacher.rgb_frame[indices]
    delta = end[:, :6]-start[:, :6]
    aligned = np.abs(start - qpos[frame])
    paired = np.all(aligned <= limits.tracking_tolerance, axis=1)
    skew = np.ptp(stamps[frame][:, (0, 2, 5, 6)], axis=1)*1000
    directed = np.diff(qpos[teacher.rgb_frame[::EXECUTE], :6], axis=0)
    moving = np.linalg.norm(directed, axis=1) > .001
    segment_variation = np.abs(np.diff(teacher.states[:, :6], axis=0)).sum(axis=0)
    original_variation = np.abs(np.diff(qpos[:, :6], axis=0)).sum(axis=0)
    paired_event = {}
    for name, tick in teacher.event_tick.items():
        before = indices[(indices < tick) & (indices + HORIZON > tick)]
        inside = before[before + EXECUTE > tick]
        paired_event[name] = dict(tick=tick, label=int(teacher.intent[tick]),
                                  source_frame=int(teacher.rgb_frame[tick]),
                                  past_observations_in_h20=len(before),
                                  past_observations_in_r8=len(inside))
    return dict(cycles=len(indices), source_seconds=float(stamps[-1, 5]-stamps[0, 5]),
                execution_seconds=len(teacher.intent)/FREQUENCY_HZ,
                projection_clip_source_samples=int(np.count_nonzero(np.any(
                    (qpos < limits.lower) | (qpos > limits.upper), axis=1))),
                rgb_repeat_fraction=float(np.mean(np.diff(frame) == 0)) if len(frame)>1 else 0.,
                camera_source_skew_ms_p50_p95=np.percentile(skew, [50, 95]).tolist(),
                outside_pose_pairing_windows=int(np.count_nonzero(~paired)),
                arm_rgb_mismatch_rad_p50_p95=np.percentile(aligned[:, :6].max(axis=1), [50, 95]).tolist(),
                jaw_rgb_mismatch_mm_p50_p95=np.percentile(aligned[:, 6]*1000, [50, 95]).tolist(),
                arm_endpoint_motion_rad_p10_p50_p90=np.percentile(np.abs(delta).max(axis=1), [10, 50, 90]).tolist(),
                r8_motion_windows_ge_1mrad=int(np.count_nonzero(np.abs(delta).max(axis=1) >= .001)),
                arc_retention=float(segment_variation.sum()/max(original_variation.sum(), 1e-15)),
                direction_agreement=float(np.mean((delta*directed).sum(axis=1)[moving] > 0)) if moving.any() else None,
                absolute_r8_hold_mae_rad=float(np.abs(teacher.states[indices[:,None] + np.arange(1, EXECUTE+1), :6]
                                                     -start[:, None, :6]).mean()),
                events=paired_event)


def prepare_episode(job):
    row, limits, out, utilization, audit_zero = job
    if not re.fullmatch(r"episode_\d+\.hdf5", row["file"]) or row["partition"] not in ("train", "dev"):
        raise ValueError("Expected frozen train and dev records only")
    base = {k: row[k] for k in ("file", "partition", "sha256")}
    qpos = np.asarray(row["qpos"], dtype=np.float64)
    nominal_start = qpos[0]
    start_violation = np.flatnonzero((nominal_start < limits.lower) | (nominal_start > limits.upper))
    width_control = (audit_zero and start_violation.tolist() == [6]
                     and limits.lower[6] == 0
                     and -limits.measurement_tolerance[6] <= nominal_start[6] < 0)
    source = qpos
    if width_control:
        source = qpos.copy()
        source[0, 6] = 0
        base["source_start_width_m"] = float(nominal_start[6])
    try:
        teacher = make_teacher(source, row["intent"], row["events"], limits, utilization=utilization)
    except MotionRejected as ex:
        return dict(base, status=ex.reason, detail=str(ex))
    stats = diagnostics(teacher, qpos, np.asarray(row["timestamps"], dtype=np.float64), limits)
    file = out / (Path(row["file"]).stem + ".npz")
    np.savez_compressed(file, states=teacher.states, source_position=teacher.source_position,
                        rgb_frame=teacher.rgb_frame, intent=teacher.intent)
    status = "width_zero_control" if width_control else "verified"
    return dict(base, status=status, arrays_sha256=sha256_file(file), **stats)


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    parser.add_argument("out", type=Path)
    parser.add_argument("--profile", type=Path, default=PROFILE)
    parser.add_argument("--workers", type=int, default=1)
    parser.add_argument("--utilization", type=float, default=.9)
    parser.add_argument("--audit-zero-width", action="store_true",
                        help="Offline sensitivity control, excluded from the strict dataset adapter")
    args = parser.parse_args()
    header, *rows = map(json.loads, args.source.read_text().splitlines())
    if len({r["file"] for r in rows}) != len(rows) or len({r["sha256"] for r in rows}) != len(rows):
        raise ValueError("Overlapping episodes")
    limits = Limits.from_mapping(json.loads(args.profile.read_text()))
    args.out.mkdir(parents=True, exist_ok=False)
    jobs = ((row, limits, args.out, args.utilization, args.audit_zero_width) for row in rows)
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        records = []
        for result in pool.map(prepare_episode, jobs):
            records.append(result)
            print(result["partition"], result["file"], result["status"], result.get("cycles", ""), flush=True)
    counts = {group: dict(Counter(r["status"] for r in records if r["partition"] == group))
              for group in ("train", "dev")}
    write_new_json(args.out / "manifest.json", dict(
        schema="stack_cans_retimed_numeric_v1", profile_sha256=sha256_file(args.profile),
        source=header, source_export_sha256=sha256_file(args.source),
        data_origin="recorded_rgb_frame_index_plus_offline_projected_right_arm",
        utilization=args.utilization, audit_zero_width=args.audit_zero_width, commands_published=0,
        counts=counts, episodes=records))


if __name__ == "__main__":
    main()
