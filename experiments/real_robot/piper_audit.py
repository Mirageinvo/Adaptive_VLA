"""Audit recorded Stack Cans starts against the strict PiPER command envelope."""

from argparse import ArgumentParser
import json
from pathlib import Path

import h5py
import numpy as np

from .data import check_header, sha256_file
from .piper_control import Limits, PIPER_LOWER, PIPER_UPPER
from .protocol import EXECUTE, JOINT_ORDER


def count_violations(rows, lower, upper):
    mask = (rows < lower) | (rows > upper)
    return dict(rows=int(mask.any(axis=1).sum()), by_channel={key: int(count) for key, count in
                zip((*JOINT_ORDER, "gripper"), mask.sum(axis=0), strict=True)},
                first_violating_index=int(np.flatnonzero(mask.any(axis=1))[0]) if mask.any() else None)


def audit(path, task, profile=None):
    lower, upper = (profile.lower, profile.upper) if profile else (np.array(PIPER_LOWER), np.array(PIPER_UPPER))
    with h5py.File(path, "r") as file:
        count = check_header(file, task)
        sensed = file["observations/qpos"][:, 7:].astype(float)
        commands = file["action"][:, 7:].astype(float)
    if not count or not np.isfinite(sensed).all() or not np.isfinite(commands).all():
        raise ValueError("Expected nonempty finite telemetry and command targets")
    result = dict(task=task, source_sha256=sha256_file(path), rows=count, units="rad and m",
                  first_measured_right=sensed[0].tolist(), first_target_right=commands[0].tolist(),
                  first_prefix=count_violations(commands[:EXECUTE], lower, upper),
                  command_targets=count_violations(commands, lower, upper),
                  measured_outside_command_bounds=count_violations(sensed, lower, upper))
    if profile:
        result["measured_outside_feedback_tolerance"] = count_violations(
            sensed, lower - profile.measurement_tolerance, upper + profile.measurement_tolerance)
    return result


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("episode", type=Path)
    parser.add_argument("--task", choices=("stack_cans", "pick_place_green_beans"), default="stack_cans")
    parser.add_argument("--limits", type=Path)
    args = parser.parse_args()
    profile = Limits.from_mapping(json.loads(args.limits.read_text())) if args.limits else None
    print(json.dumps(audit(args.episode, args.task, profile), indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
