"""Read, audit and index Cobot Magic episodes without robot dependencies."""

from __future__ import annotations

from argparse import ArgumentParser
from bisect import bisect_right
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from functools import partial
from hashlib import sha256
from io import BytesIO
from itertools import accumulate
import json
from pathlib import Path
import re

import h5py
import numpy as np
from PIL import Image

from .protocol import CAMERAS, EXECUTE, FREQUENCY_HZ, HORIZON, MODEL_CAMERAS, TASKS

SCHEMA = "cobot_magic_measured_v1"
MODEL_SCHEMA = "cobot_magic_right7_v3"
PROPRIO_DIM = 7
RIGHT_SLICE = slice(7, 14)
MODEL_CONTRACT = dict(schema=MODEL_SCHEMA, state_dim=PROPRIO_DIM, state_indices=list(range(PROPRIO_DIM)),
                      state_source_indices=list(range(RIGHT_SLICE.start, RIGHT_SLICE.stop)))
ATTRS = {
    "fps_target": FREQUENCY_HZ,
    "image_encoding": "jpeg",
    "action_source": "next measured follower qpos",
    "units": "radians, gripper width in metres; left then right",
    "timestamp_order": "head,fl,fr,left_joints,left_gripper,right_joints,right_gripper",
}
FIELDS = {
    "observations/qpos": (14, np.dtype("float32")),
    "action": (14, np.dtype("float32")),
    "timestamps": (7, np.dtype("float64")),
    "action_timestamps": (4, np.dtype("float64")),
}
EPISODE = re.compile(r"episode_\d+\.hdf5")


def right_channels(values):
    """Only raw HDF5 arrays go through this boundary."""
    values = np.asarray(values)
    if values.ndim < 1 or values.shape[-1] != RIGHT_SLICE.stop:
        raise ValueError("Expected the raw left-then-right HDF5 channel layout")
    right = values[..., RIGHT_SLICE].copy()
    if not np.isfinite(right).all():
        raise ValueError("Nonfinite right-arm state or action")
    return right


def observation_stamps_ns(raw):
    stamps = np.asarray(raw, dtype=np.float64)
    if stamps.shape != (7,) or not np.isfinite(stamps[[0, 2, 5, 6]]).all():
        raise ValueError("Expected source timestamps from the Cobot Magic HDF5")
    result = tuple(round(float(t) * 1e9) for t in (stamps[0], stamps[2], min(stamps[5:7])))
    if min(result) <= 0:
        raise ValueError("Nonpositive source timestamp")
    return result


def sha256_file(path):
    digest = sha256()
    with Path(path).open("rb") as stream:
        while chunk := stream.read(1 << 20):
            digest.update(chunk)
    return digest.hexdigest()


def decoded_rgb(encoded):
    with Image.open(BytesIO(encoded)) as image:
        if image.format != "JPEG" or image.mode != "RGB" or image.size != (640, 480):
            raise ValueError(f"Expected JPEG RGB 640×480, got {image.format}, {image.mode}, {image.size}")
        return np.array(image, dtype=np.uint8)


def check_header(file, task):
    for name, expected in dict(ATTRS, task=task).items():
        value = file.attrs.get(name)
        if isinstance(value, bytes):
            value = value.decode("utf-8")
        if value != expected:
            raise ValueError(f"Attribute {name}: expected {expected!r}, got {value!r}")
    count = len(file["action"])
    if count < 1:
        raise ValueError("Empty episode")
    for name, (width, dtype) in FIELDS.items():
        dataset = file[name]
        if dataset.shape != (count, width) or dataset.dtype != dtype:
            raise ValueError(f"{name}: expected {(count, width)} {dtype}, got {dataset.shape} {dataset.dtype}")
    for camera in CAMERAS:
        dataset = file[f"observations/images/{camera}"]
        if dataset.shape != (count,) or h5py.check_vlen_dtype(dataset.dtype) != np.dtype("uint8"):
            raise ValueError(f"{camera}: expected one variable-length JPEG byte array per row")
    return count


def audit_episode(path, task, *, decode_all=False):
    with h5py.File(path, "r") as file:
        count = check_header(file, task)
        state, action, stamp, action_stamp = [file[name][:] for name in FIELDS]
        if any(not np.isfinite(values).all() for values in (state, action, stamp, action_stamp)):
            raise ValueError("Nonfinite state, action or time")
        if not np.array_equal(action[:-1], state[1:]):
            raise ValueError("action[:-1] differs from observations/qpos[1:]")
        if not np.array_equal(action_stamp[:-1], stamp[1:, 3:]):
            raise ValueError("action_timestamps[:-1] differs from timestamps[1:, 3:]")
        if (np.any(np.diff(stamp, axis=0) <= 0) or np.any(np.diff(action_stamp, axis=0) <= 0)
                or np.any(action_stamp <= stamp[:, 3:])):
            raise ValueError("Non-increasing source time or nonpositive action lag")
        images = {}
        for camera in CAMERAS:
            frames = file[f"observations/images/{camera}"]
            indices = range(count) if decode_all else sorted({0, count // 2, count - 1})
            jpeg_hashes = set()
            adjacent_pixel_repeats = 0
            previous = None
            for idx in indices:
                data = frames[idx].tobytes()
                try:
                    rgb = decoded_rgb(data)
                except (OSError, ValueError) as error:
                    raise ValueError(f"{camera} frame {idx}: {error}") from error
                jpeg_hashes.add(sha256(data).digest())
                if decode_all and previous is not None and np.array_equal(previous, rgb):
                    adjacent_pixel_repeats += 1
                previous = rgb
            images[camera] = dict(decoded_frames=len(indices), unique_jpeg=len(jpeg_hashes),
                                  adjacent_pixel_repeats=adjacent_pixel_repeats if decode_all else None)
    return dict(rows=count, measured_fps=(count - 1) / (stamp[-1, 0] - stamp[0, 0]) if count > 1 else None,
                duration_s=float(stamp[-1, 0] - stamp[0, 0]),
                max_head_gap_ms=float(1e3 * np.diff(stamp[:, 0]).max()) if count > 1 else None,
                max_stream_skew_ms=float(1e3 * np.ptp(stamp, axis=1).max()),
                median_action_lag_ms=float(1e3 * np.median(action_stamp - stamp[:, 3:])),
                qpos_min=state.min(0).tolist(), qpos_max=state.max(0).tolist(),
                action_min=action.min(0).tolist(), action_max=action.max(0).tolist(),
                action_span=np.ptp(np.vstack((state, action)), axis=0).tolist(),
                images=images)


def audit_file(path, *, task, decode_all, remote):
    entry = dict(file=path.name)
    try:
        entry["bytes"] = path.stat().st_size
        digest = sha256_file(path)
        entry["sha256"] = digest
        if remote is not None and (entry["bytes"], digest) != remote.get(path.name):
            raise ValueError("File differs from the pinned Hub tree")
        entry.update(audit_episode(path, task, decode_all=decode_all), status="verified")
    except (OSError, ValueError, KeyError, TypeError) as error:
        entry.update(status="excluded", reason=str(error))
    return entry


def audit_directory(root, task, *, decode_all=False, hub_tree=None, revision=None, workers=1):
    paths = sorted(p for p in root.glob("episode_*.hdf5") if p.is_file() and EPISODE.fullmatch(p.name))
    if not paths:
        raise ValueError(f"No episode_*.hdf5 in {root}")
    remote = None
    if hub_tree is not None:
        if not revision or not re.fullmatch(r"[0-9a-f]{40}", revision):
            raise ValueError("Supply a pinned Hub revision with --hub-tree")
        remote = {}
        for entry in hub_tree:
            name = Path(entry["path"]).name
            if entry["type"] != "file" or not EPISODE.fullmatch(name):
                continue
            if name in remote or "lfs" not in entry:
                raise ValueError(f"Missing or ambiguous LFS metadata for {name}")
            remote[name] = (entry["size"], entry["lfs"]["oid"])
        if not remote:
            raise ValueError("No episode LFS records in the supplied Hub tree")
    inspect_file = partial(audit_file, task=task, decode_all=decode_all, remote=remote)
    if workers == 1:
        episodes = [inspect_file(path) for path in paths]
    else:
        with ProcessPoolExecutor(max_workers=workers) as executor:
            episodes = list(executor.map(inspect_file, paths))
    seen = {}
    for entry in episodes:
        if entry["status"] == "verified":
            digest = entry["sha256"]
            if digest in seen:
                entry.update(status="excluded", reason=f"Identical contents to {seen[digest]}")
            else:
                seen[digest] = entry["file"]
    return dict(schema=SCHEMA, task=task, revision=revision,
                image_check="all" if decode_all else "sample",
                missing_remote=sorted(remote.keys() - {p.name for p in paths}) if remote is not None else None,
                episodes=episodes)


def freeze_split(audit, *, seed, dev, test, groups=None, smoke=False):
    if audit["schema"] != SCHEMA or audit["image_check"] != "all":
        raise ValueError("A split requires a full image audit")
    if audit["missing_remote"] and not smoke:
        raise ValueError("A training split requires all files from the pinned snapshot")
    entries = [entry for entry in audit["episodes"] if entry["status"] == "verified"]
    if min(dev, test) < 1 or len(entries) <= dev + test:
        raise ValueError("Train, dev and test must all contain verified episodes")
    if groups is not None and any(entry["file"] not in groups for entry in entries):
        raise ValueError("Supply a group for every verified episode")
    buckets = {}
    for entry in entries:
        group = groups[entry["file"]] if groups is not None else entry["sha256"]
        buckets.setdefault(group, []).append(entry)
    if len(buckets) < 3:
        raise ValueError("At least three independent groups are required")
    # Hash ordering is deterministic across platforms and Python versions.
    order = sorted(buckets, key=lambda group: sha256(f"{seed}:{group}".encode()).digest())
    partitions = dict(train=[], dev=[], test=[])
    for group in order[:-1]:
        split = "dev" if len(partitions["dev"]) < dev else "test" if len(partitions["test"]) < test else "train"
        partitions[split].extend({k: e[k] for k in ("file", "sha256", "rows")} | {"group": group}
                                 for e in buckets[group])
    group = order[-1]
    partitions["train"].extend({k: e[k] for k in ("file", "sha256", "rows")} | {"group": group}
                               for e in buckets[group])
    if not partitions["dev"] or not partitions["test"]:
        raise ValueError("Group sizes prevent nonempty train/dev/test under these quotas")
    return dict(schema=SCHEMA, task=audit["task"], revision=audit["revision"], seed=seed,
                role="smoke" if smoke else "training",
                split_unit="group" if groups is not None else "episode", partitions=partitions)


def target_window(actions, start, *, horizon=HORIZON):
    if not 0 <= start < len(actions) or horizon < 1:
        raise ValueError("Require 0 <= start < len(actions) and a positive horizon")
    rows = np.asarray(actions[start:start + horizon], dtype=np.float32)
    target = np.zeros((horizon, rows.shape[1]), dtype=np.float32)
    target[:len(rows)] = rows
    return target, np.arange(horizon) < len(rows)


class Windows:
    """Map-style dataset. RGB and absolute targets are read on demand."""

    def __init__(self, root, split, partition, *, stride=1, cameras=MODEL_CAMERAS):
        if (split["schema"] != SCHEMA or split["task"] not in TASKS or stride < 1
                or not cameras or len(cameras) != len(set(cameras)) or set(cameras) - set(CAMERAS)):
            raise ValueError("Invalid dataset schema, task, stride or camera selection")
        self.episodes = split["partitions"][partition]
        self.partition = partition
        self.task = split["task"]
        self.root = Path(root)
        self.stride = stride
        self.cameras = tuple(cameras)
        self.bounds = list(accumulate((e["rows"] + stride - 1) // stride for e in self.episodes))
        if not self.bounds:
            raise ValueError(f"Empty split: {partition}")
        all_entries = [entry for entries in split["partitions"].values() for entry in entries]
        if len({entry["sha256"] for entry in all_entries}) != len(all_entries):
            raise ValueError("Duplicate checksums in the split")
        for entry in self.episodes:
            name = entry["file"]
            if not EPISODE.fullmatch(name) or sha256_file(self.root / name) != entry["sha256"]:
                raise ValueError(f"Episode mismatch in the frozen split: {name}")

    def __len__(self):
        return self.bounds[-1]

    def __getitem__(self, index):
        if not 0 <= index < len(self):
            raise IndexError(index)
        episode_index = bisect_right(self.bounds, index)
        first = self.bounds[episode_index - 1] if episode_index else 0
        start = (index - first) * self.stride
        entry = self.episodes[episode_index]
        with h5py.File(self.root / entry["file"], "r") as file:
            if check_header(file, self.task) != entry["rows"]:
                raise ValueError("Row count changed after the split")
            state = right_channels(file["observations/qpos"][start])
            target, valid = target_window(file["action"], start)
            target = right_channels(target)
            images = np.stack([decoded_rgb(file[f"observations/images/{camera}"][start].tobytes())
                               for camera in self.cameras])
            stamp = file["timestamps"][start]
            # Preserve sub-frame precision at Unix-epoch magnitudes.
            action_time = np.zeros((HORIZON, 4), dtype=np.float64)
            action_time[valid] = file["action_timestamps"][start:start + int(valid.sum())]
        return dict(images=images, cameras=self.cameras, state=state, target=target,
                    valid=valid, timestamps=stamp, action_timestamps=action_time,
                    episode_sha256=entry["sha256"], start=start, instruction=TASKS[self.task])


def write_new_json(path, value):
    payload = json.dumps(value, ensure_ascii=False, allow_nan=False, indent=2) + "\n"
    with path.open("x", encoding="utf-8") as stream:
        stream.write(payload)


def main():
    parser = ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    audit = commands.add_parser("audit")
    audit.add_argument("root", type=Path)
    audit.add_argument("--task", choices=TASKS, required=True)
    audit.add_argument("--out", type=Path, required=True)
    audit.add_argument("--all-frames", action="store_true")
    audit.add_argument("--workers", type=int, default=1)
    audit.add_argument("--hub-tree", type=Path)
    audit.add_argument("--revision")
    split = commands.add_parser("split")
    split.add_argument("audit", type=Path)
    split.add_argument("--out", type=Path, required=True)
    split.add_argument("--dev", type=int, required=True)
    split.add_argument("--test", type=int, required=True)
    split.add_argument("--seed", type=int, default=101)
    split.add_argument("--groups", type=Path)
    split.add_argument("--smoke", action="store_true")
    args = parser.parse_args()
    if args.command == "audit":
        result = audit_directory(args.root, args.task, decode_all=args.all_frames, revision=args.revision,
                                 hub_tree=json.loads(args.hub_tree.read_text()) if args.hub_tree else None,
                                 workers=args.workers)
        write_new_json(args.out, result)
        print(dict(Counter(e["status"] for e in result["episodes"])))
    else:
        result = freeze_split(json.loads(args.audit.read_text()), seed=args.seed, dev=args.dev, test=args.test,
                              groups=json.loads(args.groups.read_text()) if args.groups else None,
                              smoke=args.smoke)
        result["audit_sha256"] = sha256_file(args.audit)
        write_new_json(args.out, result)
        print({name: len(entries) for name, entries in result["partitions"].items()})


if __name__ == "__main__":
    main()
