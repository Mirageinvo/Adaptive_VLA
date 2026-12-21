#!/usr/bin/env python3
"""Can/PH: inspect HDF5 metadata, replay raw actions and export image datasets."""

import argparse
from contextlib import contextmanager
import hashlib
from importlib import metadata
import json
import os
from pathlib import Path
import platform
import random
import re
import socket
import subprocess
import sys


from robomimic_actions import DIM
from robomimic_tasks import CAMERAS, TASK_ENVS, TASKS, proprio_keys, task_from_env, task_paths


ROOT = Path("data/robomimic/can_ph_v15")
SOURCE = ROOT / "source/demo_v15.hdf5"
REPORTS = Path("reports/robomimic/can_ph_v15")
REPLAY_REPORT = REPORTS / "replay.json"
MINI = ROOT / "mini_image.hdf5"
FULL = ROOT / "full_image.hdf5"
CAN_SHA256 = TASKS["can"].source_sha256
SQUARE_SHA256 = TASKS["square"].source_sha256
SQUARE_ROOT = ROOT.with_name("square_ph_v15")
SQUARE_REPORTS = REPORTS.with_name("square_ph_v15")
PROPRIO = proprio_keys("can")
PREFIX = (0, 4, 8)


def sha256(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def as_text(value):
    return value.decode("utf-8") if isinstance(value, bytes) else str(value)


def source_metadata(dataset, task="can"):
    env = json.loads(as_text(dataset["data"].attrs["env_args"]))
    if env["env_name"] != TASK_ENVS[task]:
        raise SystemExit(f"Expected {TASK_ENVS[task]}, got {env['env_name']}")
    return env


def robosuite_version(env):
    version = str(env.get("env_version", "")).removeprefix("v")
    if not re.fullmatch(r"\d+\.\d+\.\d+", version):
        raise SystemExit(f"Unrecognized robosuite version in env_args: {env.get('env_version')!r}")
    return version


@contextmanager
def checked_source(path, expected_sha256, task="can"):
    import h5py

    digest = sha256(path)
    if digest != expected_sha256:
        raise SystemExit(f"{path}: SHA-256 mismatch ({digest})")
    with h5py.File(path, "r") as f:
        env_meta = source_metadata(f, task)
        requested = robosuite_version(env_meta)
        installed = metadata.version("robosuite")
        if installed != requested:
            raise SystemExit(f"Dataset requests robosuite {requested}, installed {installed}")
        yield f, env_meta, digest


def source_splits(dataset, seed):
    demos = sorted(dataset["data"], key=lambda name: int(name.rsplit("_", maxsplit=1)[1]))
    return read_masks(dataset, demos, seed)


def write_json(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f".{path.name}.tmp")
    tmp.write_text(json.dumps(value, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    tmp.replace(path)


@contextmanager
def lock_output(path):
    import fcntl

    path = path.resolve()
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.with_name(f".{path.name}.lock").open("a") as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError as exc:
            raise SystemExit(f"{path}: another process holds the output lock") from exc
        yield


def mark_replay_started(report):
    write_json(report, {"passed": False, "status": "incomplete"})


def raw_success(row):
    return row["success"] and row["executed_steps"] == row["recorded_steps"]


def require_passed_replay(report, dataset, *, source_sha256=None, task="can"):
    """Bind the fitcheck input to a completed replay through its content hash."""
    try:
        payload = report.read_bytes()
        result = json.loads(payload)
    except (OSError, ValueError) as exc:
        raise SystemExit(f"{report}: cannot read the replay report: {exc}") from exc
    if not isinstance(result, dict) or result.get("passed") is not True:
        raise SystemExit(f"{report}: current replay has not passed")
    if source_sha256 is not None and result.get("source_sha256") != source_sha256:
        raise SystemExit(f"{report}: replay belongs to a different raw dataset")
    if task != "can" or result.get("source_sha256") == SQUARE_SHA256:
        validation = result.get("validation_raw", {})
        if (result.get("fresh_prefix_bitwise") is not True or len(validation) != 20
                or not all(raw_success(row) for row in validation.values())):
            raise SystemExit(f"{report}: {task} needs all 20 raw validation successes and a matching fresh prefix")
    mini = result.get("mini")
    expected = mini.get("sha256") if isinstance(mini, dict) else None
    if not isinstance(expected, str) or not re.fullmatch(r"[0-9a-f]{64}", expected):
        raise SystemExit(f"{report}: no valid SHA-256 for the replay mini dataset")
    try:
        actual = sha256(dataset)
    except OSError as exc:
        raise SystemExit(f"{dataset}: cannot read the replay mini dataset: {exc}") from exc
    if actual != expected:
        raise SystemExit(f"{dataset}: SHA-256 does not match the passed replay in {report}")
    evidence = dict(report=str(report.resolve()), report_sha256=hashlib.sha256(payload).hexdigest(), mini_sha256=expected)
    if task != "can" or result.get("source_sha256") == SQUARE_SHA256:
        evidence["validation"] = list(validation)
    return evidence


def read_masks(dataset, demos, seed):
    """Respect the source split or assign whole episodes to a shared split."""
    if len(demos) < 2:
        raise SystemExit("At least two demonstrations are required for train and validation")
    all_demos = set(demos)
    if any(f"mask/{name}" in dataset for name in ("train", "valid")):
        if not all(f"mask/{name}" in dataset for name in ("train", "valid")):
            raise SystemExit("Can/PH source must provide both masks or neither")
        groups = {name: [as_text(v) for v in dataset[f"mask/{name}"][:]] for name in ("train", "valid")}
        train, val = map(set, groups.values())
        if (not train or not val or train & val or train | val != all_demos
                or any(len(set(rows)) != len(rows) for rows in groups.values())):
            raise SystemExit("Can/PH source train/valid masks overlap or do not cover the data")
        return {name: sorted(rows, key=demos.index) for name, rows in groups.items()}, "source"
    ranked = sorted(demos, key=lambda name: hashlib.sha256(f"{seed}|{name}".encode()).digest())
    valid = set(ranked[:max(1, round(len(demos) * 0.1))])
    return {"train": [d for d in demos if d not in valid], "valid": [d for d in demos if d in valid]}, "hash"


def episode(data, name, *, action_dim=DIM):
    import numpy as np
    from robomimic_actions import recorded_actions

    demo = data[name]
    actions, states = recorded_actions(demo["actions"][:], dimension=action_dim), demo["states"][:]
    if (actions.ndim != 2 or states.ndim != 2 or len(actions) != len(states)
            or not np.isfinite(states).all()):
        raise ValueError(f"{name}: invalid actions or states")
    initial = {"model": as_text(demo.attrs["model_file"]), "states": states[0]}
    if "ep_meta" in demo.attrs:
        initial["ep_meta"] = as_text(demo.attrs["ep_meta"])
    return actions, states, initial


@contextmanager
def environment(env_meta, seed, image_size=None, *, cameras=None, proprio=None):
    import numpy as np
    import robomimic.utils.env_utils as env_utils
    import robomimic.utils.obs_utils as obs_utils

    random.seed(seed)
    np.random.seed(seed)
    if image_size is None:
        proprio = proprio or proprio_keys(task_from_env(env_meta))
        obs_utils.initialize_obs_modality_mapping_from_dict({"low_dim": list(proprio), "rgb": []})
        env = env_utils.create_env_from_metadata(env_meta=env_meta, render=False,
                                                 render_offscreen=False, use_image_obs=False)
    else:
        env = env_utils.create_env_for_data_processing(
            env_meta=env_meta, camera_names=list(cameras or TASKS[task_from_env(env_meta)].cameras), camera_height=image_size,
            camera_width=image_size, reward_shaping=False,
        )
    try:
        yield env
    finally:
        env.env.close()


def raw_replay(env_meta, actions, states, initial, seed, state_atol, *, transport_subtasks=False):
    import numpy as np

    first_success = None
    first_difference = None
    max_difference = 0.0
    steps = 0
    subtasks = dict(trash=None, payload=None)
    with environment(env_meta, seed) as env:
        lower, upper = env.env.action_spec
        outside = int(np.count_nonzero(np.any((actions < lower) | (actions > upper), axis=1)))
        env.reset()
        env.reset_to(initial)
        extra = {}
        if transport_subtasks:
            start = np.ascontiguousarray(env.env.sim.get_state().flatten(), dtype="<f8")
            extra.update(first_subtask_steps=subtasks, state_sha256=hashlib.sha256(start.tobytes()).hexdigest())
        for i, action in enumerate(actions):
            actual = np.asarray(env.env.sim.get_state().flatten())
            if actual.shape != states[i].shape or not np.isfinite(actual).all():
                raise ValueError(f"Unexpected simulator state at action {i}")
            distance = float(np.max(np.abs(actual - states[i])))
            max_difference = max(distance, max_difference)
            if first_difference is None and distance > state_atol:
                first_difference = i
            _, _, done, _ = env.step(action)
            steps = i + 1
            if first_success is None and env.is_success()["task"]:
                first_success = steps
            if transport_subtasks:
                group = env.env.transport
                if subtasks["trash"] is None and group.trash_in_trash_bin:
                    subtasks["trash"] = steps
                if subtasks["payload"] is None and group.payload_in_target_bin:
                    subtasks["payload"] = steps
            if done:
                break
    return dict(success=first_success is not None, first_success_step=first_success,
                executed_steps=steps, recorded_steps=len(actions), first_state_difference=first_difference,
                max_state_difference=max_difference, actions_outside_controller_bounds=outside,
                controller_bounds=[np.asarray(lower).tolist(), np.asarray(upper).tolist()], **extra)


def prefix_trace(env, actions, initial):
    import numpy as np

    obs = env.reset_to(initial)
    trace = {}
    for step in range(PREFIX[-1] + 1):
        if step:
            obs, _, done, _ = env.step(actions[step - 1])
            if done and step < PREFIX[-1]:
                raise RuntimeError(f"Prefix terminated before step {PREFIX[-1]} at {step}")
        if step in PREFIX:
            sim = env.env.sim
            trace[step] = {key: np.array(value, copy=True) for key, value in obs.items()}
            trace[step].update(sim_state=np.array(sim.get_state().flatten(), copy=True),
                               qpos=np.array(sim.data.qpos, copy=True),
                               qvel=np.array(sim.data.qvel, copy=True),
                               qacc_warmstart=np.array(sim.data.qacc_warmstart, copy=True))
    return trace


def compare_traces(left, right):
    import numpy as np

    result = {}
    for step in PREFIX:
        if left[step].keys() != right[step].keys():
            raise RuntimeError(f"Prefix observations have different keys at step {step}")
        row = {}
        for key, a in left[step].items():
            b = right[step][key]
            if a.shape != b.shape or a.dtype != b.dtype or not np.isfinite(a).all() or not np.isfinite(b).all():
                raise RuntimeError(f"Incompatible prefix arrays at step {step}: {key}")
            row[key] = dict(bitwise=a.tobytes() == b.tobytes(),
                            max_abs=float(np.abs(a.astype(np.float64) - b).max(initial=0)))
        result[str(step)] = row
    return result


def prefix_audit(env_meta, actions, initial, seed, image_size):
    with environment(env_meta, seed, image_size) as first:
        first.reset()
        a = prefix_trace(first, actions, initial)
        first.reset()
        reused = prefix_trace(first, actions, initial)
    with environment(env_meta, seed, image_size) as second:
        second.reset()
        b = prefix_trace(second, actions, initial)
    return dict(fresh_fresh=compare_traces(a, b), fresh_reused=compare_traces(a, reused))


def export_images(path, source, env_meta, chosen, seed, size, digest, conversion=None, *,
                  cameras=None, proprio=None, action_dim=None):
    """Observe archived state t before action t, with rewards from reachable t+1."""
    import h5py
    import numpy as np

    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f".{path.name}.tmp")
    total = 0
    label = path.stem
    task = task_from_env(env_meta)
    cameras = cameras or TASKS[task].cameras
    proprio = proprio or proprio_keys(task)
    action_dim = action_dim or TASKS[task].action_dim
    with environment(env_meta, seed, size, cameras=cameras, proprio=proprio) as env, h5py.File(tmp, "w") as target:
        data = target.create_group("data")
        data.attrs["env_args"] = json.dumps(env.serialize())
        data.attrs["source_sha256"] = digest
        if conversion is not None:
            data.attrs["conversion"] = json.dumps(conversion, sort_keys=True)
        selected_keys = (*proprio, *(f"{camera}_image" for camera in cameras))
        for split, names in chosen.items():
            for name in names:
                actions, states, initial = episode(source["data"], name, action_dim=action_dim)
                env.reset()
                obs = env.reset_to(initial)
                rows = data.create_group(name)
                for key, value in source["data"][name].attrs.items():
                    rows.attrs[key] = value
                rows.attrs["num_samples"] = len(actions)
                total += len(actions)
                rows.create_dataset("actions", data=actions)
                rows.create_dataset("states", data=states)
                observations = {}
                for key in selected_keys:
                    value = obs[key]
                    image = key.endswith("_image")
                    if image and (value.shape != (size, size, 3) or value.dtype != np.uint8):
                        raise RuntimeError(f"{name}: expected uint8 RGB frames for {key}")
                    observations[key] = rows.create_dataset(
                        f"obs/{key}", shape=(len(actions), *value.shape), dtype=value.dtype,
                        chunks=(1, *value.shape) if image else None, compression="gzip", compression_opts=1)
                rewards = rows.create_dataset("rewards", shape=(len(actions),), dtype=np.float32)
                dones = rows.create_dataset("dones", shape=(len(actions),), dtype=np.uint8)
                for t in range(len(actions)):
                    for key, dataset in observations.items():
                        dataset[t] = obs[key]
                    if t + 1 < len(actions):
                        obs = env.reset_to({"states": states[t + 1]})
                    else:
                        env.step(actions[t])
                    rewards[t] = env.get_reward()
                    dones[t] = t + 1 == len(actions) or env.is_success()["task"]
                print(f"{label} {split}/{name}: {len(actions)} steps", flush=True)
            target.create_dataset(f"mask/{split}", data=np.asarray(names, dtype="S"))
        data.attrs["total"] = total
    tmp.replace(path)
    return total


def show_metadata(args):
    import h5py

    with h5py.File(args.source, "r") as f:
        env_meta = source_metadata(f, args.task)
    if args.version_only:
        print(robosuite_version(env_meta))
    else:
        print(json.dumps(env_meta, indent=2))


def run(args):
    report = args.reports / "replay.json"
    mark_replay_started(report)

    import numpy as np

    with checked_source(args.source, args.source_sha256, args.task) as (f, env_meta, digest):
        demos = sorted(f["data"], key=lambda name: int(name.rsplit("_", maxsplit=1)[1]))
        split, split_source = read_masks(f, demos, args.seed)
        if len(split["train"]) < args.mini_count - 1:
            raise SystemExit("Not enough source episodes for the mini train/valid split")
        chosen = {"train": split["train"][:args.mini_count - 1], "valid": split["valid"][:1]}
        mandatory = list(chosen["train"] + chosen["valid"])
        remaining = [d for d in demos if d not in mandatory]
        count = min(args.replay_count, len(demos)) - len(mandatory)
        selected = mandatory + [remaining[i] for i in np.linspace(0, len(remaining) - 1, count, dtype=int)]
        write_json(args.reports / "environment.json", dict(
            source=str(args.source.resolve()), sha256=digest, env_args=env_meta,
            python=sys.version, executable=sys.executable, host=socket.gethostname(), platform=platform.platform(),
            repo=subprocess.run(["git", "rev-parse", "HEAD"], capture_output=True, text=True, check=False).stdout.strip(),
            runner_sha256=sha256(Path(__file__)),
            packages={p: metadata.version(p) for p in ("numpy", "h5py", "robomimic", "robosuite", "mujoco", "torch")},
            freeze=subprocess.check_output([sys.executable, "-m", "pip", "freeze"], text=True).splitlines(),
            renderer={name: os.environ.get(name) for name in ("MUJOCO_GL", "PYOPENGL_PLATFORM", "CUDA_VISIBLE_DEVICES")},
            render_size=args.image_size, cameras=TASKS[args.task].cameras, state_atol=args.state_atol, seed=args.seed,
            split_source=split_source, split=split, mini_split=chosen))
        replay = dict(raw={}, prefix={}, passed=False, status="incomplete",
                      source_sha256=digest, state_atol=args.state_atol)
        validation = split["valid"] if args.task != "can" else []
        if args.task != "can":
            if len(validation) != 20:
                raise SystemExit(f"{args.task} needs 20 validation demonstrations for the replay check")
            replay["validation_raw"] = {}
        selected_set = set(selected)
        for name in dict.fromkeys([*selected, *validation]):
            actions, states, initial = episode(f["data"], name, action_dim=TASKS[args.task].action_dim)
            row = raw_replay(env_meta, actions, states, initial, args.seed, args.state_atol)
            if name in selected_set:
                replay["raw"][name] = row
            if name in validation:
                replay["validation_raw"][name] = row
            write_json(report, replay)
            print(f"raw {name}: {row['executed_steps']}/{row['recorded_steps']}, success={row['success']}, "
                  f"first_success_step={row['first_success_step']}", flush=True)
        name = mandatory[0]
        actions, _, initial = episode(f["data"], name, action_dim=TASKS[args.task].action_dim)
        if len(actions) < PREFIX[-1]:
            raise SystemExit(f"{name} is shorter than the prefix")
        replay["prefix"][name] = prefix_audit(env_meta, actions, initial, args.seed, args.image_size)
        fresh = replay["prefix"][name]["fresh_fresh"]
        fresh_ok = all(v["bitwise"] for step in fresh.values() for v in step.values())
        replay.update(raw_successes=sum(r["success"] for r in replay["raw"].values()),
                      fresh_prefix_bitwise=fresh_ok)
        if args.task != "can":
            required = replay["validation_raw"]
            replay["validation_raw_successes"] = sum(map(raw_success, required.values()))
            print(f"{args.task} validation raw replay: {replay['validation_raw_successes']}/20", flush=True)
        else:
            required = replay["raw"]
        raw_ok = all(map(raw_success, required.values()))
        write_json(report, replay)
        export_images(args.mini, f, env_meta, chosen, args.seed, args.image_size, digest)
        replay.update(mini={"path": str(args.mini.resolve()), "sha256": sha256(args.mini)},
                      passed=raw_ok and fresh_ok, status="completed")
        write_json(report, replay)
    print(f"{report}: raw SR {replay['raw_successes']}/{len(replay['raw'])}, "
          f"fresh prefix bitwise={fresh_ok}, mini={args.mini}")
    if not replay["passed"]:
        raise SystemExit("Raw replay or fresh-prefix check requires investigation")


def verify(args):
    evidence = require_passed_replay(args.report, args.dataset, task=args.task)
    print(f"{args.dataset}: SHA-256 {evidence['mini_sha256']} matches the passed replay")


def convert(args):
    import h5py

    auth = require_passed_replay(args.replay_report, args.mini, source_sha256=args.source_sha256, task=args.task)
    report = args.reports / "full_dataset.json"
    protected = {p.resolve() for p in (args.source, args.mini, args.replay_report)}
    outputs = {args.out.resolve(), report.resolve()}
    if len(outputs) != 2 or outputs & protected:
        raise SystemExit("The full dataset and its manifest need separate output files")
    with (lock_output(args.out), lock_output(report),
          checked_source(args.source, args.source_sha256, args.task) as (f, env_meta, digest)):
        split, split_source = source_splits(f, args.seed)
        if args.task != "can" and set(auth["validation"]) != set(split["valid"]):
            raise SystemExit("Replay did not cover the conversion validation split")
        identity = dict(source_sha256=digest, split=split, split_source=split_source,
                        image_size=args.image_size, cameras=list(TASKS[args.task].cameras), seed=args.seed,
                        robosuite=robosuite_version(env_meta), mujoco=metadata.version("mujoco"))
        manifest = dict(input=identity, replay=auth, dataset=dict(path=str(args.out.resolve())))
        if args.out.is_file():
            with h5py.File(args.out, "r") as out:
                embedded = json.loads(as_text(out["data"].attrs.get("conversion", "null")))
                if embedded != identity or source_splits(out, args.seed)[0] != split:
                    raise SystemExit(f"{args.out}: existing dataset does not match the requested conversion")
                steps = int(out["data"].attrs["total"])
            output_sha256 = sha256(args.out)
            if report.is_file():
                saved = json.loads(report.read_text(encoding="utf-8"))
                saved_dataset = saved["dataset"]
                recovering = (saved.get("status") == "incomplete"
                              and saved_dataset.get("path") == manifest["dataset"]["path"])
                if saved["input"] != identity or (not recovering and saved_dataset.get("sha256") != output_sha256):
                    raise SystemExit(f"{report}: manifest does not match the existing dataset")
            print(f"{args.out}: verified existing full dataset", flush=True)
        else:
            write_json(report, dict(manifest, status="incomplete"))
            print(f"Converting {args.task}/PH: {len(split['train'])} train, {len(split['valid'])} valid", flush=True)
            steps = export_images(args.out, f, env_meta, split, args.seed, args.image_size, digest, identity)
            output_sha256 = sha256(args.out)
        manifest["dataset"]["sha256"] = output_sha256
        write_json(report, dict(manifest, status="completed", steps=steps))
    print(f"{args.out}: {steps} steps. Manifest {report}", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(required=True)
    inspect = sub.add_parser("metadata", help="Read env_args with only h5py installed")
    inspect.add_argument("--source", type=Path)
    inspect.add_argument("--version-only", action="store_true")
    inspect.set_defaults(handler=show_metadata)
    begin = sub.add_parser("begin", help="Invalidate a prior replay before starting setup")
    begin.add_argument("--report", type=Path, default=REPLAY_REPORT)
    begin.set_defaults(handler=lambda args: mark_replay_started(args.report))
    check = sub.add_parser("verify", help="Verify that a mini dataset came from a passed replay")
    check.add_argument("--report", type=Path, default=REPLAY_REPORT)
    check.add_argument("--dataset", type=Path, default=MINI)
    check.add_argument("--task", choices=TASK_ENVS, default="can")
    check.set_defaults(handler=verify)
    replay = sub.add_parser("run", help="Replay raw actions, compare fresh starts and convert a mini dataset")
    replay.add_argument("--source", type=Path)
    replay.add_argument("--source-sha256")
    replay.add_argument("--reports", type=Path)
    replay.add_argument("--mini", type=Path)
    replay.add_argument("--replay-count", type=int, default=10)
    replay.add_argument("--mini-count", type=int, choices=(2, 3), default=3)
    replay.add_argument("--image-size", type=int, default=224)
    replay.add_argument("--state-atol", type=float, default=1e-6)
    replay.add_argument("--seed", type=int, default=101)
    replay.set_defaults(handler=run)
    full = sub.add_parser("convert", help="Export the full Can/PH image dataset after replay")
    full.add_argument("--source", type=Path)
    full.add_argument("--source-sha256")
    full.add_argument("--replay-report", type=Path)
    full.add_argument("--mini", type=Path)
    full.add_argument("--out", type=Path)
    full.add_argument("--reports", type=Path)
    full.add_argument("--image-size", type=int, default=224)
    full.add_argument("--seed", type=int, default=101)
    full.set_defaults(handler=convert)
    for command in (inspect, replay, full):
        command.add_argument("--task", choices=TASK_ENVS, default="can")
    args = parser.parse_args()
    if args.handler in (run, convert, show_metadata):
        root, reports = task_paths(args.task)
        args.source = args.source or root / "source/demo_v15.hdf5"
        if args.handler in (run, convert):
            args.source_sha256 = args.source_sha256 or TASKS[args.task].source_sha256
            args.reports = args.reports or reports
            args.mini = args.mini or root / "mini_image.hdf5"
        if args.handler is convert:
            args.replay_report = args.replay_report or reports / "replay.json"
            args.out = args.out or root / "full_image.hdf5"
    if args.handler is run and (args.replay_count < args.mini_count or args.image_size <= 0 or args.state_atol < 0):
        parser.error("Expected replay-count >= mini-count, positive image size and nonnegative state tolerance")
    if args.handler is convert and args.image_size <= 0:
        parser.error("Image size must be positive")
    args.handler(args)


if __name__ == "__main__":
    main()
