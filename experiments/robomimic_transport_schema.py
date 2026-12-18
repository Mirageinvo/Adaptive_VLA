"""Audit the pinned PH Transport source before choosing a two-arm policy contract."""
import argparse
from importlib import metadata
import json
from pathlib import Path
import subprocess

import h5py
import numpy as np

from robomimic_can_replay import (
    as_text, environment, export_images, lock_output, raw_replay, raw_success, robosuite_version, sha256, write_json,
)


REVISION = "2792056779685d084cac4615f3e2da0f0a337f7a"
SOURCE_SHA256 = "7ab144d2d6d752f3e48f3b030e34ce1567d168955d1c83f88a788364ba811eb4"
SOURCE = Path("data/robomimic/transport_ph_v15/source/demo_v15.hdf5")
PROPRIO = tuple(f"robot{arm}_{key}" for arm in range(2) for key in ("eef_pos", "eef_quat", "gripper_qpos"))


def fetch(path):
    partial = path.with_suffix(".hdf5.part")
    url = f"https://huggingface.co/datasets/robomimic/robomimic_datasets/resolve/{REVISION}/v1.5/transport/ph/demo_v15.hdf5"
    subprocess.run(("curl", "--fail", "--location", "--retry", "3", "--continue-at", "-", "--output",
                    str(partial), url), check=True)
    if sha256(partial) != SOURCE_SHA256:
        raise ValueError(f"Unexpected pinned Transport SHA-256 at {partial}")
    partial.replace(path)


def inventory(path):
    if sha256(path) != SOURCE_SHA256:
        raise ValueError(f"{path}: unexpected pinned Transport SHA-256")
    with h5py.File(path, "r") as file:
        data = file["data"]
        env_meta = json.loads(as_text(data.attrs["env_args"]))
        if env_meta["env_name"] != "TwoArmTransport":
            raise ValueError(f"Unexpected environment {env_meta['env_name']}")
        lengths, dimensions, state_shapes, minima, maxima = [], set(), set(), [], []
        stored_fields = set.intersection(*(set(demo) for demo in data.values()))
        for name, demo in data.items():
            actions, states = demo["actions"][:], demo["states"]
            if (actions.ndim != 2 or states.ndim != 2 or not len(actions)
                    or len(actions) != len(states) or not np.isfinite(actions).all()
                    or not np.isfinite(states[:]).all()):
                raise ValueError(f"{name}: invalid actions or simulator states")
            lengths.append(len(actions))
            dimensions.add(actions.shape[1])
            state_shapes.add(states.shape[1])
            minima.append(actions.min(axis=0))
            maxima.append(actions.max(axis=0))
        if len(dimensions) != 1:
            raise ValueError("Different action dimensions in Transport demonstrations")
        masks = {key: list(map(as_text, value[:])) for key, value in file.get("mask", {}).items()}
        return dict(status="completed", task="transport", env_metadata=env_meta, source_sha256=SOURCE_SHA256,
                    source_revision=REVISION, demonstrations=len(lengths), steps=int(sum(lengths)),
                    length_p50_p95_max=np.percentile(lengths, (50, 95, 100)).tolist(),
                    source_fields=sorted(stored_fields), recorded_action_dim=dimensions.pop(),
                    state_dimensions=sorted(state_shapes), recorded_action_min=np.min(minima, axis=0).tolist(),
                    recorded_action_max=np.max(maxima, axis=0).tolist(), masks=masks)


def initial_state(demo):
    initial = dict(model=as_text(demo.attrs["model_file"]), states=demo["states"][0])
    if "ep_meta" in demo.attrs:
        initial["ep_meta"] = as_text(demo.attrs["ep_meta"])
    return initial


def probe(path, report):
    from robomimic.utils import env_utils, obs_utils

    if metadata.version("robosuite") != robosuite_version(report["env_metadata"]):
        raise ValueError("The installed robosuite must match the Transport source")
    obs_utils.initialize_obs_modality_mapping_from_dict({"low_dim": [], "rgb": []})
    env = env_utils.create_env_from_metadata(env_meta=report["env_metadata"], render=False,
                                             render_offscreen=False, use_image_obs=False)
    try:
        with h5py.File(path, "r") as file:
            demo = file["data"][next(iter(file["data"]))]
            def restore():
                env.reset()
                return env.reset_to(initial_state(demo))

            obs = restore()
            low, high = env.env.action_spec
            dimensions = [robot.action_dim for robot in env.env.robots]
            if dimensions != [7, 7] or sum(dimensions) != report["recorded_action_dim"] or len(low) != sum(dimensions):
                raise ValueError("The simulator does not match the recorded two-arm command profile")
            env.step(demo["actions"][0])
            eef = ["robot0_eef_pos", "robot1_eef_pos"]
            observed = []
            for channel in (0, dimensions[0]):
                endpoints = []
                for command in (low[channel], high[channel]):
                    restore()
                    action = np.zeros_like(low)
                    action[channel] = command
                    next_obs, *_ = env.step(action)
                    endpoints.append(np.stack([next_obs[key] for key in eef]))
                observed.append(np.linalg.norm(endpoints[1] - endpoints[0], axis=1).tolist())
            report["simulator_probe"] = dict(robot_count=len(env.env.robots), action_low=low.tolist(),
                                             command_channels_per_robot=dimensions, action_high=high.tolist(),
                                             eef_response_to_first_channel_m=observed,
                                             cameras=list(env.env.sim.model.camera_names),
                                             observation_shapes={k: np.shape(v) for k, v in obs.items()})
    finally:
        env.env.close()


def replay_validation(path, report):
    if len(report["masks"]["valid"]) != 20:
        raise ValueError("Expected the 20 official validation demonstrations")
    with h5py.File(path, "r") as file:
        rows = {}
        for name in report["masks"]["valid"]:
            demo = file["data"][name]
            rows[name] = raw_replay(report["env_metadata"], demo["actions"][:], demo["states"][:],
                                    initial_state(demo), seed=101, state_atol=1e-6)
            print(name, rows[name]["first_success_step"], rows[name]["executed_steps"], flush=True)
    report.update(validation_raw=rows, validation_raw_successes=sum(map(raw_success, rows.values())))


def export_mini(source, out, report, cameras, size):
    available = report["simulator_probe"]["cameras"]
    if len(set(cameras)) != len(cameras) or not set(cameras) <= set(available):
        raise ValueError("Choose unique camera names present in the simulator")
    chosen = {name: report["masks"][name][:count] for name, count in (("train", 2), ("valid", 1))}
    env_meta = report["env_metadata"]
    with lock_output(out):
        if out.exists():
            raise ValueError("Use a fresh Transport mini dataset path")
        with h5py.File(source, "r") as data:
            steps = export_images(out, data, env_meta, chosen, 101, size, SOURCE_SHA256,
                                  cameras=cameras, proprio=PROPRIO, action_dim=report["recorded_action_dim"])
        with h5py.File(source, "r") as data, h5py.File(out, "r") as mini:
            with environment(env_meta, 101, size, cameras=cameras, proprio=PROPRIO) as env:
                keys = (*PROPRIO, *(f"{camera}_image" for camera in cameras))
                for names in chosen.values():
                    for name in names:
                        raw, converted = data["data"][name], mini["data"][name]
                        np.testing.assert_array_equal(raw["actions"][:], converted["actions"][:])
                        env.reset()
                        obs = env.reset_to(initial_state(raw))
                        n = len(raw["states"])
                        for frame in sorted({0, 1, n // 2, n - 1}):
                            if frame:
                                obs = env.reset_to({"states": raw["states"][frame]})
                            for key in keys:
                                np.testing.assert_array_equal(obs[key], converted["obs"][key][frame],
                                                              err_msg=f"{name}/{frame}/{key}")
    report["mini"] = dict(path=str(out), sha256=sha256(out), steps=steps, demonstrations=chosen,
                          cameras=cameras, proprio=PROPRIO, image_size=size)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, default=SOURCE)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--download", action="store_true", help="Fetch to cluster storage if missing")
    parser.add_argument("--probe", action="store_true", help="Restore a real demonstration and execute its first action")
    parser.add_argument("--raw-replay", action="store_true", help="Replay all 20 official validation demonstrations")
    parser.add_argument("--mini-output", type=Path, help="Export and verify a 2-train/1-validation pilot HDF5")
    parser.add_argument("--cameras", nargs="+", help="Camera order for the mini dataset")
    parser.add_argument("--image-size", type=int, default=224)
    args = parser.parse_args()
    if args.mini_output and (not args.probe or not args.cameras or args.image_size < 1):
        parser.error("--mini-output requires --probe, explicit --cameras and a positive image size")
    with lock_output(args.out):
        if args.out.exists():
            raise ValueError("Use a fresh Transport schema report")
        if args.download:
            with lock_output(args.source):
                if not args.source.is_file():
                    fetch(args.source)
        schema = inventory(args.source)
        if args.probe:
            probe(args.source, schema)
        if args.raw_replay:
            replay_validation(args.source, schema)
        if args.mini_output:
            export_mini(args.source, args.mini_output, schema, args.cameras, args.image_size)
        write_json(args.out, schema)
