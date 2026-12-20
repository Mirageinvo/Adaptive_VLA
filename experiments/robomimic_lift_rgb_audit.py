"""Audit raw Lift observations before taking any action."""
import argparse
import json
import os
from pathlib import Path
import subprocess

import numpy as np

from robomimic_can_bar_eval import observation_fingerprint
from robomimic_can_bc_eval import seeded_scene
from robomimic_can_replay import sha256, write_json
from robomimic_start_frames import camera_drift, check_camera_drift
from robomimic_tasks import camera_keys, proprio_keys


def verify_audit_pair(first, second):
    keys = ("seed", "state_sha256", "proprio_sha256")
    seeds = list(range(64000, 64256))
    for audit in (first, second):
        if [row["seed"] for row in audit["episodes"]] != seeds:
            raise ValueError("The A/A check requires all 256 Lift starts in order")
    for x, y in zip(first["episodes"], second["episodes"], strict=True):
        for key in keys:
            if x[key] != y[key]:
                raise ValueError(f"Seed {x['seed']}: A/A differs in {key}")
        for run, row in enumerate((x, y)):
            if row["repeat_state_sha256"] != row["state_sha256"]:
                raise ValueError(f"Seed {row['seed']}: physical A/A mismatch")
            for name in camera_keys("lift"):
                camera = row["cameras"][name]
                modes = ("reset", "rerender", "forward", "other_process") if run else ("reset", "rerender", "forward")
                for mode in modes:
                    check_camera_drift(camera[mode], f"Seed {row['seed']}, camera {name}, {mode}")


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--parent", type=Path, required=True)
    p.add_argument("--archive", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--all", action="store_true")
    p.add_argument("--reuse-process-bank", type=Path)
    a = p.parse_args()
    from robomimic.utils import env_utils, obs_utils

    parent = json.loads(a.parent.read_text())
    tree = a.archive / "confirm_tree_256"
    flat = a.archive / "confirm_flat_256"
    paths = [tree / f"{name}.json" for name in ("bar", "bar_budget", "k26")]
    paths += [flat / "k26.json", *sorted((flat / "flat").glob("depth_*.json"))]
    archive = {str(path.relative_to(a.archive)): json.loads(path.read_text()) for path in paths}
    rows = [d["episodes"] for d in archive.values()]
    if any([r["seed"] for r in bank] != list(range(64000, 64256)) for bank in rows):
        raise ValueError("Not the frozen Lift bank")
    camera, proprio = camera_keys("lift"), proprio_keys("lift")
    differences = {name: {key: [x["seed"] for x, y in zip(rows[0], d["episodes"]) if x[key] != y[key]]
                          for key in ("rgb_sha256", "proprio_sha256", "state_sha256")}
                   for name, d in archive.items()}
    differing = differences[str(paths[2].relative_to(a.archive))]["rgb_sha256"]
    seeds = (list(range(64000, 64256)) if a.all else
             differing[:8] + [r["seed"] for r in rows[0] if r["seed"] not in differing][:8])
    obs_utils.initialize_obs_modality_mapping_from_dict({"low_dim": list(proprio), "rgb": list(camera)})

    def make_env():
        env = env_utils.create_env_from_metadata(env_meta=parent["env_metadata"], render=False,
                                                 render_offscreen=False, use_image_obs=True)
        env.postprocess_visual_obs = False
        return env

    old = np.load(a.reuse_process_bank) if a.reuse_process_bank else None
    records, frames = [], {}
    for seed in seeds:
        with seeded_scene(make_env, seed) as (env, obs, state):
            initial = {key: np.array(obs[key], copy=True) for key in (*camera, *proprio)}
            rerender = env.get_observation()
            env.base_env.sim.forward()
            forward = env.get_observation()
        with seeded_scene(make_env, seed) as (_, repeat, state_repeat):
            again = {key: np.array(repeat[key], copy=True) for key in (*camera, *proprio)}
        first = observation_fingerprint(initial, camera, proprio)
        row = dict(seed=seed, state_sha256=state, repeat_state_sha256=state_repeat, **first,
                   archive={name: next(r for r in d["episodes"] if r["seed"] == seed)["rgb_sha256"] == first["rgb_sha256"]
                            for name, d in archive.items()}, cameras={})
        for key in camera:
            label = f"{seed}_{key}"
            row["cameras"][key] = dict(shape=list(initial[key].shape), dtype=initial[key].dtype.str,
                                       reset=camera_drift(initial[key], again[key]),
                                       rerender=camera_drift(initial[key], rerender[key]),
                                       forward=camera_drift(initial[key], forward[key]))
            if old is not None:
                row["cameras"][key]["other_process"] = camera_drift(initial[key], old[label])
            frames[label] = initial[key]
        records.append(row)
    a.out.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(a.out / "frames.npz", **frames)
    gpu = subprocess.check_output(["nvidia-smi", "--query-gpu=index,uuid,driver_version",
                                   "--format=csv,noheader"], text=True).splitlines()
    write_json(a.out / "audit.json", dict(parent=sha256(a.parent), episodes=records, differences=differences,
                                         protocol=parent["env_metadata"], cameras=camera, gpu=gpu,
                                         egl=os.environ.get("MUJOCO_EGL_DEVICE_ID"),
                                         archives={name: d["plan"] for name, d in archive.items()}))


if __name__ == "__main__":
    main()
