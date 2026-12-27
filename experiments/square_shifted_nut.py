"""Paired Square simulator stress test with a shifted nut at reset."""
import argparse
from contextlib import contextmanager
import hashlib
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np

import robomimic_can_bar_eval as rollout
from robomimic_can_bc_eval import seeded_scene
from robomimic_square_routing_phases import square_entities
from robomimic_tasks import camera_keys, proprio_keys
from smolvla_prepare import read
from square_progressive_flat_eval import ARMS, evaluate
from tree_ablation_manifest import freeze_json


def shifted_scene(offset):
    @contextmanager
    def scene(create_env, seed):
        with seeded_scene(create_env, seed) as (env, _, signature):
            task, nut, _ = square_entities(env)
            joint, = nut.joints
            sim = task.sim
            pose = np.array(sim.data.get_joint_qpos(joint), copy=True)
            if pose.shape != (7,):
                raise ValueError("Square nut must have a free joint")
            pose[0] += offset
            sim.data.set_joint_qpos(joint, pose)
            sim.forward()
            state = np.ascontiguousarray(env.get_state()["states"], dtype="<f8")
            shifted = hashlib.sha256(state.tobytes()).hexdigest()
            if shifted == signature:
                raise ValueError("Object shift did not change the physical state")
            yield env, env.get_observation(), shifted
    return scene


def freeze_shifted(args, scene):
    from robomimic.utils import env_utils, obs_utils

    env_meta = read(args.base / "train.json")["env_metadata"]
    bank = read(args.clean_bank)
    cameras, proprio = camera_keys("square"), proprio_keys("square")
    obs_utils.initialize_obs_modality_mapping_from_dict({"low_dim": list(proprio), "rgb": list(cameras)})

    def create():
        env = env_utils.create_env_from_metadata(env_meta=env_meta, render=False,
                                                render_offscreen=False, use_image_obs=True)
        env.postprocess_visual_obs = False
        return env

    rows = []
    for original in bank["rows"][:args.count]:
        with scene(create, original["seed"]) as (_, obs, signature):
            rows.append(dict(seed=original["seed"], state_sha256=signature,
                             **rollout.observation_fingerprint(obs, cameras, proprio)))
    freeze_json(args.out / "bank.json", dict(bank, rows=rows, nut_shift_x_m=args.offset))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("base", "pilot", "clean-bank", "out"):
        parser.add_argument(f"--{name}", type=Path, required=True)
    parser.add_argument("--offset", type=float, default=.01)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--count", type=int, default=16)
    args = parser.parse_args()
    if not 0 < abs(args.offset) <= .03 or not 16 <= args.count <= len(read(args.clean_bank)["rows"]):
        parser.error("Use an audited bank and a nonzero horizontal displacement of up to 3 cm")
    args.out.mkdir(parents=True, exist_ok=True)
    scene = shifted_scene(args.offset)
    bank = args.out / "bank.json"
    if not bank.is_file():
        freeze_shifted(args, scene)
    audit_dir, result_dir = (args.out / name for name in ("aa", "rollouts"))
    common = dict(pilot=args.pilot, base=args.base, bank=bank, profile="v100", device=args.device,
                  arms=ARMS, depths=(24,))
    with patch.object(rollout, "seeded_scene", scene):
        checked = audit_dir / "aa.json"
        if not checked.is_file():
            evaluate(SimpleNamespace(**common, out=audit_dir, count=16, audit=True, aa=None))
        if not (result_dir / "summary.json").is_file():
            evaluate(SimpleNamespace(**common, out=result_dir, count=args.count, audit=False, aa=checked))


if __name__ == "__main__":
    main()
