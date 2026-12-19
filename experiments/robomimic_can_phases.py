"""Re-run matched Can discordances and record grasp, lift, transport and release."""
import argparse
import hashlib
from pathlib import Path

import numpy as np

from robomimic_can_bc_eval import seeded_scene
from robomimic_can_replay import PROPRIO, sha256, write_json
from robomimic_measurements import episodes, signature
from robomimic_square_tree import checked_tree_run, load_tree_policy
from robomimic_square_tree_exits import load_trained
from robomimic_tasks import camera_keys

PHASES = ("grasp", "lift", "transport", "release")


def trace(policy, env, observation, horizon, *, coverage=False):
    sim = env.base_env
    obj = sim.objects[sim.object_id]
    body_id = sim.obj_body_id[obj.name]
    target = sim.target_bin_placements[sim.object_id, :2].copy()
    baseline_z = float(sim.sim.data.body_xpos[body_id, 2])
    threshold = np.asarray(sim.bin_size[:2]) / 4
    reached = dict.fromkeys(PHASES)
    if coverage:
        reached.update(place=None, release_command=None)
    was_held = False
    previous_grip = None
    policy.start_episode()
    for step in range(1, horizon + 1):
        action = policy(ob=observation)
        observation, _, done, _ = env.step(action)
        pos = sim.sim.data.body_xpos[body_id]
        held = bool(sim._check_grasp(gripper=sim.robots[0].gripper, object_geoms=obj.contact_geoms))
        if held and reached["grasp"] is None:
            reached["grasp"] = step
        if held and reached["lift"] is None and pos[2] - baseline_z >= .04:
            reached["lift"] = step
        if held and reached["lift"] and reached["transport"] is None and np.all(np.abs(pos[:2] - target) < threshold):
            reached["transport"] = step
        if coverage and reached["transport"]:
            if reached["place"] is None and pos[2] - baseline_z <= .04 and np.all(np.abs(pos[:2] - target) < threshold):
                reached["place"] = step
            if reached["release_command"] is None and previous_grip is not None and previous_grip > 0 > action[-1]:
                reached["release_command"] = step
        if reached["transport"] and was_held and not held and action[-1] < 0 and reached["release"] is None:
            reached["release"] = step
        was_held = held
        previous_grip = action[-1]
        success = bool(env.is_success()["task"])
        if success or done:
            break
    return dict(success=success, steps=step, phases=reached)


def select(left, right, maximum):
    sides = {1: [], -1: []}
    for i, (a, b) in enumerate(zip(left, right)):
        diff = int(a["success"]) - int(b["success"])
        if diff:
            sides[diff].append(i)
    if maximum is None:
        return sorted(sides[1] + sides[-1])
    n = min(len(sides[1]), len(sides[-1]), maximum)
    return sorted(i for ids in sides.values() for i in sorted(ids, key=lambda j: hashlib.sha256(
        left[j]["state_sha256"].encode()).hexdigest())[:n])


def summarize(records):
    counts = {phase: sum(row["phases"][phase] is not None for row in records) for phase in PHASES}
    prev = len(records)
    result = {}
    for phase, count in counts.items():
        result[phase] = dict(reached=count, selected=len(records), previous_phase=prev)
        prev = count
    return result


def main(args):
    from robomimic.utils import env_utils, obs_utils

    args.profile = "v100"
    inputs = (args.k26_report, args.k34_report)
    (pa, left), (pb, right) = map(episodes, inputs)
    if (signature(pa) != signature(pb) or pb["exit_depth"] != 24
            or [(r["seed"], r["state_sha256"]) for r in left] != [(r["seed"], r["state_sha256"]) for r in right]):
        raise ValueError("Expected a paired K-26 and K-34 L24 evaluation")
    ids = select(left, right, args.max_per_outcome)
    if not ids:
        raise ValueError("No matched discordances selected")
    plan = dict(reports=[sha256(p) for p in inputs], selected=[left[i]["seed"] for i in ids],
                lift_m=.04, release_signal="negative grip command and first contact loss after transport",
                transport="robosuite hover-reward XY bounds", device=args.device)
    if args.out.exists():
        raise ValueError("Use a new phase report")
    result = dict(status="incomplete", plan=plan, policies={})
    obs_utils.initialize_obs_modality_mapping_from_dict({"low_dim": list(PROPRIO), "rgb": list(camera_keys("can"))})
    snap, base, weights = checked_tree_run(args.k26)
    for label, path, r, p in (("k26", args.k26, left, pa), ("k34", args.k34, right, pb)):
        args.run = path
        if label == "k26":
            policy, parent = load_tree_policy(args, snap, base, weights)
            report = snap
        else:
            policy, parent, report = load_trained(args)
            policy.model.exit_depth = 24
            if report["source_weights_sha256"] != pa["checkpoint_sha256"]:
                raise ValueError("K-34 was trained from a different K-26 parent")
        if (parent["task"] != "can" or report["weights_sha256"] != p["checkpoint_sha256"]
                or sha256(path / "train.json") != p["train_sha256"]):
            raise ValueError("Weights, manifest or task differ")

        def make_env():
            env = env_utils.create_env_from_metadata(env_meta=parent["env_metadata"], render=False,
                                                    render_offscreen=False, use_image_obs=True)
            env.postprocess_visual_obs = False
            return env

        results = result["policies"][label] = dict(rows=[])
        for i in ids:
            seed = r[i]["seed"]
            with seeded_scene(make_env, seed) as (env, observation, start):
                if start != r[i]["state_sha256"]:
                    raise ValueError(f"Different physical state at seed {seed}")
                row = trace(policy, env, observation, p["horizon"])
            results["rows"].append(dict(seed=seed, state_sha256=start, original_success=r[i]["success"], **row))
            write_json(args.out, result)
        results["outcome_agreement"] = sum(row["success"] == row["original_success"] for row in results["rows"])
        results["phase_counts"] = summarize(results["rows"])
        del policy
    result["status"] = "completed"
    write_json(args.out, result)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for name in ("k26", "k34", "k26-report", "k34-report", "out"):
        p.add_argument("--" + name, required=True, type=Path)
    p.add_argument("--device", default="cuda:0")
    p.add_argument("--dataset", type=Path)
    p.add_argument("--max-per-outcome", type=int)
    a = p.parse_args()
    if a.max_per_outcome is not None and a.max_per_outcome <= 0:
        p.error("Expected a positive matched sample size")
    main(a)
