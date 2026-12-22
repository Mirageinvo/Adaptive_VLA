"""Locate the first divergence on the 16 frozen Square A/A starts."""
import argparse
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np

from robomimic_can_replay import lock_output, sha256, write_json
from smolvla_prepare import digest, read


def trace(env, obs, horizon, cameras, proprio, *, policy=None, fixed=None, plan_steps=()):
    """Record physics at every step and inputs at every replan."""
    def state():
        return np.asarray(env.get_state()["states"], dtype="<f8").copy()

    frames = {key: [] for key in (*cameras, *proprio)}
    clock, plans, commands, states = [], [], [], [state()]
    if policy is not None:
        policy.start_episode()
    def capture(t):
        clock.append(t)
        for key in frames:
            frames[key].append(np.array(obs[key], copy=True))

    success, done = False, False
    scheduled = set(plan_steps)
    for t in range(horizon):
        if policy is not None:
            original = policy.plan_chunk

            def record(*args, **kwargs):
                capture(t)
                plan = original(*args, **kwargs)
                plans.append(np.array(plan, copy=True))
                return plan

            with patch.object(policy, "plan_chunk", record):
                action = policy(ob=obs)
        else:
            if t >= len(fixed):
                break
            if t in scheduled:
                capture(t)
            action = fixed[t]
        commands.append(np.array(action, copy=True))
        obs, _, done, _ = env.step(action)
        states.append(state())
        success = bool(env.is_success()["task"])
        if done or (success and policy is not None):
            break
    data = dict(states=np.stack(states), commands=np.stack(commands), plans=np.asarray(plans),
                plan_steps=np.asarray(clock, dtype=np.int64), **{key: np.asarray(frames[key]) for key in frames})
    return data, dict(steps=len(commands), success=success, done=bool(done))


def first_difference(left, right, cameras, proprio):
    left_steps = {int(step): i for i, step in enumerate(left["plan_steps"])}
    right_steps = {int(step): i for i, step in enumerate(right["plan_steps"])}
    n = min(len(left["commands"]), len(right["commands"]))
    for step in range(n + 1):
        state_a, state_b = left["states"][step], right["states"][step]
        if not np.array_equal(state_a, state_b):
            return dict(event="physics", commands_applied=step, max_abs=float(np.abs(state_a - state_b).max()))
        if step == n:
            break
        i, j = left_steps.get(step), right_steps.get(step)
        if (i is None) != (j is None):
            return dict(event="replan_schedule", commands_applied=step)
        if i is not None:
            for kind, keys in (("proprioception", proprio), ("rgb", cameras)):
                changed = [key for key in keys if not np.array_equal(left[key][i], right[key][j])]
                if changed:
                    return dict(event=kind, commands_applied=step, keys=changed)
            if len(left["plans"]) and len(right["plans"]) and not np.array_equal(left["plans"][i], right["plans"][j]):
                delta = left["plans"][i] - right["plans"][j]
                return dict(event="model_plan", commands_applied=step, max_abs=float(np.abs(delta).max()))
        if not np.array_equal(left["commands"][step], right["commands"][step]):
            return dict(event="executed_command", commands_applied=step)
    return (dict(event="termination", commands_applied=n)
            if len(left["commands"]) != len(right["commands"]) else None)


def run(args):
    from robomimic.utils import env_utils, obs_utils
    from robomimic_can_bar_eval import observation_fingerprint, seeded_bank
    from robomimic_can_bc_eval import seeded_scene
    from robomimic_measurements import freeze_arm, linked_parent
    from robomimic_square_tree_exits import load_trained
    from robomimic_tasks import camera_keys, proprio_keys
    from tree_ablation_square import require_tree

    bank = read(args.bank)
    path = args.run / "train.json"
    _, source = linked_parent(path, read(path), "source", "source")
    entry = freeze_arm(path, 24)
    require_tree(entry["policy"], source["mode"])
    if (entry["policy"].get("parent_feature", "own"), entry["policy"].get("temporal_geometry", "learned")) != ("own", "learned"):
        raise ValueError("Expected the learned Square control")
    policy, parent, _ = load_trained(SimpleNamespace(run=args.run, device=args.device, profile="v100"))
    policy.model.exit_depth = 24
    rows = bank["rows"][:16]
    _, horizon, versions = seeded_bank(rows[0]["seed"], 1, parent["env_metadata"])
    if (len(rows) != 16 or horizon != bank["horizon"] or versions != bank["simulator_versions"]
            or digest(parent["env_metadata"]) != bank["environment_sha256"]):
        raise ValueError("Square diagnostic does not match the frozen simulator or bank")
    cameras, proprio = camera_keys("square"), proprio_keys("square")
    obs_utils.initialize_obs_modality_mapping_from_dict({"low_dim": list(proprio), "rgb": list(cameras)})

    def environment():
        env = env_utils.create_env_from_metadata(env_meta=parent["env_metadata"], render=False,
                                                render_offscreen=False, use_image_obs=True)
        env.postprocess_visual_obs = False
        return env

    def trial(row, **kwargs):
        with seeded_scene(environment, row["seed"]) as (env, obs, state):
            ids = dict(state_sha256=state, **observation_fingerprint(obs, cameras, proprio))
            if any(value != row[key] for key, value in ids.items()):
                raise ValueError(f"Different frozen initial observation for seed {row['seed']}")
            return trace(env, obs, horizon, cameras, proprio, **kwargs)

    args.out.mkdir(parents=True, exist_ok=True)
    dest = args.out / "summary.json"
    with lock_output(dest):
        if dest.exists():
            raise FileExistsError(dest)
        report = dict(bank_sha256=sha256(args.bank), policy=entry, observations=dict(rgb=list(cameras), proprio=list(proprio)),
                      simulator_versions=versions, device=args.device, status="incomplete", rows=[])
        for row in rows:
            a, a_end = trial(row, policy=policy)
            b, b_end = trial(row, policy=policy)
            raw, raw_end = trial(row, fixed=a["commands"], plan_steps=a["plan_steps"])
            repeat, repeat_end = trial(row, fixed=a["commands"], plan_steps=a["plan_steps"])
            payload = {f"{label}_{key}": array for label, data in (("closed_a", a), ("closed_b", b),
                       ("fixed_a", raw), ("fixed_b", repeat)) for key, array in data.items()}
            output = args.out / f"seed_{row['seed']}.npz"
            with output.with_suffix(".tmp").open("wb") as stream:
                np.savez_compressed(stream, **payload)
            output.with_suffix(".tmp").replace(output)
            line = dict(seed=row["seed"], archive=output.name, archive_sha256=sha256(output),
                        terminal=[a_end, b_end, raw_end, repeat_end],
                        closed_loop=first_difference(a, b, cameras, proprio),
                        closed_a_vs_fixed_a=first_difference(a, raw, cameras, proprio),
                        fixed_replay=first_difference(raw, repeat, cameras, proprio))
            report["rows"].append(line)
            write_json(dest, report)
            print(line, flush=True)
        report["status"] = "completed"
        write_json(dest, report)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("bank", "run", "out"):
        parser.add_argument(f"--{key}", type=Path, required=True)
    parser.add_argument("--device", default="cuda:0")
    run(parser.parse_args())


if __name__ == "__main__":
    main()
