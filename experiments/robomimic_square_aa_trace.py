"""Locate the first divergence on the 16 frozen Square A/A starts."""
import argparse
from pathlib import Path
import subprocess
import sys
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

    successes, done = [], False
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
        successes.append(bool(env.is_success()["task"]))
        if done or (successes[-1] and policy is not None):
            break
    first_success = next((step for step, success in enumerate(successes, 1) if success), None)
    data = dict(states=np.stack(states), commands=np.stack(commands), plans=np.asarray(plans),
                success_by_step=np.asarray(successes, dtype=bool), plan_steps=np.asarray(clock, dtype=np.int64),
                **{key: np.asarray(frames[key]) for key in frames})
    return data, dict(steps=len(commands), first_success_step=first_success, ever_success=first_success is not None,
                      final_success=bool(successes and successes[-1]), done=bool(done))


def first_difference(left, right, cameras, proprio):
    left_steps = {int(step): i for i, step in enumerate(left["plan_steps"])}
    right_steps = {int(step): i for i, step in enumerate(right["plan_steps"])}
    n = min(len(left["commands"]), len(right["commands"]))
    for step in range(n + 1):
        state_a, state_b = left["states"][step], right["states"][step]
        if not np.array_equal(state_a, state_b):
            return dict(event="physics", commands_applied=step, max_abs=float(np.abs(state_a - state_b).max()))
        if step and left["success_by_step"][step - 1] != right["success_by_step"][step - 1]:
            return dict(event="success_signal", commands_applied=step,
                        left=bool(left["success_by_step"][step - 1]), right=bool(right["success_by_step"][step - 1]))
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


def save_trace(path, payload):
    temp = path.with_suffix(".tmp")
    with temp.open("wb") as stream:
        np.savez_compressed(stream, **payload)
    temp.replace(path)


def independent_replay(args, dest, expected):
    records = []
    for repeat in (1, 2):
        out = args.out / f"independent_{repeat}"
        source = out / "summary.json"
        subprocess.run([sys.executable, str(Path(__file__).resolve()), "--single-process-trace", "--bank", str(args.bank),
                        "--run", str(args.run), "--out", str(out), "--device", args.device], check=True)
        report = read(source)
        for key in ("bank_sha256", "policy", "simulator_versions", "device", "observations"):
            if report[key] != expected[key]:
                raise ValueError(f"Independent Square trace has a different {key}")
        if report["status"] != "completed" or [row["seed"] for row in report["rows"]] != [row["seed"] for row in expected["rows"]]:
            raise ValueError("Independent Square trace did not finish every frozen start")
        records.append((source, report))
    cameras = expected["observations"]["rgb"]
    proprio = expected["observations"]["proprio"]
    results = []
    for left, right in zip(records[0][1]["rows"], records[1][1]["rows"], strict=True):
        files = [source.parent / row["archive"] for (source, _), row in zip(records, (left, right), strict=True)]
        if any(sha256(path) != row["archive_sha256"] for path, row in zip(files, (left, right), strict=True)):
            raise ValueError("Independent Square trace archive changed")
        with np.load(files[0], allow_pickle=False) as a, np.load(files[1], allow_pickle=False) as b:
            difference = first_difference(a, b, cameras, proprio)
        results.append(dict(seed=left["seed"], closed_loop=difference, terminal=[left["terminal"], right["terminal"]]))
    write_json(dest, dict(status="completed", sources=[dict(path=str(path), sha256=sha256(path)) for path, _ in records],
                          rows=results))


def needs_independent_repeat(rows):
    return all(row["closed_loop"] is None and row["terminal"][0] == row["terminal"][1] for row in rows)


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
            output = args.out / f"seed_{row['seed']}.npz"
            if args.single_process_trace:
                save_trace(output, a)
                report["rows"].append(dict(seed=row["seed"], archive=output.name, archive_sha256=sha256(output), terminal=a_end))
                write_json(dest, report)
                continue
            b, b_end = trial(row, policy=policy)
            raw, raw_end = trial(row, fixed=a["commands"], plan_steps=a["plan_steps"])
            repeat, repeat_end = trial(row, fixed=a["commands"], plan_steps=a["plan_steps"])
            payload = {f"{label}_{key}": array for label, data in (("closed_a", a), ("closed_b", b),
                       ("fixed_a", raw), ("fixed_b", repeat)) for key, array in data.items()}
            save_trace(output, payload)
            line = dict(seed=row["seed"], archive=output.name, archive_sha256=sha256(output),
                        terminal=[a_end, b_end, raw_end, repeat_end],
                        closed_loop=first_difference(a, b, cameras, proprio),
                        closed_a_vs_fixed_a=first_difference(a, raw, cameras, proprio),
                        fixed_replay=first_difference(raw, repeat, cameras, proprio))
            report["rows"].append(line)
            write_json(dest, report)
            print(line, flush=True)
        if not args.single_process_trace and needs_independent_repeat(report["rows"]):
            del policy
            import torch
            torch.cuda.empty_cache()
            independent = args.out / "independent_comparison.json"
            independent_replay(args, independent, report)
            report["independent_comparison"] = dict(path=independent.name, sha256=sha256(independent))
        report["status"] = "completed"
        write_json(dest, report)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("bank", "run", "out"):
        parser.add_argument(f"--{key}", type=Path, required=True)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--single-process-trace", action="store_true", help=argparse.SUPPRESS)
    run(parser.parse_args())


if __name__ == "__main__":
    main()
