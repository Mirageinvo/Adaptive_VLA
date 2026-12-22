"""Locate the first divergence on the 16 frozen Square A/A starts."""
import argparse
import json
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


def rgb_drift(left, right, shared, indices):
    first = None
    changed = max_pixels = max_channel = squared = channels = 0
    zero, solid = [0, 0], [0, 0]
    for step in shared:
        a, b = left[indices[0][step]], right[indices[1][step]]
        if a.shape != b.shape or a.ndim != 3 or a.shape[-1] != 3 or a.dtype != np.uint8 or b.dtype != np.uint8:
            raise ValueError("Expected matching uint8 RGB camera frames")
        for side, frame in enumerate((a, b)):
            zero[side] += int(not frame.any())
            solid[side] += int(np.all(frame == frame[0, 0]))
        delta = np.subtract(a, b, dtype=np.int16)
        pixels = int(np.count_nonzero(np.any(delta, axis=-1)))
        max_abs = int(np.abs(delta).max())
        sum_squares = int(np.square(delta, dtype=np.int64).sum())
        squared += sum_squares
        channels += delta.size
        max_pixels = max(max_pixels, pixels)
        max_channel = max(max_channel, max_abs)
        if pixels:
            changed += 1
            if first is None:
                first = dict(commands_applied=step, changed_pixels=pixels, max_abs=max_abs,
                             rmse=float(np.sqrt(sum_squares / delta.size)))
    return dict(frames=len(shared), changed_frames=changed, max_changed_pixels=max_pixels,
                zero_frames_by_side=zero, solid_color_frames_by_side=solid,
                max_abs=max_channel, rmse=float(np.sqrt(squared / channels)) if channels else None, first=first)


def compare_archived_pair(archive, labels, cameras):
    left, right = labels
    indices = [{int(step): i for i, step in enumerate(archive[f"{label}_plan_steps"])} for label in labels]
    shared = sorted(indices[0].keys() & indices[1].keys())
    rgb = {camera: rgb_drift(archive[f"{left}_{camera}"], archive[f"{right}_{camera}"], shared, indices)
           for camera in cameras}
    a, b = archive[f"{left}_states"], archive[f"{right}_states"]
    physics = next((i for i, (x, y) in enumerate(zip(a, b)) if not np.array_equal(x, y)), None)
    a, b = archive[f"{left}_plans"], archive[f"{right}_plans"]
    plan = None
    if len(a) and len(b):
        plan = next((step for step in shared if not np.array_equal(a[indices[0][step]], b[indices[1][step]])), None)
    return dict(rgb=rgb, first_plan_step=plan, first_physics_step=physics)


def diagnose_pair(archive, labels, cameras, proprio):
    """Separate the recorded command timeline from full plans and post-divergence renders."""
    keys = ("states", "commands", "success_by_step", "plan_steps", "plans", *cameras, *proprio)
    data = {f"{side}_{k}": archive[f"{side}_{k}"] for side in labels for k in keys}
    left, right = ({k: data[f"{side}_{k}"] for k in keys} for side in labels)
    lengths, indices = [], []
    for side, row in zip(labels, (left, right), strict=True):
        n, steps = len(row["commands"]), row["plan_steps"]
        if len(row["states"]) != n + 1 or len(row["success_by_step"]) != n:
            raise ValueError(f"{side} has incomplete per-command history")
        if (steps.ndim != 1 or steps.dtype.kind not in "iu" or (np.diff(steps.astype(np.int64)) <= 0).any()
                or (steps < 0).any() or (steps >= n).any()
                or any(len(row[k]) != len(steps) for k in (*cameras, *proprio))):
            raise ValueError(f"{side} has invalid replan history")
        plans = row["plans"]
        if len(plans) and (len(plans) != len(steps) or plans.ndim != 3 or plans.shape[1] < 8):
            raise ValueError(f"{side} has invalid saved plans")
        for k in ("states", "commands", "plans", *proprio):
            if not np.isfinite(row[k]).all():
                raise ValueError(f"{side} has nonfinite {k}")
        lengths.append(n)
        indices.append({int(t): i for i, t in enumerate(steps)})
    if bool(len(left["plans"])) != bool(len(right["plans"])):
        raise ValueError("Compared live plans against fixed commands")
    result = compare_archived_pair(data, labels, cameras)
    common = sorted(indices[0].keys() & indices[1].keys())
    schedule = min(indices[0].keys() ^ indices[1].keys(), default=None)
    cmd = next((t for t in range(min(lengths))
                if not np.array_equal(left["commands"][t], right["commands"][t])), None)
    signal = next((t + 1 for t in range(min(lengths))
                   if left["success_by_step"][t] != right["success_by_step"][t]), None)
    prop = next((t for t in common if any(not np.array_equal(left[k][indices[0][t]],
                                                            right[k][indices[1][t]]) for k in proprio)), None)
    prefix_plan = None
    if len(left["plans"]):
        prefix_plan = next((t for t in common if not np.array_equal(
            left["plans"][indices[0][t], :8], right["plans"][indices[1][t], :8])), None)
    # Input t precedes command t. Include the input that led to a different command,
    # but stop before the first divergent state, proprioception or replan schedule.
    stop = min(t for t in (min(lengths), result["first_physics_step"], prop, schedule,
                           cmd + 1 if cmd is not None else None) if t is not None)
    matched = [t for t in common if t < stop]
    result.update(command_counts=lengths, first_termination_step=min(lengths) if lengths[0] != lengths[1] else None,
                  first_schedule_step=schedule, first_proprio_step=prop, first_success_signal_step=signal,
                  first_plan_prefix8_step=prefix_plan, first_executed_command_step=cmd,
                  rgb_same_prefix={k: rgb_drift(left[k], right[k], matched, indices) for k in cameras})
    return result


def analyze_traces(directory):
    source = directory / "summary.json"
    summary = read(source)
    if summary["status"] != "completed" or len(summary["rows"]) != 16:
        raise ValueError("Expected the completed 16-start Square A/A diagnostic")
    if len({row["seed"] for row in summary["rows"]}) != 16:
        raise ValueError("Expected 16 distinct A/A seeds")
    cameras = summary["observations"]["rgb"]
    proprio = summary["observations"]["proprio"]
    rows = []
    for row in summary["rows"]:
        path = directory / row["archive"]
        if sha256(path) != row["archive_sha256"]:
            raise ValueError(f"Square trace archive changed: {path}")
        with np.load(path, allow_pickle=False) as archive:
            closed = diagnose_pair(archive, ("closed_a", "closed_b"), cameras, proprio)
            fixed = diagnose_pair(archive, ("fixed_a", "fixed_b"), cameras, proprio)
            source_commands = archive["closed_a_commands"]
            fixed["matches_source_commands"] = all(np.array_equal(archive[f"{label}_commands"], source_commands)
                                                   for label in ("fixed_a", "fixed_b"))
            rows.append(dict(seed=row["seed"], closed_loop=closed, fixed_replay=fixed))
    return dict(status="completed", source_summary_sha256=sha256(source), rows=rows)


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
        parser.add_argument(f"--{key}", type=Path)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--analyze-traces", type=Path, help="Read an existing paired trace directory without loading a model")
    parser.add_argument("--single-process-trace", action="store_true", help=argparse.SUPPRESS)
    args = parser.parse_args()
    if args.analyze_traces:
        result = analyze_traces(args.analyze_traces)
        if args.out is None:
            print(json.dumps(result))
        else:
            from tree_ablation_manifest import freeze_json
            freeze_json(args.out, result)
    else:
        if args.bank is None or args.run is None or args.out is None:
            parser.error("Live tracing requires --bank, --run and --out")
        run(args)


if __name__ == "__main__":
    main()
