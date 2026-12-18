"""Compare Tool Hang recorded states with replayed actions without changing the replay gate."""
import argparse
import csv
import hashlib
from importlib import metadata
from pathlib import Path

import numpy as np

from robomimic_can_replay import checked_source, environment, episode, lock_output, read_masks, write_json
from robomimic_tasks import TASKS, task_paths


def state(env):
    return np.asarray(env.env.sim.get_state().flatten())


def phase(env, observation=None):
    task = env.env
    if observation is None:
        observation = env.get_observation()
    return dict(success=bool(env.is_success()["task"]), assembled=bool(task._check_frame_assembled()),
                hung=bool(task._check_tool_on_frame()),
                gripper_qpos=observation["robot0_gripper_qpos"].tolist(),
                positions={name: task.sim.data.body_xpos[index].tolist()
                           for name, index in task.obj_body_id.items()})


def replay(env_meta, actions, states, initial, seed, state_atol, anchors):
    offsets = (1, 4, 8, 16, 32)
    targets = {min(start + offset, len(actions) - 1) for start in anchors for offset in offsets}
    drift, sampled, prefix, first_success, done_step = [], {}, [], None, None
    with environment(env_meta, seed) as env:
        env.reset()
        env.reset_to(initial)
        bounds = np.asarray(env.env.action_spec)
        if actions.shape[1] != bounds.shape[1]:
            raise ValueError("Recorded actions do not match controller dimension")
        for step, action in enumerate(actions):
            actual = state(env)
            drift.append(float(np.max(np.abs(actual - states[step]))))
            if step in (0, 4, 8, 16):
                prefix.append(hashlib.sha256(actual.tobytes()).hexdigest())
            if step in targets:
                sampled[step] = dict(state_max_abs=drift[-1], **phase(env))
            _, _, done, _ = env.step(action)
            if first_success is None and env.is_success()["task"]:
                first_success = step + 1
            if done:
                done_step = step + 1
                break
        terminal = phase(env)
    return dict(first_success_step=first_success, done_step=done_step, executed_steps=len(drift),
                first_state_difference=next((i for i, d in enumerate(drift) if d > state_atol), None),
                max_state_difference=max(drift), final=terminal, prefix=prefix, samples=sampled,
                controller_bounds=bounds.tolist(), outside=int(np.any(
                    (actions < bounds[0]) | (actions > bounds[1]), axis=1).sum()))


def diagnose_demo(env_meta, actions, states, initial, seed, state_atol):
    recorded, terminal, forks = [], {}, {}
    with environment(env_meta, seed) as env:
        env.reset()
        env.reset_to(initial)
        for step, saved in enumerate(states):
            observation = env.reset_to({"states": saved})
            current = phase(env, observation)
            recorded.append(dict(step=step, gripper_command=float(actions[step, -1]), **current))
        env.step(actions[-1])
        terminal = phase(env)
        first_assembly = next((item["step"] for item in recorded if item["assembled"]), len(states) // 2)
        first_hang = next((item["step"] for item in recorded if item["hung"]), len(states) - 1)
        anchors = sorted({0, max(0, first_assembly - 8), max(0, first_hang - 8)})
        for start in anchors:
            env.reset()
            env.reset_to(initial)
            env.reset_to({"states": states[start]})
            window = {}
            for offset, action in enumerate(actions[start:min(start + 32, len(states) - 1)], 1):
                _, _, done, _ = env.step(action)
                if offset in (1, 4, 8, 16, 32):
                    error = float(np.max(np.abs(state(env) - states[start + offset])))
                    window[str(start + offset)] = dict(state_max_abs=error, **phase(env))
                if done:
                    break
            forks[str(start)] = window
    full = replay(env_meta, actions, states, initial, seed, state_atol, anchors)
    repeat = replay(env_meta, actions, states, initial, seed, state_atol, ())
    return dict(recorded_steps=len(states), recorded=recorded, recorded_final_action=terminal,
                full=full, reset_windows=forks, fresh_prefix_matches=full["prefix"] == repeat["prefix"])


def export_video(path, env_meta, actions, initial, seed):
    import imageio.v2 as imageio

    camera = TASKS["tool_hang"].cameras[0] + "_image"
    with environment(env_meta, seed, 224) as env, imageio.get_writer(path, fps=5) as writer:
        env.reset()
        frames = env.reset_to(initial)
        writer.append_data(frames[camera])
        for step, action in enumerate(actions, 1):
            frames, _, done, _ = env.step(action)
            if step % 4 == 0 or done or step == len(actions):
                writer.append_data(frames[camera])
            if done:
                break


def main(args):
    task = "tool_hang"
    if args.out.exists():
        raise ValueError("Use a new diagnosis output directory")
    with checked_source(args.source, TASKS[task].source_sha256, task) as (data, env_meta, digest):
        demos = sorted(data["data"], key=lambda name: int(name.rsplit("_", 1)[1]))
        split, _ = read_masks(data, demos, args.seed)
        selected = args.demo or split["valid"]
        if len(set(selected)) != len(selected) or not set(selected) <= set(split["valid"]):
            raise ValueError("Select unique validation demonstrations")
        if len(set(args.video)) != len(args.video) or not set(args.video) <= set(selected):
            raise ValueError("Select unique videos from the diagnosed demonstrations")
        args.out.mkdir(parents=True)
        report = dict(status="incomplete", task=task, source_sha256=digest, env_metadata=env_meta,
                      packages={name: metadata.version(name) for name in ("robomimic", "robosuite", "mujoco")},
                      seed=args.seed, state_atol=args.state_atol, demos={})
        path = args.out / "diagnosis.json"
        write_json(path, report)
        for demo in selected:
            actions, states, initial = episode(data["data"], demo)
            row = diagnose_demo(env_meta, actions, states, initial, args.seed, args.state_atol)
            if demo in args.video:
                video = args.out / f"{demo}.mp4"
                export_video(video, env_meta, actions, initial, args.seed)
                row["video"] = video.name
            report["demos"][demo] = row
            write_json(path, report)
            print(demo, row["recorded_final_action"]["success"], row["full"]["first_success_step"],
                  row["full"]["first_state_difference"], flush=True)
    with (args.out / "episodes.csv").open("w", newline="") as file:
        writer = csv.writer(file)
        writer.writerow(("demo", "recorded_steps", "recorded_success", "recorded_final_action_success",
                         "replay_success_step", "done_step", "executed_steps", "first_state_difference",
                         "max_state_difference", "out_of_bounds", "prefix_bitwise"))
        for demo, row in report["demos"].items():
            full = row["full"]
            writer.writerow((demo, row["recorded_steps"], any(point["success"] for point in row["recorded"]),
                             row["recorded_final_action"]["success"], full["first_success_step"],
                             full["done_step"], full["executed_steps"], full["first_state_difference"],
                             full["max_state_difference"], full["outside"], row["fresh_prefix_matches"]))
    report["status"] = "completed"
    write_json(path, report)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, default=task_paths("tool_hang")[0] / "source/demo_v15.hdf5")
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--demo", action="append", help="Validation demonstration, repeatable")
    parser.add_argument("--video", action="append", default=[], metavar="DEMO", help="Record a diagnostic replay, repeatable")
    parser.add_argument("--seed", type=int, default=101)
    parser.add_argument("--state-atol", type=float, default=1e-6)
    args = parser.parse_args()
    with lock_output(args.out.with_suffix(".diagnosis")):
        main(args)
