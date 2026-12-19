"""Measure late-phase coverage in the exact Square BAR training split."""

import argparse
import json
from pathlib import Path

import numpy as np

from robomimic_actions import action_spec
from robomimic_can_replay import SQUARE_ROOT, SQUARE_SHA256, checked_source, environment, episode, lock_output, sha256, source_splits, write_json
from robomimic_can_tail_coverage import window_coverage


PHASES = ("grasp", "lift", "near_peg", "lowered_over_peg", "release_command", "release", "task_success")
LIFT_M, PEG_XY_M = .025, .05
RENDER_SETTINGS = {"camera_depths", "camera_heights", "camera_names", "camera_widths",
                   "has_offscreen_renderer", "render_gpu_device_id", "use_camera_obs"}


def physics_metadata(meta):
    return dict(meta, env_kwargs={k: v for k, v in meta["env_kwargs"].items() if k not in RENDER_SETTINGS})


def trace(env, actions):
    task = env.base_env
    nut, gripper = task.nuts[0], task.robots[0].gripper
    sim = task.sim
    body = task.obj_body_id[nut.name]
    initial_z = float(sim.data.body_xpos[body, 2])
    previous_grip, previous_held = None, False
    phases = dict.fromkeys(PHASES)
    for step, action in enumerate(actions, 1):
        env.step(action)
        pos = sim.data.body_xpos[body]
        held = bool(task._check_grasp(gripper=gripper, object_geoms=nut.contact_geoms))
        lifted = pos[2] - initial_z >= LIFT_M
        near_peg = np.linalg.norm(pos[:2] - sim.data.body_xpos[task.peg1_body_id, :2]) <= PEG_XY_M
        events = (held, held and lifted, held and phases["lift"] is not None and near_peg,
                  phases["near_peg"] is not None and near_peg and not lifted,
                  phases["near_peg"] is not None and previous_grip is not None and previous_grip > 0 > action[-1],
                  phases["near_peg"] is not None and previous_held and not held and action[-1] < 0,
                  bool(env.is_success()["task"]))
        for phase, reached in zip(PHASES, events):
            if reached and phases[phase] is None:
                phases[phase] = step
        previous_grip, previous_held = action[-1], held
    return phases


def measure(args):
    manifest = args.bar / "train.json"
    bar = json.loads(manifest.read_text())
    if bar["task"] != "square" or bar["status"] != "completed" or bar.get("include_tail_windows", False):
        raise ValueError("Use the completed Square BAR with complete training windows")
    spec = action_spec(bar)
    horizon = bar.get("window_horizon", spec.horizon)
    with checked_source(args.source, SQUARE_SHA256, "square") as (source, env_meta, digest):
        split, origin = source_splits(source, bar["seed"])
        if (bar["episode_splits"] != dict(origin=origin, **split)
                or physics_metadata(bar["env_metadata"]) != physics_metadata(env_meta)):
            raise ValueError("The original demonstrations or simulator settings differ from the BAR checkpoint")
        train = split["train"]
        lengths = [len(source["data"][name]["actions"]) for name in train]
        complete = sum(max(0, n - horizon + 1) for n in lengths)
        if complete != bar["window_counts"]["train"]:
            raise ValueError("Complete-window count differs from the training report")
        rows = []
        selected = train[:args.count]
        for index, name in enumerate(selected, 1):
            actions, _, initial = episode(source["data"], name)
            with environment(env_meta, args.replay_seed) as env:
                env.reset()
                env.reset_to(initial)
                phases = trace(env, actions)
            rows.append(dict(demo=name, frames=len(actions), success=phases["task_success"] is not None,
                             phases={k: None if step is None else dict(step=step, **window_coverage(
                                 step, len(actions), horizon, spec.execute)) for k, step in phases.items()}))
            if index % 20 == 0 or index == len(selected):
                print(f"Square coverage {index}/{len(selected)}", flush=True)

    summary = {}
    for phase in PHASES:
        reached = [row["phases"][phase] for row in rows if row["success"] and row["phases"][phase] is not None]
        summary[phase] = dict(detected=len(reached), **{k: sum(r[k] for r in reached)
                                                       for k in window_coverage(1, 1, horizon, spec.execute)})
    report = dict(status="completed", task="square", source_sha256=digest, bar_train_sha256=sha256(manifest),
                  window_horizon=horizon, execute=spec.execute, lift_m=LIFT_M, peg_xy_m=PEG_XY_M,
                  complete_windows=complete, train_frames=sum(lengths), demonstrations=len(rows),
                  raw_successes=sum(r["success"] for r in rows), phases=summary)
    write_json(args.out, dict(report, episodes=rows))
    print(json.dumps(report, indent=2), flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--bar", required=True, type=Path)
    p.add_argument("--source", type=Path, default=SQUARE_ROOT / "source/demo_v15.hdf5")
    p.add_argument("--out", required=True, type=Path)
    p.add_argument("--replay-seed", type=int, default=101)
    p.add_argument("--count", type=int)
    args = p.parse_args()
    if args.count is not None and args.count <= 0:
        p.error("Expected a positive demonstration count")
    with lock_output(args.out):
        if args.out.exists():
            p.error("Choose a fresh coverage report")
        measure(args)
