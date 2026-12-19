"""Measure which recorded Can phases the complete BAR training windows cover."""

import argparse
import json
from pathlib import Path

from robomimic_actions import action_spec
from robomimic_can_phases import trace
from robomimic_can_replay import CAN_SHA256, ROOT, checked_source, environment, episode, lock_output, sha256, source_splits, write_json


PHASES = ("grasp", "lift", "transport", "place", "release_command", "release")


class Recorded:
    def __init__(self, actions):
        self.actions = actions

    def start_episode(self):
        self.remaining = iter(self.actions)

    def __call__(self, ob):
        return next(self.remaining)


def window_coverage(step, frames, horizon, execute):
    """A phase after action t is visible from obs[t+1]."""
    action_index = step - 1
    last_start = frames - horizon
    return dict(
        observed_in_recording=step < frames,
        complete_observation_start=step <= last_start,
        action_observation_start=action_index <= last_start,
        action_in_executed_prefix=last_start >= max(0, action_index - execute + 1),
    )


def measure(args):
    manifest = args.bar / "train.json"
    bar = json.loads(manifest.read_text())
    spec = action_spec(bar)
    horizon = bar.get("window_horizon", spec.horizon)
    if bar.get("task") != "can" or bar["status"] != "completed" or bar.get("include_tail_windows", False):
        raise ValueError("Expected a completed Can BAR using complete training windows")

    rows = []
    with checked_source(args.source, CAN_SHA256, "can") as (source, env_meta, digest):
        split, origin = source_splits(source, bar["seed"])
        train = split["train"]
        if bar["episode_splits"] != dict(origin=origin, **split):
            raise ValueError("Raw archive and BAR use different demonstration splits")
        lengths = [len(source["data"][name]["actions"]) for name in train]
        complete = sum(max(0, n - horizon + 1) for n in lengths)
        if complete != bar["window_counts"]["train"]:
            raise ValueError("Raw archive and BAR have different complete window counts")
        for index, name in enumerate(train, 1):
            actions, _, initial = episode(source["data"], name)
            with environment(env_meta, args.replay_seed) as env:
                env.reset()
                observation = env.reset_to(initial)
                result = trace(Recorded(actions), env, observation, len(actions), coverage=True)
            phases = {phase: dict(step=step, **window_coverage(step, len(actions), horizon, spec.execute))
                      if (step := result["phases"][phase]) is not None else None for phase in PHASES}
            rows.append(dict(demo=name, success=result["success"], frames=len(actions), phases=phases))
            if index % 20 == 0 or index == len(train):
                print(f"Can coverage {index}/{len(train)} demos", flush=True)

    summary = {}
    for phase in PHASES:
        reached = [r["phases"][phase] for r in rows if r["success"] and r["phases"][phase] is not None]
        summary[phase] = dict(detected=len(reached), **{
            key: sum(e[key] for e in reached) for key in window_coverage(1, 1, horizon, spec.execute)
        })
    report = dict(status="completed", source_sha256=digest, bar_train_sha256=sha256(manifest),
                  window_horizon=horizon, execute=spec.execute, complete_windows=complete, frames=sum(lengths),
                  demonstrations=len(rows), raw_successes=sum(r["success"] for r in rows),
                  lift_min_m=.04, place_max_m_above_initial=.04, phases=summary, episodes=rows)
    write_json(args.out, report)
    print(json.dumps({k: v for k, v in report.items() if k != "episodes"}, indent=2), flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--bar", required=True, type=Path)
    p.add_argument("--source", type=Path, default=ROOT / "source/demo_v15.hdf5")
    p.add_argument("--out", required=True, type=Path)
    p.add_argument("--replay-seed", type=int, default=101)
    a = p.parse_args()
    with lock_output(a.out):
        if a.out.exists():
            p.error("Choose a fresh coverage report")
        measure(a)
