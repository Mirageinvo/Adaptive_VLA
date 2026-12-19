"""Verify archived action alignment and live observation parity on a PH mini dataset."""
import argparse

import h5py
import numpy as np

from robomimic_can_replay import checked_source, environment, episode, require_passed_replay, write_json
from robomimic_tasks import TASKS, camera_keys, proprio_keys, task_paths


def audit(task):
    data_root, reports = task_paths(task)
    source = data_root / "source/demo_v15.hdf5"
    mini = data_root / "mini_image.hdf5"
    report = reports / "replay.json"
    spec = TASKS[task]
    proprio = proprio_keys(task)
    require_passed_replay(report, mini, source_sha256=spec.source_sha256, task=task)
    with checked_source(source, spec.source_sha256, task) as (raw, meta, digest), h5py.File(mini) as cache:
        demos = []
        rgb = camera_keys(task)
        size = next(iter(cache["data"].values()))["obs"][rgb[0]].shape[1]
        with environment(meta, 101, size) as env:
            for name, demo in cache["data"].items():
                commands, states, initial = episode(raw["data"], name, action_dim=spec.action_dim)
                np.testing.assert_array_equal(demo["actions"], commands)
                np.testing.assert_array_equal(demo["states"], states)
                env.reset()
                obs = env.reset_to(initial)
                frames = sorted({0, 1, len(commands) // 2, len(commands) - 1})
                for frame in frames:
                    if frame:
                        obs = env.reset_to({"states": states[frame]})
                    for key in (*proprio, *rgb):
                        np.testing.assert_array_equal(obs[key], demo["obs"][key][frame], err_msg=f"{name}/{frame}/{key}")
                    stop = min(frame + 20, len(commands))
                    np.testing.assert_array_equal(demo["actions"][frame:stop], commands[frame:stop])
                demos.append(dict(demo=name, length=len(commands), observations=frames))
        lengths = [len(row["actions"]) for row in raw["data"].values()]
    if max(lengths) > spec.horizon:
        raise ValueError(f"{task}: some recorded episodes exceed the fixed evaluation horizon")
    write_json(reports / "parity.json", dict(status="completed", task=task, source_sha256=digest,
               cameras=rgb, proprio=proprio, demos=demos, environment=meta, episode_horizon=spec.horizon,
               raw_demonstrations=len(lengths), length_percentiles=np.percentile(lengths, [50, 95, 100]).tolist()))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--task", choices=TASKS, required=True)
    audit(parser.parse_args().task)
