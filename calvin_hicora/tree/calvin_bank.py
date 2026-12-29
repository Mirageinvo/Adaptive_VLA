#!/usr/bin/env python3
"""Pin the CALVIN evaluation bank: one call of the official get_sequences(1000).

Writes bank.json with, per chain: seq_id (generator order), the initial condition
with its original key order, the derived robot_obs/scene_obs, the physical-state
hash, the five task IDs and the instruction strings used by the evaluator.
Smoke tests and pilots use prefixes or subsets of this same bank; never call
get_sequences with another count (the count changes the generated sequences).

Usage:
    python calvin_bank.py --out BANK_DIR
"""
from __future__ import annotations

import argparse
import json
import subprocess
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import calvin_common as cc  # noqa: E402


def git_rev(path: Path) -> str:
    try:
        return subprocess.check_output(["git", "-C", str(path), "rev-parse", "HEAD"], text=True).strip()
    except Exception:
        return "unknown"


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--n", type=int, default=1000)
    args = p.parse_args()

    sr_eval, helpers = cc.load_eval_modules()
    get_sequences = helpers.ensure_get_sequences()
    annotations = sr_eval._load_annotations(cc.HICORA)
    sequences = get_sequences(args.n, num_workers=4)

    chains = []
    for seq_id, (initial_state, sequence) in enumerate(sequences):
        robot_obs, scene_obs = helpers.get_env_state_for_initial_condition(initial_state)
        tasks = [str(t) for t in sequence]
        chains.append({
            "seq_id": seq_id,
            "initial_state": {k: (v.item() if hasattr(v, "item") else v) for k, v in initial_state.items()},
            "initial_state_keys": list(initial_state.keys()),
            "robot_obs": np.asarray(robot_obs, np.float64).round(8).tolist(),
            "scene_obs": np.asarray(scene_obs, np.float64).round(8).tolist(),
            "state_hash": cc.physical_state_hash(robot_obs, scene_obs),
            "tasks": tasks,
            "instructions": [str(annotations[t][0]) for t in tasks],
        })

    ann_path = cc.HICORA / "env" / "calvin" / "calvin_models" / "conf" / "annotations" / "new_playtable_validation.yaml"
    tasks_path = (cc.HICORA / "env" / "calvin" / "calvin_models" / "conf" / "callbacks" / "rollout" / "tasks"
                  / "new_playtable_tasks.yaml")
    body = {"n": args.n, "chains": chains}
    meta = {
        "generator": "calvin_agent.evaluation.multistep_sequences.get_sequences (via calvin_hulc_helpers)",
        "count_argument": args.n,
        "chains_sha256": cc.sha256_bytes(cc.canonical_json(body)),
        "unique_physical_states": len({c["state_hash"] for c in chains}),
        "unique_initial_conditions": len({json.dumps(c["initial_state"], sort_keys=True) for c in chains}),
        "annotations_sha256": cc.sha256_file(ann_path),
        "tasks_config_sha256": cc.sha256_file(tasks_path),
        "helpers_sha256": cc.sha256_file(cc.HICORA / "evaluator" / "calvin_hulc_helpers.py"),
        "calvin_commit": git_rev(cc.HICORA / "env" / "calvin"),
        "calvin_env_commit": git_rev(cc.HICORA / "env" / "calvin_env"),
    }
    args.out.mkdir(parents=True, exist_ok=True)
    (args.out / "bank.json").write_text(json.dumps({"meta": meta, **body}, indent=1) + "\n")
    print(json.dumps(meta, indent=2))


if __name__ == "__main__":
    main()
