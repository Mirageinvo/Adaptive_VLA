"""Freeze and evaluate final Square split-regularization checkpoints on new starts."""
import argparse
import json
from pathlib import Path

import numpy as np

from robomimic_can_replay import sha256, write_json
from robomimic_measurements import episodes, freeze_arm, signature, start_keys, verify_rollout_contract
from robomimic_square_tree import replay, rollout_bank
from robomimic_square_tree_exits import load_trained


def freeze_bank(seeds, reports):
    """Bind known Square banks, with one completed rollout per expected seed range."""
    used, states, exclusions, versions = set(), set(), {}, None
    for name, (path, start, count) in reports.items():
        protocol, rows = episodes(path)
        if protocol["seeds"] != list(range(start, start + count)):
            raise ValueError(f"{path}: does not cover the entire historical {name} bank")
        used.update(protocol["seeds"])
        hashes = [row["state_sha256"] for row in rows]
        states.update(hashes)
        exclusions[name] = dict(path=str(path.resolve()), sha256=sha256(path), seeds=protocol["seeds"], states=hashes)
        if name == "confirm256":
            versions = protocol["simulator_versions"]
    if set(seeds).intersection(used):
        raise ValueError("The candidate confirmation bank overlaps an earlier seed bank")
    return dict(seeds=seeds, excluded_states=sorted(states), exclusions=exclusions, simulator_versions=versions)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--run", type=Path, required=True)
    p.add_argument("--freeze", type=Path)
    p.add_argument("--seed-start", type=int, required=True)
    p.add_argument("--count", type=int, required=True)
    p.add_argument("--device", default="cuda:0")
    p.add_argument("--record-plans", action="store_true")
    args = p.parse_args()
    args.profile = "v100"
    manifest = args.run / "train.json"
    entry = freeze_arm(manifest, 24)
    if entry["task"] != "square" or entry["step"] != 4500:
        raise ValueError("Only final Square checkpoints are eligible")
    version = json.loads(args.freeze.read_text()) if args.freeze else None
    seeds = list(range(args.seed_start, args.seed_start + args.count))
    if version and (entry not in version["arms"].values() or not set(seeds) <= set(version["seeds"])):
        raise ValueError("Checkpoint or seeds are outside the frozen confirmation plan")
    policy, parent, snapshot = load_trained(args)
    bank = rollout_bank(parent, None, args.seed_start, args.count)
    if version and bank[2] != version["simulator_versions"]:
        raise ValueError("Installed simulator differs from the frozen Square protocol")
    snapshot = dict(snapshot, manifest=manifest)
    episode_plans = []
    if args.record_plans:
        original_reset, original_plan = policy.start_episode, policy.plan_chunk

        def reset():
            episode_plans.append([])
            original_reset()

        def plan(inputs, state):
            commands = original_plan(inputs, state)
            from hashlib import sha256 as digest
            episode_plans[-1].append(digest(np.ascontiguousarray(commands).tobytes()).hexdigest())
            return commands

        policy.start_episode, policy.plan_chunk = reset, plan
    replay(policy, parent, snapshot, bank, args.out)
    if args.record_plans:
        if len(episode_plans) != args.count or any(not x for x in episode_plans):
            raise ValueError("The A/A probe must collect every plan in a fresh report")
        write_json(args.out.with_suffix(".plans.json"), dict(report=sha256(args.out), plans=episode_plans))


def merge(paths, out, entry, frozen):
    protocol, rows = None, []
    for path in paths:
        current, episodes_in_block = episodes(path)
        verify_rollout_contract(path, current, entry)
        if (current["simulator_versions"] != frozen["simulator_versions"]
                or (protocol is not None and signature(protocol) != signature(current))):
            raise ValueError(f"{path}: report differs from the frozen simulator protocol")
        protocol = current
        rows.extend(episodes_in_block)
    if [r["seed"] for r in rows] != frozen["seeds"]:
        raise ValueError("Missing or reordered paired confirmation starts")
    states = {r["state_sha256"] for r in rows}
    if len(states) != len(rows):
        raise ValueError("The confirmation repeated a physical start across blocks")
    if states.intersection(frozen["excluded_states"]):
        raise ValueError("The confirmation overlaps a prior bank in physical state")
    starts = start_keys(rows, True)
    write_json(out, dict(status="completed", plan=dict(protocol, seeds=frozen["seeds"]), episodes=rows))
    return starts


if __name__ == "__main__":
    main()
