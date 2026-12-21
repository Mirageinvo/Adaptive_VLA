"""Measure normalized split fractions and fixed-fraction interventions on held-out Square frames."""
import argparse
import json
from pathlib import Path

import numpy as np
import torch

from k34_split_regularization import describe as describe_ratios, ratios
from robomimic_can_replay import lock_output, sha256, write_json
from robomimic_square_parent_prior import OBS_KEYS, action_changes
from robomimic_square_temporal import describe, freeze_split_ratios
from robomimic_square_tree import replay, rollout_bank
from robomimic_square_tree_exits import load_trained

FIXED_MODES = ("fixed_ratio_mean", "fixed_ratio_half")


def measure_geometry(args, policy, archive, archive_sha, weights_sha):
    import h5py

    train = archive["train"]
    validation = archive["validation"]
    frames = []

    def hook(_model, _inputs, output):
        frames.append((tuple(r.detach().cpu() for r in ratios(output)), output["leaves"].detach().cpu()[0]))

    def capture(obs):
        policy.start_episode()
        commands = np.stack((policy(ob=obs), *policy.pending))
        if len(frames) != 1 or commands.shape != (8, 7):
            raise RuntimeError("Expected one complete Square plan")
        fractions, leaves = frames.pop()
        return commands, fractions, leaves

    def sample(demo, step):
        group = source["data"][demo]["obs"]
        return {key: group[key][step] for key in OBS_KEYS}

    def levels(rows):
        return tuple(torch.cat(x) for x in zip(*(r[1] for r in rows), strict=True))

    register = policy.model.register_forward_hook(hook)
    try:
        with h5py.File(args.dataset, "r") as source:
            measured = [capture(sample(demo, step)) for demo, step in train]
            learned_levels = levels(measured)
            means = tuple(r.mean(0).clamp(.25, .75) for r in learned_levels)
            halves = tuple(torch.full_like(r, .5) for r in means)
            val, changes = [], []
            for row in validation:
                obs = sample(row["demo"], row["step"])
                commands, fractions, leaves = capture(obs)
                val.append((commands, fractions, leaves))
                if not changes and not np.array_equal(commands, capture(obs)[0]):
                    raise RuntimeError("The same observation produced a different native plan")
                by_mode = {}
                for mode, fixed in (("fixed_ratio_mean", means), ("fixed_ratio_half", halves)):
                    with freeze_split_ratios(policy.model, fixed):
                        alternative, seen, nodes = capture(obs)
                    for actual, wanted in zip(seen, fixed, strict=True):
                        torch.testing.assert_close(actual[0], wanted, atol=1e-6, rtol=0)
                    torch.testing.assert_close(leaves[::4, 0], nodes[::4, 0], atol=0, rtol=0)
                    by_mode[mode] = action_changes(commands, alternative)
                changes.append(dict(demo=row["demo"], step=row["step"], phase=row["phase"], **by_mode))
    finally:
        register.remove()
    valid_levels = levels(val)
    return dict(checkpoint_sha256=weights_sha, archive_sha256=archive_sha,
                arm=args.arm, train=describe_ratios(learned_levels), valid=describe_ratios(valid_levels),
                train_geometry=describe(torch.stack([r[2] for r in measured])),
                valid_geometry=describe(torch.stack([r[2] for r in val])),
                mean_fractions=[r.tolist() for r in means], changes=changes,
                valid_saturation=float(torch.cat([r.flatten() for r in valid_levels]).sub(.5).abs().ge(.24).float().mean()))


def pinned_geometry(output, arm, archive_sha, weights_sha):
    reports = {mode: output.with_name(f"{mode}.json") for mode in FIXED_MODES}
    existing = {mode: path for mode, path in reports.items() if path.is_file()}
    if not existing:
        return None
    if not output.is_file():
        raise ValueError(f"{output}: missing geometry for an existing rollout")
    geometry = json.loads(output.read_text())
    if (geometry.get("arm") not in (arm, "tree101") or geometry.get("archive_sha256") != archive_sha
            or geometry.get("checkpoint_sha256") != weights_sha):
        raise ValueError(f"{output}: geometry belongs to a different policy or archive")
    geometry_sha = sha256(output)
    for mode, path in existing.items():
        plan = json.loads(path.read_text())["plan"]
        if (plan.get("geometry_report_sha256") != geometry_sha or plan.get("checkpoint_sha256") != weights_sha
                or plan.get("temporal_geometry") != mode):
            raise ValueError(f"{path}: rollout plan does not match the saved geometry")
    return geometry


def main():
    p = argparse.ArgumentParser(description=__doc__)
    for opt in ("--run", "--out", "--archive", "--dataset"):
        p.add_argument(opt, type=Path, required=True)
    p.add_argument("--arm", default="tree101")
    p.add_argument("--device", default="cuda:0")
    p.add_argument("--reference", type=Path)
    p.add_argument("--count", type=int, default=0)
    p.add_argument("--rollout-modes", nargs="+", choices=FIXED_MODES, default=FIXED_MODES)
    args = p.parse_args()
    args.profile = "v100"
    policy, parent, snapshot = load_trained(args)
    archive = json.loads(args.archive.read_text())
    if (parent["task"] != "square" or not policy.model.hierarchical or sha256(args.dataset) != parent["dataset_sha256"]
            or archive["dataset_sha256"] != parent["dataset_sha256"]):
        raise ValueError("Expected Square K-34 and the original geometry analysis dataset")
    if (len(archive["train"]), len(archive["validation"])) != (96, 60):
        raise ValueError("Expected the original 96 train and 60 validation observations")
    archive_sha, weights_sha = sha256(args.archive), snapshot["weights_sha256"]
    output = args.out / "geometry_eval.json"
    with lock_output(output):
        geometry = pinned_geometry(output, args.arm, archive_sha, weights_sha)
        if geometry is None:
            geometry = measure_geometry(args, policy, archive, archive_sha, weights_sha)
            write_json(output, geometry)
        if not args.count:
            return
        means = tuple(torch.tensor(row, dtype=torch.float32) for row in geometry["mean_fractions"])
        halves = tuple(torch.full_like(row, .5) for row in means)
        geometry_sha = sha256(output)
        bank = rollout_bank(parent, args.reference, None, args.count)
        snapshot = dict(snapshot, manifest=args.run / "train.json")
        original_metadata = policy.rollout_metadata
        for mode, fixed in (("fixed_ratio_mean", means), ("fixed_ratio_half", halves)):
            if mode not in args.rollout_modes:
                continue
            policy.rollout_metadata = lambda mode=mode: dict(original_metadata(), temporal_geometry=mode,
                                                             geometry_report_sha256=geometry_sha)
            with freeze_split_ratios(policy.model, fixed):
                replay(policy, parent, snapshot, bank, args.out / f"{mode}.json")


if __name__ == "__main__":
    main()
