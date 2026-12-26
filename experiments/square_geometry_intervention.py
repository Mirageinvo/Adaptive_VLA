"""Offline paired interventions on the learned temporal grid of S10."""
import argparse
from contextlib import contextmanager
from pathlib import Path
from unittest.mock import patch

import numpy as np
import torch
from scipy.spatial.transform import Rotation

import k21_model
from robomimic_can_replay import sha256, write_json
from robomimic_square_pose_feedback import osc_scale
from robomimic_square_tree import DATASETS, matched_windows, window_inputs
from robomimic_square_tree_exits import POSITION_OFFSET, load_trained
from square_geometry_statistics import paired_geometry, summarize
from square_prefix_pilot import root_intervals
from tree_mechanisms_cache import capture, demonstration_poses, sampled_rows


@contextmanager
def geometry_override(model, arm, grid):
    ops = model.T
    use_grid = arm in ("G01", "G02")

    def root(logits, fixed=False):
        if use_grid:
            return logits.new_tensor(grid[:4], dtype=torch.float32)[None].expand(logits.shape[0], -1, -1)
        return root_intervals(logits) if arm == "G04" else ops["root"](logits, True)

    def split(intervals, logits, fixed=False):
        if not use_grid:
            return ops["split"](intervals, logits, True)
        count = intervals.shape[1]
        start = 4 if count == 4 else 12
        children = intervals.new_tensor(grid[start:start + 2 * count])[None].expand(intervals.shape[0], -1, -1)
        return children, children[:, ::2, 1]

    if arm == "G00":
        yield
    else:
        with patch.object(model, "T", dict(ops, root=root, split=split)):
            yield


def action_errors(prediction, reference, scale):
    prediction, reference = np.clip(prediction, -1, 1) * scale, np.clip(reference, -1, 1) * scale
    translation = 1000 * np.linalg.norm(prediction[:, :3] - reference[:, :3], axis=-1)
    orientation = Rotation.from_rotvec(prediction[:, 3:]) * Rotation.from_rotvec(reference[:, 3:]).inv()
    return translation, np.rad2deg(orientation.magnitude())


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("run", "out"):
        parser.add_argument(f"--{name}", type=Path, required=True)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--dataset", type=Path)
    parser.add_argument("--count", type=int, default=256)
    parser.add_argument("--sample-seed", type=int, default=101)
    parser.add_argument("--source-revision")
    args = parser.parse_args()
    args.profile = "v100"
    if args.count < 2 or args.out.exists():
        parser.error("Use a fresh report and at least two validation windows")
    policy, parent, report = load_trained(args)
    model = policy.model
    if (parent["task"] != "square" or model.tree_variant.get("parent_feature") != "level_mean"
            or model.tree_variant.get("temporal_geometry") != "learned" or getattr(model, "prefix_pilot", {})):
        raise ValueError("Expected S10 with learned geometry")
    dataset = args.dataset or DATASETS["square"]
    windows, _ = matched_windows(parent, dataset)
    ids = sampled_rows(windows, dataset, "valid", args.count, args.sample_seed)
    names = ("G00", "G01", "G02", "G03", "G04")
    grids, demos, rotations, keys = [], [], [], []
    output = dict(status="incomplete", training_seed=report["seed"], source_revision=args.source_revision,
                  weights_sha256=report["weights_sha256"], dataset_sha256=report["dataset_sha256"],
                  train_sha256=sha256(args.run / "train.json"), implementation_sha256=sha256(Path(__file__)),
                  arms=dict(zip(names, ("own", "leave_demo_out_mean", "cross_demo_donor",
                                        "uniform", "prefix50"), strict=True)), rows=[])
    with torch.inference_mode():
        for index in ids:
            _, demo, start = windows.splits["valid"][index]
            inputs, state, _ = window_inputs(policy, windows, "valid", index)
            features = capture(policy, inputs, state)
            grids.append(torch.cat([features[f"iv{depth}"][0] for depth in (8, 16, 24)]).cpu().numpy())
            _, rotation = demonstration_poses(dataset, demo, start)
            rotations.append(Rotation.from_matrix(rotation[1:] @ rotation[:-1].transpose(0, 2, 1)).magnitude())
            keys.append((demo, start))
            demos.append(demo)
        grids = np.stack(grids)
        averages, donors = paired_geometry(grids, demos, args.sample_seed, 1)
        threshold = float(np.quantile(rotations, .75))
        output["fast_rotation_threshold_rad_per_step"] = threshold
        output["donor_seed"] = args.sample_seed
        scale = osc_scale(parent)
        for position, index in enumerate(ids):
            inputs, state, target, valid = window_inputs(policy, windows, "valid", index, include_valid=True)
            if not valid.all():
                raise ValueError("Interventions require 20 real actions")
            reference = target[0, :, :6].float().cpu().numpy()
            high_rotation = rotations[position] >= threshold
            errors = {}
            for arm, grid in zip(names, (None, averages[position], grids[donors[0, position]], None, None),
                                 strict=True):
                with geometry_override(model, arm, grid), torch.autocast("cuda", dtype=policy.dtype):
                    plan = model(inputs, POSITION_OFFSET, k21_model.state11(state), exit_depth=24)
                motion, angle = action_errors(plan["arm"][0].float().cpu().numpy(), reference, scale)
                errors[arm] = dict(motion_mm=float(motion.mean()), rotation_deg=float(angle.mean()),
                                   prefix_motion_mm=float(motion[:policy.execute].mean()),
                                   prefix_rotation_deg=float(angle[:policy.execute].mean()),
                                   fast_rotation_deg=float(angle[high_rotation].mean()) if high_rotation.any() else None)
            demo, start = keys[position]
            output["rows"].append(dict(index=index, demo=demo, start=start,
                                       donor_index=ids[donors[0, position]], errors=errors))
            if (position + 1) % 16 == 0:
                write_json(args.out, output)
                print(f"{position + 1}/{args.count}", flush=True)
    metrics = tuple(output["rows"][0]["errors"]["G00"])
    arrays = {arm: {m: np.asarray([row["errors"][arm][m] for row in output["rows"]], dtype=float)
                    for m in metrics} for arm in names}
    output["summary"] = {arm: {
        metric: dict(absolute=summarize(values, np.asarray(demos), args.sample_seed),
                     delta_vs_own=summarize(values - arrays["G00"][metric], np.asarray(demos), args.sample_seed))
        for metric, values in by_metric.items()
    } for arm, by_metric in arrays.items()}
    output["status"] = "completed"
    write_json(args.out, output)


if __name__ == "__main__":
    main()
