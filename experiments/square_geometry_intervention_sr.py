"""Closed-loop Square geometry intervention on the audited development bank."""
import argparse
from contextlib import nullcontext
import hashlib
from pathlib import Path

import numpy as np
import torch

from evaluate_square_prefix_pilot import evaluate
from robomimic_can_replay import sha256
from robomimic_square_tree import DATASETS, matched_windows, window_inputs
from smolvla_prepare import read
from square_geometry_intervention import geometry_override
from square_parent_permutation import record_visual_maps, replay_visual_maps
from tree_ablation_manifest import freeze_json
from tree_mechanisms_cache import capture, sampled_rows


@torch.inference_mode()
def catalog(args, policy, parent, report):
    dataset = args.dataset or DATASETS["square"]
    provenance = dict(weights_sha256=report["weights_sha256"], dataset_sha256=parent["dataset_sha256"],
                      sample_seed=args.donor_seed, count=args.catalog_count)
    if args.catalog.exists():
        cached = read(args.catalog)
        if cached["source"] != provenance:
            raise ValueError("The saved donor catalog belongs to a different policy or sampling protocol")
        return cached
    windows, _ = matched_windows(parent, dataset)
    grids = {}
    for index in sampled_rows(windows, dataset, "valid", args.catalog_count, args.donor_seed):
        _, demo, start = windows.splits["valid"][index]
        inputs, states, _ = window_inputs(policy, windows, "valid", index)
        features = capture(policy, inputs, states)
        grid = torch.cat([features[f"iv{depth}"][0] for depth in (8, 16, 24)]).cpu().tolist()
        grids.setdefault(demo, []).append(dict(start=start, intervals=grid))
    means = [np.mean([r["intervals"] for r in group], axis=0) for group in grids.values()]
    result = dict(source=provenance, demos=grids, mean=np.mean(means, axis=0).tolist())
    freeze_json(args.catalog, result)
    return result


def configure(args, policy, parent, report):
    model = policy.model
    if (model.tree_variant.get("parent_feature") != "level_mean"
            or model.tree_variant.get("temporal_geometry") != "learned" or getattr(model, "prefix_pilot", {})):
        raise ValueError("Geometry intervention requires S10 with learned intervals")
    library = catalog(args, policy, parent, report)
    groups = tuple(library["demos"].items())
    arm = args.geometry_arm
    original, reset = model.forward, policy.start_episode
    rng = None

    def start():
        nonlocal rng
        rng = None
        if arm == "G02":
            policy.geometry_donor_trace = []
        return reset()

    def predict(batch, offset, state, *a, **kw):
        nonlocal rng
        grid = None
        if arm == "G01":
            grid = library["mean"]
        elif arm == "G02":
            if rng is None:
                # Depend on the initial observed state only, so later donor
                # draws are exogenous to the resulting closed-loop trajectory.
                initial = torch.as_tensor(state).detach().float().cpu().contiguous().numpy().tobytes()
                salt = int.from_bytes(hashlib.sha256(initial).digest()[:8], "little")
                rng = np.random.default_rng([args.donor_seed, salt])
            demo, group = groups[rng.integers(len(groups))]
            donor = group[rng.integers(len(group))]
            grid = donor["intervals"]
            policy.geometry_donor_trace.append(dict(demo=demo, start=donor["start"]))
        if args.freeze_visual_router and arm != "G00":
            with record_visual_maps(model) as maps:
                original(batch, offset, state, *a, **kw)
            with geometry_override(model, arm, grid), replay_visual_maps(model, maps):
                return original(batch, offset, state, *a, **kw)
        with geometry_override(model, arm, grid):
            return original(batch, offset, state, *a, **kw)

    policy.start_episode = start
    model.forward = predict
    return dict(arm=arm, donor_catalog_sha256=sha256(args.catalog), donor_seed=args.donor_seed,
                donor_selection="initial_state_then_plan_index", frozen_visual_router=args.freeze_visual_router,
                donor_trace="demo_and_start_by_plan" if arm == "G02" else None,
                implementation_sha256=sha256(Path(__file__)),
                override_sha256=sha256(Path(__file__).with_name("square_geometry_intervention.py")))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for field in ("run", "bank", "aa", "out", "catalog"):
        parser.add_argument(f"--{field}", type=Path, required=True)
    parser.add_argument("--geometry-arm", choices=("G00", "G01", "G02", "G03", "G04"), required=True)
    parser.add_argument("--catalog-count", type=int, default=64)
    parser.add_argument("--donor-seed", type=int, default=101)
    parser.add_argument("--freeze-visual-router", action="store_true")
    parser.add_argument("--count", type=int, choices=(32, 64), default=64)
    parser.add_argument("--dataset", type=Path)
    parser.add_argument("--device", default="cuda:0")
    args = parser.parse_args()
    if min(args.catalog_count, args.donor_seed) < 1:
        parser.error("A positive donor seed and catalog size are required")
    args.profile, args.depth, args.visual_parent, args.parent_mix = "v100", 24, None, None
    evaluate(args, setup_geometry=lambda policy, parent, report: configure(args, policy, parent, report))


if __name__ == "__main__":
    main()
