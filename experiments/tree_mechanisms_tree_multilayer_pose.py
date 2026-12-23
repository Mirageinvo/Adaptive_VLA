"""Compare Tree and Flat pose forecasts with the same multilayer readout and time grid."""
import argparse
from pathlib import Path

import numpy as np
import torch
from torch import nn

from robomimic_can_replay import lock_output, sha256
from robomimic_square_aa_trace import save_trace
from smolvla_prepare import read
from tree_ablation_manifest import freeze_json
from tree_mechanisms_cache import load_cache
from tree_mechanisms_k35_panel import check_stages
from tree_mechanisms_native_flat_pose import NativeFlatPose, POSE_DATA, QUERIES
from tree_mechanisms_pose_controls import DEPTHS, NODE_COUNTS, extract_matched, predictions
from tree_mechanisms_probes import HORIZON, fit_probe
from tree_mechanisms_square import load_square, square_base


class TreeMultilayerPose(NativeFlatPose):
    """Read each leaf and both ancestors at the same 16 fixed future times."""

    def __init__(self, widths):
        super().__init__(widths, multilayer=True)

    def landmarks(self, batch):
        path_features = dict(batch)
        for depth, count in zip(DEPTHS, NODE_COUNTS, strict=True):
            key = f"h{depth}"
            features = batch[key]
            if features.ndim != 3 or features.shape[1] != count:
                raise ValueError(f"Expected {count} Tree nodes at L{depth}")
            path_features[key] = features.repeat_interleave(QUERIES // count, dim=1)
        return super().landmarks(path_features)


def check_source(source, reference, seed):
    if (source["k34"]["seed"] != seed
            or any(source[key] != reference[key] for key in ("bar", "dataset_sha256", "window_counts"))):
        raise ValueError("Tree checkpoint seed, BAR or Square training bank differs from the registered source")


def check_window_identity(actual, reference, label):
    for key in POSE_DATA:
        if actual[key].dtype != reference[key].dtype or not np.array_equal(actual[key], reference[key]):
            raise ValueError(f"{label}: {key} differs from the frozen pose bank")


def extract(args, plan, cache, cache_sha):
    dataset = Path(plan["dataset"])
    reference = read(cache)["contract"]["source"]
    source = square_base(args.run)
    check_source(source, reference, args.expected_policy_seed)
    manifest = args.out / "cache_manifest.json"
    contract = dict(source=source, reference_cache_sha256=cache_sha, runner_sha256=sha256(Path(__file__)))
    with lock_output(manifest):
        if manifest.is_file():
            existing = read(manifest)
            if existing["status"] != "completed" or existing["contract"] != contract:
                raise ValueError("Existing Tree feature cache uses different inputs")
            for split in ("train", "valid"):
                load_cache(manifest, split)
            return
        reuse = source == reference
        if not reuse:
            policy, windows, loaded = load_square(args.run, args.device, dataset)
            if loaded != source:
                raise ValueError("Loaded policy differs from the verified Tree checkpoint")
        keys = (*POSE_DATA, "valid", *(f"h{depth}" for depth in DEPTHS))
        shards = {}
        for split, count in (("train", 512), ("valid", 160)):
            saved = load_cache(cache, split)
            if len(saved["demo"]) != count or not saved["valid"].all():
                raise ValueError("Expected the fixed, unpadded Square pose bank")
            data = saved if reuse else extract_matched(policy, windows, saved, split)
            shard = args.out / f"{split}.npz"
            save_trace(shard, {key: data[key] for key in keys})
            shards[split] = dict(path=shard.name, sha256=sha256(shard), count=count)
        freeze_json(manifest, dict(status="completed", contract=contract, shards=shards))


def fit(args, plan, reference_cache, reference_sha):
    cache = args.cache or reference_cache
    cache_sha = sha256(cache)
    manifest = read(cache)
    reference = read(reference_cache)["contract"]["source"]
    source = manifest["contract"]["source"]
    check_source(source, reference, args.expected_policy_seed)
    if (manifest["status"] != "completed" or (cache_sha != reference_sha
            and manifest["contract"].get("reference_cache_sha256") != reference_sha)):
        raise ValueError("Tree feature cache differs from the frozen Square pose bank")
    report = args.out / "tree_multilayer_pose.json"
    weights = args.out / "multilayer.pt"
    forecasts = args.out / "forecasts.npz"
    contract = dict(source=source["k34"], expected_policy_seed=args.expected_policy_seed,
                    plan_sha256=sha256(args.plan), bank_sha256=reference_sha, cache_sha256=cache_sha,
                    seed=plan["seed"], updates=plan["probe_updates"], device=args.device,
                    time_grid="uniform_leaf_endpoints", runner_sha256=sha256(Path(__file__)))
    with lock_output(report):
        if report.is_file():
            previous = read(report)
            if (previous["status"] != "completed" or previous["contract"] != contract
                    or previous["model"]["sha256"] != sha256(weights) or previous["forecasts_sha256"] != sha256(forecasts)):
                raise ValueError("Existing Tree Multilayer result differs from its contract")
            return
        train, valid = (load_cache(cache, split) for split in ("train", "valid"))
        if (len(train["demo"]), len(valid["demo"])) != (512, 160) or any(not data["valid"].all() for data in (train, valid)):
            raise ValueError("Expected the full, unpadded Square pose bank")
        if cache_sha != reference_sha:
            for split, data in (("train", train), ("valid", valid)):
                check_window_identity(data, load_cache(reference_cache, split), f"{cache} {split}")
        freeze_json(args.out / "fit_plan.json", contract)
        model, history = fit_probe(train, valid, steps=plan["probe_updates"], device=args.device,
                                   seed=plan["seed"], nested=False, pose_model=TreeMultilayerPose)
        torch.save({name: value.detach().cpu() for name, value in model.state_dict().items()}, weights)
        position, rotation, errors = predictions(model, valid, args.device, nested=False)
        forecast = {key: valid[key] for key in POSE_DATA}
        forecast.update(multilayer_position=position, multilayer_rotation=rotation, multilayer_errors=errors)
        save_trace(forecasts, forecast)
        macs = QUERIES * sum(layer.in_features * layer.out_features
                             for head in model.heads for layer in head if isinstance(layer, nn.Linear))
        details = dict(weights=weights.name, sha256=sha256(weights), metrics=history,
                       parameters=sum(p.numel() for p in model.parameters()), linear_macs_per_plan=macs)
        freeze_json(report, dict(status="completed", contract=contract, model=details, forecasts_sha256=sha256(forecasts)))


def check_flat_cache(path, contract, reference_sha, reference_windows):
    if sha256(path) != contract["cache_sha256"]:
        raise ValueError(f"{path}: feature cache differs from the Native Flat fit")
    cache = read(path)
    if (cache["status"] != "completed" or cache["source"] != contract["source"]
            or cache["reference_cache_sha256"] != reference_sha
            or cache.get("expected_policy_seed", cache["source"]["seed"]) != contract["expected_policy_seed"]):
        raise ValueError(f"{path}: Native Flat was not fit on the registered pose bank and policy seed")
    for split, reference in reference_windows.items():
        check_window_identity(load_cache(path, split), reference, f"{path} {split}")


def forecast_bank(reports, plan_sha, reference_sha, reference_windows, *, flat_caches=None):
    result = {}
    tree = flat_caches is None
    architecture = "k34_parents_attn24_exits" if tree else "k34_flat_attn24_exits"
    for i, path in enumerate(reports):
        report = read(path)
        contract = report["contract"]
        seed = contract["expected_policy_seed"]
        forecast = path.parent / "forecasts.npz"
        if (report["status"] != "completed" or contract["plan_sha256"] != plan_sha
                or contract["source"]["seed"] != seed or contract["source"]["mode"] != architecture or seed in result
                or report["forecasts_sha256"] != sha256(forecast)):
            raise ValueError(f"Invalid pose fit or duplicate policy seed: {path}")
        if tree and (contract["bank_sha256"] != reference_sha or contract["time_grid"] != "uniform_leaf_endpoints"):
            raise ValueError(f"Unmatched Tree time grid or reference bank: {path}")
        if not tree:
            check_flat_cache(flat_caches[i], contract, reference_sha, reference_windows)
        model = report["model"] if tree else report["models"]["multilayer"]
        with np.load(forecast, allow_pickle=False) as data:
            check_window_identity(data, reference_windows["valid"], str(forecast))
            errors = data["multilayer_errors"]
        budget = (model["parameters"], model["linear_macs_per_plan"], contract["updates"], contract["seed"])
        result[seed] = (errors, budget, sha256(path))
    if set(result) != {101, 102}:
        raise ValueError("The paired comparison requires seeds 101 and 102")
    return result


def paired_multilayer(tree, flat, demos, *, draws=20_000):
    if tree.shape != flat.shape or tree.shape != (2, len(demos), HORIZON, 2):
        raise ValueError("Multilayer predictions must use matching seeds, windows and state times")
    groups = [np.flatnonzero(demos == demo) for demo in np.unique(demos)]
    if len(groups) != 20 or not np.isfinite(tree).all() or not np.isfinite(flat).all():
        raise ValueError("Expected finite errors for the 20 held-out demonstrations")
    samples = [np.concatenate([groups[i] for i in draw])
               for draw in np.random.default_rng(42).integers(len(groups), size=(draws, len(groups)))]
    result = {}
    for label, horizon in (("first8", 8), ("full", HORIZON)):
        a, b = tree[:, :, :horizon], flat[:, :, :horizon]
        tree_p50, flat_p50 = (np.median(x, axis=(1, 2)) for x in (a, b))
        delta = tree_p50 - flat_p50
        bootstrap = []
        for selected in samples:
            difference = np.median(a[:, selected], axis=(1, 2)) - np.median(b[:, selected], axis=(1, 2))
            bootstrap.append(difference.mean(axis=0))
        result[label] = dict(tree_p50_by_seed=tree_p50.tolist(), flat_p50_by_seed=flat_p50.tolist(),
                             delta_by_seed=delta.tolist(), mean_delta=delta.mean(axis=0).tolist(),
                             ci95=np.percentile(bootstrap, (2.5, 97.5), axis=0).tolist())
    return result


def compare(args, reference_cache, reference_sha):
    plan_sha = sha256(args.plan)
    reference_windows = {}
    for split in ("train", "valid"):
        data = load_cache(reference_cache, split)
        reference_windows[split] = {key: data[key] for key in POSE_DATA}
    flat_caches = args.flat_cache or [path.parent.parent / "features" / "cache_manifest.json" for path in args.flat_fit]
    tree = forecast_bank(args.tree_fit, plan_sha, reference_sha, reference_windows)
    flat = forecast_bank(args.flat_fit, plan_sha, reference_sha, reference_windows, flat_caches=flat_caches)
    for seed in (101, 102):
        if tree[seed][1] != flat[seed][1]:
            raise ValueError(f"Seed {seed} uses different readout or training budgets")
    demos = reference_windows["valid"]["demo"]
    if len(demos) != 160:
        raise ValueError("Expected 160 matched validation windows")
    a, b = (np.stack([bank[seed][0] for seed in (101, 102)]) for bank in (tree, flat))
    results = paired_multilayer(a, b, demos)
    with lock_output(args.out):
        freeze_json(args.out, dict(status="completed", plan_sha256=plan_sha, bank_sha256=reference_sha, seeds=[101, 102],
                                   contrast="Tree Multilayer minus Native Flat Multilayer", units=["mm", "degrees"],
                                   bootstrap=dict(draws=20_000, seed=42, paired_unit="demonstration", shared_across_seeds=True),
                                   fits_sha256={str(seed): {"tree": tree[seed][2], "flat": flat[seed][2]}
                                                for seed in (101, 102)}, results=results))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("extract", "fit", "compare"))
    parser.add_argument("--plan", type=Path, required=True)
    parser.add_argument("--expected-policy-seed", type=int, choices=(101, 102))
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--run", type=Path)
    parser.add_argument("--cache", type=Path)
    parser.add_argument("--tree-fit", type=Path, nargs=2)
    parser.add_argument("--flat-fit", type=Path, nargs=2)
    parser.add_argument("--flat-cache", type=Path, nargs=2,
                        help="Feature manifests in --flat-fit order (defaults to the sibling features directories)")
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    if args.stage in ("extract", "fit") and args.expected_policy_seed is None:
        parser.error("extract and fit require --expected-policy-seed")
    if args.stage == "extract" and (args.run is None or args.cache is not None):
        parser.error("extract requires --run")
    if args.stage == "fit" and args.run is not None:
        parser.error("fit uses --cache or the plan's own X07 cache")
    if args.stage == "compare" and (args.tree_fit is None or args.flat_fit is None):
        parser.error("compare requires two --tree-fit and two --flat-fit reports")
    plan = read(args.plan)
    if plan["probe_updates"] != 2000:
        raise ValueError("Use the registered 2,000-update pose-head budget")
    cache_sha = check_stages(args.plan.parent, sha256(args.plan), "X07")["X07"]
    cache = args.plan.parent / "X07" / "cache_manifest.json"
    if args.stage == "extract":
        extract(args, plan, cache, cache_sha)
    elif args.stage == "fit":
        fit(args, plan, cache, cache_sha)
    else:
        compare(args, cache, cache_sha)


if __name__ == "__main__":
    main()
