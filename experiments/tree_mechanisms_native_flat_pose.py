"""Train Square pose controls on the original, ungrouped Flat queries."""
import argparse
from pathlib import Path
from time import monotonic

import numpy as np
import torch
from torch import nn

from robomimic_can_replay import lock_output, sha256
from robomimic_square_aa_trace import save_trace
from smolvla_prepare import read
from tree_ablation_manifest import freeze_json
from tree_mechanisms_cache import load_cache
from tree_mechanisms_k35_panel import check_stages
from tree_mechanisms_pose_controls import DEPTHS, extract_matched, load_flat, predictions
from tree_mechanisms_probes import HORIZON, SO3, fit_probe, interpolate_pose_landmarks


QUERIES = 16
POSE_DATA = ("demo", "start", "position", "rotation")


class NativeFlatPose(nn.Module):
    """Predict one independent future knot per Flat query and add the known start."""

    def __init__(self, widths, *, multilayer):
        super().__init__()
        self.depths = DEPTHS if multilayer else (24,)
        hidden = 128 if multilayer else 384
        sources = widths if multilayer else widths[-1:]
        self.heads = nn.ModuleList(nn.Sequential(nn.Linear(width + 13, hidden), nn.GELU(), nn.Linear(hidden, 6))
                                   for width in sources)

    def landmarks(self, batch):
        p0, r0 = batch["position"][:, 0], batch["rotation"][:, 0]
        fractions = torch.arange(1, QUERIES + 1, device=p0.device, dtype=p0.dtype) / QUERIES
        time = fractions[None, :, None].expand(len(p0), -1, -1)
        pose = torch.cat((p0, r0.flatten(1)), dim=-1)[:, None].expand(-1, QUERIES, -1)
        context = torch.cat((pose, time), dim=-1)
        offsets = []
        for depth, head in zip(self.depths, self.heads, strict=True):
            features = batch[f"h{depth}"]
            if features.shape[:2] != context.shape[:2] or features.ndim != 3:
                raise ValueError(f"Expected {QUERIES} ungrouped Flat queries at L{depth}")
            offsets.append(head(torch.cat((features, context), dim=-1)))
        delta = torch.stack(offsets).mean(dim=0)
        positions = p0[:, None] + .1 * delta[..., :3]
        rotations = r0[:, None] @ SO3["exp_so3"](delta[..., 3:])
        times = torch.cat((time.new_zeros((len(p0), 1)), time[..., 0] * HORIZON), dim=1)
        return times, torch.cat((p0[:, None], positions), dim=1), torch.cat((r0[:, None], rotations), dim=1)

    def forward(self, batch, *, nested=False):
        if nested:
            raise ValueError("Native Flat has no parent pose dependency")
        return interpolate_pose_landmarks(*self.landmarks(batch))


def extract(args, plan, reference_cache, reference_hash):
    reference = read(reference_cache)["contract"]["source"]
    policy, windows, source = load_flat(args.run, args.device, Path(plan["dataset"]), reference,
                                        expected_policy_seed=args.expected_policy_seed)
    manifest = args.out / "cache_manifest.json"
    with lock_output(manifest):
        if manifest.is_file():
            prior = read(manifest)
            if prior["source"] != source or prior["reference_cache_sha256"] != reference_hash:
                raise ValueError("The existing Native Flat cache uses different inputs")
            check_cached_seed(prior, args.expected_policy_seed)
            for split in ("train", "valid"):
                load_cache(manifest, split)
            return
        shards = {}
        for split, count in (("train", 512), ("valid", 160)):
            saved = load_cache(reference_cache, split)
            if len(saved["demo"]) != count or not saved["valid"].all():
                raise ValueError("Expected the fixed, unpadded 512+160-window Square pose bank")
            features = extract_matched(policy, windows, saved, split)
            keys = (*POSE_DATA, *(f"h{depth}" for depth in DEPTHS))
            shard = args.out / f"{split}.npz"
            save_trace(shard, {key: features[key] for key in keys})
            shards[split] = dict(path=shard.name, sha256=sha256(shard), count=count)
        freeze_json(manifest, dict(status="completed", source=source, reference_cache_sha256=reference_hash,
                                   expected_policy_seed=args.expected_policy_seed,
                                   runner_sha256=sha256(Path(__file__)), shards=shards))


def check_cached_seed(cache, expected):
    actual = cache["source"]["seed"]
    if actual != expected or cache.get("expected_policy_seed", actual) != expected:
        raise ValueError(f"Native Flat cache is not bound to policy seed {expected} (checkpoint seed {actual})")


def fit(args, plan, reference_hash):
    cache = read(args.cache)
    if cache["status"] != "completed" or cache["reference_cache_sha256"] != reference_hash:
        raise ValueError("Native Flat extraction does not match the reference window cache")
    check_cached_seed(cache, args.expected_policy_seed)
    train, valid = (load_cache(args.cache, split) for split in ("train", "valid"))
    if (len(train["demo"]), len(valid["demo"])) != (512, 160):
        raise ValueError("Expected the registered 512+160-window Square pose bank")

    result = args.out / "native_flat_pose.json"
    contract = dict(source=cache["source"], cache_sha256=sha256(args.cache), plan_sha256=sha256(args.plan),
                    expected_policy_seed=args.expected_policy_seed, seed=plan["seed"],
                    updates=plan["probe_updates"], runner_sha256=sha256(Path(__file__)), device=args.device)
    with lock_output(result):
        if result.exists():
            previous = read(result)
            if (previous["status"] != "completed" or previous["contract"] != contract
                    or sha256(args.out / "forecasts.npz") != previous["forecasts_sha256"]
                    or any(sha256(args.out / m["weights"]) != m["sha256"] for m in previous["models"].values())):
                raise ValueError("Existing Native Flat result differs from its contract")
            return
        freeze_json(args.out / "fit_plan.json", contract)
        forecast = {key: valid[key] for key in POSE_DATA}
        models = {}
        for name, multilayer in (("l24", False), ("multilayer", True)):
            started = monotonic()
            model, history = fit_probe(train, valid, steps=plan["probe_updates"], device=args.device,
                                       seed=plan["seed"], nested=False,
                                       pose_model=lambda widths: NativeFlatPose(widths, multilayer=multilayer))
            path = args.out / f"{name}.pt"
            torch.save({key: value.detach().cpu() for key, value in model.state_dict().items()}, path)
            macs = QUERIES * sum(layer.in_features * layer.out_features
                                 for head in model.heads for layer in head if isinstance(layer, nn.Linear))
            models[name] = dict(weights=path.name, sha256=sha256(path), metrics=history,
                                parameters=sum(p.numel() for p in model.parameters()), linear_macs_per_plan=macs,
                                fit_seconds=monotonic() - started)
            position, rotation, errors = predictions(model, valid, args.device, nested=False)
            forecast.update({f"{name}_position": position, f"{name}_rotation": rotation, f"{name}_errors": errors})
        forecast_path = args.out / "forecasts.npz"
        save_trace(forecast_path, forecast)
        freeze_json(result, dict(status="completed", contract=contract, models=models,
                                 forecasts_sha256=sha256(forecast_path)))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("extract", "fit"))
    parser.add_argument("--plan", required=True, type=Path)
    parser.add_argument("--out", required=True, type=Path)
    parser.add_argument("--device", required=True)
    parser.add_argument("--expected-policy-seed", type=int, required=True,
                        help="Flat checkpoint seed, separate from the pose-probe training seed")
    parser.add_argument("--run", type=Path)
    parser.add_argument("--cache", type=Path)
    args = parser.parse_args()
    if args.stage == "extract" and (args.run is None or args.cache is not None):
        parser.error("extract requires --run")
    if args.stage == "fit" and (args.cache is None or args.run is not None):
        parser.error("fit requires --cache")
    plan = read(args.plan)
    if plan["probe_updates"] != 2000:
        raise ValueError("Use the registered 2,000-update Square pose protocol")
    inputs = check_stages(args.plan.parent, sha256(args.plan), "X07")
    reference_cache = args.plan.parent / "X07" / "cache_manifest.json"
    if args.stage == "extract":
        extract(args, plan, reference_cache, inputs["X07"])
    else:
        fit(args, plan, inputs["X07"])


if __name__ == "__main__":
    main()
