"""Fit a bounded D03-B residual on the frozen Square demonstration cache."""
import argparse
from pathlib import Path

import numpy as np
import torch
from torch import nn

from k28_control import KAPPA_FRAC
from robomimic_can_replay import sha256
from robomimic_square_pose_feedback import load_probes, osc_scale
from robomimic_measurements import linked_parent
from smolvla_prepare import read
from tree_ablation_manifest import freeze_json
from tree_mechanisms_cache import load_cache
from tree_mechanisms_probes import SO3, sample_batch


class FeedbackResidual(nn.Module):
    def __init__(self):
        super().__init__()
        self.head = nn.Sequential(nn.Linear(25, 128), nn.GELU(), nn.Linear(128, 128), nn.GELU(),
                                  nn.Linear(128, 6, bias=False))
        nn.init.zeros_(self.head[-1].weight)

    def forward(self, context, error):
        error = error.clamp(-10, 10)
        residual = self.head(torch.cat((context, error), dim=-1))
        baseline = self.head(torch.cat((context, torch.zeros_like(error)), dim=-1))
        return KAPPA_FRAC * (residual - baseline).tanh()


@torch.no_grad()
def training_examples(model, data, scale, device, nested):
    # The first command is unchanged in D03-A. Labels for commands 2..8 are recorded demonstration actions.
    batch = sample_batch(data, slice(None), device)
    pos, rot = model(batch, nested=nested)
    ref_pos, ref_rot = pos[:, :7], rot[:, :7]
    actual_pos, actual_rot = batch["position"][:, 1:8], batch["rotation"][:, 1:8]
    error = torch.cat((ref_pos - actual_pos, SO3["rot_err"](ref_rot, actual_rot)), dim=-1) / scale
    base = batch["dense_arm"][:, 1:8]
    phase = torch.arange(1, 8, device=base.device, dtype=base.dtype)[None, :, None] / 8
    ref_delta = ref_pos - batch["position"][:, :1]
    relative_rot = ref_rot @ batch["rotation"][:, :1].transpose(-1, -2)
    context = torch.cat((base, ref_delta, relative_rot.flatten(-2), phase.expand(len(base), -1, -1)), dim=-1)
    target = batch["actions"][:, 1:8, :6]
    valid = batch["valid"][:, 1:8].bool()
    if not valid.any() or not all(torch.isfinite(t).all() for t in (context, error, base, target)):
        raise ValueError("Invalid D03-B examples")
    return context[valid], error[valid], base[valid], target[valid]


def score(model, examples):
    ctx, err, base, target = examples
    delta = model(ctx, err)
    loss = ((base + delta).clamp(-1, 1) - target).abs().mean()
    return loss, delta


def fit(train, valid, seed, updates):
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    model = FeedbackResidual().to(train[0].device)
    opt = torch.optim.AdamW(model.parameters(), lr=3e-4)
    for _ in range(updates):
        indices = rng.integers(len(train[0]), size=128)
        opt.zero_grad(set_to_none=True)
        loss, delta = score(model, tuple(t[indices] for t in train))
        objective = loss + 0.01 * (delta / KAPPA_FRAC).square().mean()
        objective.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1, error_if_nonfinite=True)
        opt.step()
    with torch.no_grad():
        loss, delta = score(model, valid)
        baseline = (valid[2] - valid[3]).abs().mean()
    return model, dict(base_mae=float(baseline), corrected_mae=float(loss),
                       mean_abs_correction=float(delta.abs().mean()))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("plan", "run", "out"):
        parser.add_argument(f"--{name}", type=Path, required=True)
    parser.add_argument("--device", required=True)
    args = parser.parse_args()
    plan = read(args.plan)
    probes, checkpoint, probe_hash = load_probes(args.plan, args.run, args.device)
    k34 = args.run / "train.json"
    k26, source = linked_parent(k34, read(k34), "source", "source")
    _, bar = linked_parent(k26, source, "base_run", "base")
    scale = torch.as_tensor(osc_scale(bar), device=args.device)
    cache = args.plan.parent / "X07" / "cache_manifest.json"
    data = {split: load_cache(cache, split) for split in ("train", "valid")}
    if set(data["train"]["demo"]) & set(data["valid"]["demo"]):
        raise ValueError("D03-B training and validation demonstrations overlap")
    args.out.mkdir(parents=True, exist_ok=False)
    models = {}
    for arm, probe in probes.items():
        train, valid = (training_examples(probe, data[s], scale, args.device, nested=arm == "nested")
                        for s in ("train", "valid"))
        model, metrics = fit(train, valid, plan["seed"], plan["probe_updates"])
        weights = args.out / f"{arm}.pt"
        torch.save({name: p.detach().cpu() for name, p in model.state_dict().items()}, weights)
        models[arm] = dict(weights=weights.name, sha256=sha256(weights), metrics=metrics)
    freeze_json(args.out / "feedback_fit.json", dict(
        status="completed", scope="offline imitation on nominal recorded states", checkpoint=checkpoint,
        plan_sha256=sha256(args.plan), probe_sha256=probe_hash, cache_sha256=sha256(cache),
        runner_sha256=sha256(Path(__file__)), updates=plan["probe_updates"], scale=scale.tolist(), models=models))


if __name__ == "__main__":
    main()
