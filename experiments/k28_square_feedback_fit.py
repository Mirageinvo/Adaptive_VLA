"""Fit a bounded D03-B residual on the frozen Square demonstration cache."""
import argparse
from pathlib import Path

import numpy as np
import torch
from torch import nn

from k28_control import KAPPA_FRAC
from robomimic_can_replay import sha256
from robomimic_measurements import linked_parent
from smolvla_prepare import read
from robomimic_actions import simulator_actions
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


def feedback_features(base, reference, measured, initial, phase, scale):
    """Inputs shared by offline fitting and the CPU in-chunk controller, at state j."""
    ref_pos, ref_rot = reference
    pos, rot = measured
    p0, r0 = initial
    error = torch.cat((ref_pos - pos, SO3["rot_err"](ref_rot, rot)), dim=-1) / scale
    relative_rot = ref_rot @ r0.transpose(-1, -2)
    context = torch.cat((base, ref_pos - p0, relative_rot.flatten(-2), phase), dim=-1)
    return context, error


@torch.inference_mode()
def learned_action(model, action, reference, measured, initial, j, scale):
    if not 1 <= j < 8:
        raise ValueError("The learned correction is for commands 2 through 8 only")

    def as_pose(pair):
        return tuple(torch.as_tensor(x, dtype=torch.float32).unsqueeze(0) for x in pair)

    base = torch.as_tensor(action[:6], dtype=torch.float32).reshape(1, 6)
    ctx, err = feedback_features(base, as_pose(reference), as_pose(measured), as_pose(initial),
                                 base.new_tensor([[j / 8]]), base.new_tensor(scale))
    delta = model(ctx, err)[0].numpy()
    if not np.isfinite(delta).all() or (np.abs(delta) > KAPPA_FRAC + 1e-7).any():
        raise ValueError("Invalid D03-B correction")
    result = action.copy()
    result[:6] += delta
    return simulator_actions(result), int((np.abs(delta) >= KAPPA_FRAC).sum())


@torch.no_grad()
def training_examples(model, data, scale, device, nested):
    # The first command is unchanged in D03-A. Labels for commands 2..8 are recorded demonstration actions.
    batch = sample_batch(data, slice(None), device)
    pos, rot = model(batch, nested=nested)
    ref_pos, ref_rot = pos[:, :7], rot[:, :7]
    actual_pos, actual_rot = batch["position"][:, 1:8], batch["rotation"][:, 1:8]
    base = batch["dense_arm"][:, 1:8]
    phase = torch.arange(1, 8, device=base.device, dtype=base.dtype)[None, :, None] / 8
    context, error = feedback_features(base, (ref_pos, ref_rot), (actual_pos, actual_rot),
                                       (batch["position"][:, :1], batch["rotation"][:, :1]),
                                       phase.expand(len(base), -1, -1), scale)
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


@torch.no_grad()
def evaluate(model, examples):
    loss, delta = score(model, examples)
    baseline = (examples[2] - examples[3]).abs().mean()
    return dict(base_mae=float(baseline), corrected_mae=float(loss), mean_abs_correction=float(delta.abs().mean()))


def fit(train, valid, seed, updates, *, paired=False):
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    model = FeedbackResidual().to(train[0].device)
    opt = torch.optim.AdamW(model.parameters(), lr=3e-4)
    for _ in range(updates):
        if paired:
            # Two versions of each of 64 examples, with the same total batch and update budget.
            sample = rng.integers(len(train[0]) // 2, size=64)
            indices = np.concatenate([sample, sample + len(train[0]) // 2])
        else:
            indices = rng.integers(len(train[0]), size=128)
        opt.zero_grad(set_to_none=True)
        loss, delta = score(model, tuple(t[indices] for t in train))
        objective = loss + 0.01 * (delta / KAPPA_FRAC).square().mean()
        objective.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1, error_if_nonfinite=True)
        opt.step()
    return model, evaluate(model, valid)


def combine(direct, nested):
    for i in (2, 3):
        if not torch.equal(direct[i], nested[i]):
            raise ValueError("D03-B needs the same uncorrected commands and targets")
    return tuple(torch.cat((a, b), dim=0) for a, b in zip(direct, nested, strict=True))


def load_shared(path, plan, checkpoint, probe_hash, scale):
    report = read(path)
    if (report["status"] != "completed" or report.get("mode") != "shared"
            or report["checkpoint"] != checkpoint or report["probe_sha256"] != probe_hash
            or report["plan_sha256"] != sha256(plan)
            or report["cache_sha256"] != sha256(plan.parent / "X07" / "cache_manifest.json")
            or report["runner_sha256"] != sha256(Path(__file__))
            or report["updates"] != read(plan)["probe_updates"] or report["scale"] != scale.tolist()
            or report["clip"] != KAPPA_FRAC):
        raise ValueError("Shared D03-B training contract does not match the selected D02 run")
    record = report["models"]["shared"]
    weights = path.parent / record["weights"]
    if sha256(weights) != record["sha256"]:
        raise ValueError("D03-B weights changed")
    model = FeedbackResidual()
    model.load_state_dict(torch.load(weights, map_location="cpu", weights_only=True), strict=True)
    if not all(torch.isfinite(p).all() for p in model.parameters()):
        raise ValueError("Nonfinite D03-B weights")
    return model.eval()


def main():
    from robomimic_square_pose_feedback import load_probes, osc_scale

    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("plan", "run", "out"):
        parser.add_argument(f"--{name}", type=Path, required=True)
    parser.add_argument("--device", required=True)
    parser.add_argument("--shared", action="store_true", help="Fit one controller on balanced Direct/Nested pairs")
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
    samples = {arm: tuple(training_examples(probe, data[split], scale, args.device, nested=arm == "nested")
                          for split in ("train", "valid")) for arm, probe in probes.items()}
    runs = samples
    if args.shared:
        runs = {"shared": tuple(combine(samples["direct"][i], samples["nested"][i]) for i in (0, 1))}
    for arm, (train, valid) in runs.items():
        model, metrics = fit(train, valid, plan["seed"], plan["probe_updates"], paired=args.shared)
        if args.shared:
            metrics["by_probe"] = {k: evaluate(model, v[1]) for k, v in samples.items()}
        weights = args.out / f"{arm}.pt"
        torch.save({name: p.detach().cpu() for name, p in model.state_dict().items()}, weights)
        models[arm] = dict(weights=weights.name, sha256=sha256(weights), metrics=metrics)
    freeze_json(args.out / "feedback_fit.json", dict(
        mode="shared" if args.shared else "separate", clip=KAPPA_FRAC,
        status="completed", scope="offline imitation on nominal recorded states", checkpoint=checkpoint,
        plan_sha256=sha256(args.plan), probe_sha256=probe_hash, cache_sha256=sha256(cache),
        runner_sha256=sha256(Path(__file__)), updates=plan["probe_updates"], scale=scale.tolist(), models=models))


if __name__ == "__main__":
    main()
