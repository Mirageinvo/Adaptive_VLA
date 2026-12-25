"""Opt-in Square geometry, inheritance and objective for matched K-34 pilots."""
from pathlib import Path

import torch

from robomimic_can_replay import sha256
from square_tree_variants import GEOMETRY_HEADS


PREFIX50 = (0., 4., 8., 14., 20.)


def spec(prefix50=False, prefix_weight=None, visual_parent=None, parent_mix=None,
         learn_parent_mix=False, residual24=False, gated24=False):
    if prefix_weight is not None and not 0 < prefix_weight < 1:
        raise ValueError("Prefix weight must lie strictly between zero and one")
    if visual_parent is not None and not 0 <= visual_parent < 1:
        raise ValueError("Visual parent weight must be in [0, 1)")
    if parent_mix is not None and (len(parent_mix) != 2
                                   or not all(0 <= value <= 1 for value in parent_mix)):
        raise ValueError("Specify one parent weight in [0, 1] for each expansion")
    if learn_parent_mix and (parent_mix is None or not all(0 < value < 1 for value in parent_mix)):
        raise ValueError("Learned parent weights require two initial values in (0, 1)")
    if residual24 and gated24:
        raise ValueError("Select one L24 refinement")
    return dict(gated24=gated24, prefix50=prefix50, prefix_weight=prefix_weight, visual_parent=visual_parent,
                parent_mix=list(parent_mix) if parent_mix is not None else None,
                learn_parent_mix=learn_parent_mix, residual24=residual24,
                implementation_sha256=sha256(Path(__file__)))


def root_intervals(logits):
    bounds = logits.new_tensor(PREFIX50, dtype=torch.float32)
    return torch.stack((bounds[:-1], bounds[1:]), -1).expand(logits.shape[0], -1, -1)


def flat_intervals(ops, device):
    first = root_intervals(torch.zeros(1, 4, device=device))
    weights = ops["root_weights"](first)
    second, midpoint = ops["split"](first, weights.new_zeros(1, 4), True)
    weights = ops["split_weights"](weights, first, midpoint)
    third, midpoint = ops["split"](second, weights.new_zeros(1, 8), True)
    return third, ops["split_weights"](weights, second, midpoint)


def blend_parents(hidden, alpha):
    features = hidden.float()
    shared = features.mean(1, keepdim=True)
    return torch.lerp(shared, features, alpha).to(hidden.dtype)


def configure(model, pilot, *, initialize=False):
    if not pilot:
        return
    checked = spec(**{key: value for key, value in pilot.items() if key != "implementation_sha256"})
    if checked != pilot:
        raise ValueError("Square pilot implementation or configuration changed")
    if getattr(model, "prefix_pilot", None):
        raise ValueError("Configure the Square pilot on a newly loaded model")
    if not model.hierarchical and (pilot["parent_mix"] is not None
                                   or pilot["visual_parent"] is not None or pilot["residual24"] or pilot["gated24"]):
        raise ValueError("Parent mixing, visual inheritance and residual L24 require Tree")
    model.prefix_pilot = pilot
    if pilot["prefix50"] and model.hierarchical:
        ops = model.T
        model.T = dict(ops, root=lambda logits, fixed=False: root_intervals(logits),
                       split=lambda intervals, logits, fixed=False: ops["split"](intervals, logits, True))
        for name in GEOMETRY_HEADS:
            getattr(model, name).requires_grad_(False)
    if pilot["visual_parent"] is not None:
        model.router.eps = 1. - pilot["visual_parent"]
    if pilot["parent_mix"] is not None:
        if model.tree_variant.get("parent_feature", "own") != "own":
            raise ValueError("Use own as the base variant for parent mixing")
        if pilot["learn_parent_mix"]:
            logits = torch.logit(model.q0.new_tensor(pilot["parent_mix"], dtype=torch.float32))
            model.register_parameter("pilot_parent_logits", torch.nn.Parameter(logits))

        def before_expand(_, args, *, level):
            alpha = (model.pilot_parent_logits[level].sigmoid() if pilot["learn_parent_mix"]
                     else pilot["parent_mix"][level])
            return blend_parents(args[0], alpha), args[1]

        for level, expand in enumerate((model.exp1, model.exp2)):
            expand.register_forward_pre_hook(lambda m, a, level=level: before_expand(m, a, level=level))
    if pilot["gated24"]:
        gate = torch.logit(model.q0.new_tensor(.95, dtype=torch.float32))
        model.register_parameter("pilot_l24_gate", torch.nn.Parameter(gate))
    if pilot["residual24"] and initialize:
        with torch.no_grad():
            final = model.readout.mlp[-1]
            final.weight[:6].zero_()
            final.bias[:6].zero_()


def residual_arm(base, raw, low, high):
    half_range = (high - low) / 2
    delta = .2 * half_range * torch.tanh(raw / half_range)
    return (base.detach() + delta).clamp(min=low, max=high)


def segment_losses(loss_function, prediction, target, valid, execute):
    prefix = valid & (torch.arange(valid.shape[1], device=valid.device) < execute)
    tail = valid & ~prefix
    has_prefix, has_tail = prefix.any(1), tail.any(1)
    # The base objective requires a nonempty valid mask for every row.
    front = loss_function(prediction, target, torch.where(has_prefix[:, None], prefix, valid))
    back = loss_function(prediction, target, torch.where(has_tail[:, None], tail, valid))
    return front, back, has_prefix, has_tail


def weighted_loss(loss_function, prediction, target, valid, execute, weight):
    front, back, has_prefix, has_tail = segment_losses(loss_function, prediction, target, valid, execute)
    def combine(p, t, has_p, has_t):
        return torch.where(has_p & has_t, weight * p + (1 - weight) * t,
                           torch.where(has_p, p, torch.where(has_t, t, 0.)))

    grip_indices = (6,) if target.shape[-1] == 7 else (6, 13)
    grip_valid = valid & target[..., list(grip_indices)].ne(0).any(-1)
    prefix = torch.arange(valid.shape[1], device=valid.device) < execute
    l1 = combine(front[1], back[1], has_prefix, has_tail)
    bce = combine(front[2], back[2], (grip_valid & prefix).any(1), (grip_valid & ~prefix).any(1))
    return l1 + .1 * bce, l1, bce
