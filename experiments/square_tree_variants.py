"""Explicit parent-feature and temporal-geometry controls for the Square tree."""
from contextlib import contextmanager
from pathlib import Path

import torch

from robomimic_can_replay import sha256


GEOMETRY_HEADS = ("dur", "split1", "split2")


def contract(parent_feature, temporal_geometry):
    if parent_feature not in ("own", "level_mean") or temporal_geometry not in ("learned", "uniform"):
        raise ValueError("Invalid Square tree variant")
    return dict(parent_feature=parent_feature, temporal_geometry=temporal_geometry, variant_sha256=sha256(Path(__file__)))


def recorded_variant(record):
    fields = ("parent_feature", "temporal_geometry", "variant_sha256")
    saved = {key: record[key] for key in fields if key in record}
    if saved and (set(saved) != set(fields) or saved != contract(saved["parent_feature"], saved["temporal_geometry"])):
        raise ValueError("Invalid or changed Square tree variant implementation")
    return saved


def parent_input(h, mode):
    if mode == "own":
        return h
    if mode == "level_mean":
        return h.float().mean(1, keepdim=True).to(h.dtype).expand_as(h)
    raise ValueError(mode)


def configure(model, variant):
    """Set the same variant for single exits, joint forward and the K-26 source path."""
    if variant and (not model.hierarchical or model.mode != "parents_attn24"):
        raise ValueError("Mechanism controls require the routed Square tree")
    saved = getattr(model, "_tree_variant_restore", None)
    if saved is not None:
        ops, heads, hooks = saved
        model.T = ops
        for head, forward, enabled in heads:
            head.forward = forward
            for param, original in zip(head.parameters(), enabled, strict=True):
                param.requires_grad_(original)
        for hook in hooks:
            hook.remove()
    model.tree_variant = dict(variant)
    model._tree_variant_restore = None
    if not variant:
        return
    ops, heads, hooks = model.T, [], []
    if variant["temporal_geometry"] == "uniform":
        model.T = dict(ops, root=lambda logits, fixed=False: ops["root"](logits, True),
                       split=lambda iv, logits, fixed=False: ops["split"](iv, logits, True))
        for name in GEOMETRY_HEADS:
            head = getattr(model, name)
            heads.append((head, head.forward, [p.requires_grad for p in head.parameters()]))
            head.requires_grad_(False)
            head.forward = lambda value: value.new_zeros(value.shape[:-1])
    if variant["parent_feature"] == "level_mean":
        for expand in (model.exp1, model.exp2):
            hooks.append(expand.register_forward_pre_hook(lambda _, args: (parent_input(args[0], "level_mean"), args[1])))
    model._tree_variant_restore = ops, heads, hooks


def frozen_geometry(model):
    if getattr(model, "tree_variant", {}).get("temporal_geometry") != "uniform":
        return ()
    return tuple(name for name, _ in model.named_parameters() if name.split(".", 1)[0] in GEOMETRY_HEADS)


@contextmanager
def feature_diagnostics(model):
    """Capture per-level RMS without adding work to training or timing."""
    result, hooks = {}, []

    def rms(x):
        return float(x.detach().float().square().mean().sqrt())

    for level, expand in enumerate((model.exp1, model.exp2), 1):
        row = result.setdefault(str(level), {})

        def before(_, args, row=row):
            row["parent_rms"] = rms(args[0])
            row["mean_parent_rms"] = rms(parent_input(args[0], "level_mean"))

        def position(_, args, output, row=row):
            row["position_rms"] = rms(output)

        def child(_, args, output, row=row):
            row["child_rms"] = rms(output)

        hooks.extend((expand.register_forward_pre_hook(before, prepend=True), expand.W.register_forward_hook(position),
                      expand.register_forward_hook(child)))
    try:
        yield result
    finally:
        for hook in hooks:
            hook.remove()
