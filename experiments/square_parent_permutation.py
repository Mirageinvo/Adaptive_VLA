"""Intervene on parent features while replaying unperturbed geometry and visual maps."""
from contextlib import ExitStack
from unittest.mock import patch

import torch

import k26_attention
from square_prefix_pilot import blend_parents


ARMS = ("identity", "P10", "P01", "P11", "mean")
ORDERS = (
    ((2, 3, 0, 1), (4, 5, 6, 7, 0, 1, 2, 3)),
    ((1, 2, 3, 0), (3, 4, 5, 6, 7, 0, 1, 2)),
)


def contract(arm, permutation):
    if arm not in ARMS or not 0 <= permutation < len(ORDERS):
        raise ValueError("Select a registered parent intervention")
    first, second = ORDERS[permutation]
    return dict(arm=arm, permutations=[
        list(first) if arm in ("P10", "P11") else None,
        list(second) if arm in ("P01", "P11") else None,
    ], geometry="per_observation_baseline", visual_maps="per_observation_baseline")


def install(model, arm, permutation):
    if (not model.hierarchical or model.router_mode != "on" or getattr(model, "prefix_pilot", {})
            or getattr(model, "tree_variant", {}).get("parent_feature", "own") != "own"
            or getattr(model, "tree_variant", {}).get("temporal_geometry", "learned") != "learned"):
        raise ValueError("Parent permutation requires an unmodified S00 K-34 model")
    plan = contract(arm, permutation)
    forward, router_forward = model.forward, model.router.forward
    weighted_context = k26_attention.build(torch)["weighted_context"]

    def intervened(*args, **kwargs):
        if kwargs.get("all_exits") or kwargs.get("exit_depth", model.exit_depth) != 24:
            raise ValueError("Parent permutation is registered for L24")
        snapshots = {"root": [], "split": []}
        maps = []
        ops = model.T

        def capture_geometry(key):
            def capture(*values, **options):
                out = ops[key](*values, **options)
                snapshots[key].append(out)
                return out
            return capture

        def capture_router(ha, keys, values, valid, sizes, hierarchical, **options):
            updated, info = router_forward(ha, keys, values, valid, sizes, hierarchical, keep_maps=True)
            maps.append(info["maps"]["P"])
            return updated, info

        with patch.object(model, "T", {**ops, **{key: capture_geometry(key) for key in snapshots}}):
            with patch.object(model.router, "forward", capture_router):
                baseline = forward(*args, **kwargs)

        def freeze_router(ha, keys, values, valid, sizes, hierarchical, **options):
            prob = maps.pop(0).to(device=ha.device)
            with torch.autocast(ha.device.type, enabled=False):
                context = weighted_context(prob, values)
            update = model.router.gamma * model.router.Wo(context).to(ha.dtype)
            return ha + update, None

        with ExitStack() as stack:
            frozen_ops = {**ops, **{key: (lambda *a, key=key, **kw: snapshots[key].pop(0))
                                     for key in snapshots}}
            stack.enter_context(patch.object(model, "T", frozen_ops))
            stack.enter_context(patch.object(model.router, "forward", freeze_router))
            for expansion, order in zip((model.exp1, model.exp2), plan["permutations"], strict=True):
                if arm == "mean":
                    hook = lambda module, a: (blend_parents(a[0], 0.), a[1])
                elif order is not None:
                    hook = lambda module, a, order=order: (a[0][:, order], a[1])
                else:
                    continue
                stack.callback(expansion.register_forward_pre_hook(hook).remove)
            changed = forward(*args, **kwargs)

        if maps or any(snapshots.values()):
            raise RuntimeError("Frozen router/geometry did not replay all calls")
        if arm == "identity" and any(not torch.equal(baseline[key], changed[key])
                                     for key in ("arm", "grip_logit", "leaves", "weights")):
            raise RuntimeError("Identity intervention changed the original prediction")
        return changed

    model.forward = intervened
    return plan
