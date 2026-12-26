"""Intervene on parent features while replaying unperturbed geometry and visual maps."""
from contextlib import ExitStack, contextmanager
from unittest.mock import patch

import torch

import k26_attention
from square_prefix_pilot import blend_parents


ARMS = ("identity", "P10", "P01", "P11", "mean", "distance", "local", "custom")
ORDERS = (
    ((2, 3, 0, 1), (4, 5, 6, 7, 0, 1, 2, 3)),
    ((1, 2, 3, 0), (3, 4, 5, 6, 7, 0, 1, 2)),
)


@contextmanager
def record_visual_maps(model):
    original = model.router.forward
    maps = []

    def capture(ha, keys, values, valid, sizes, hierarchical, **options):
        updated, info = original(ha, keys, values, valid, sizes, hierarchical, **dict(options, keep_maps=True))
        maps.append(info["maps"]["P"])
        return updated, info

    with patch.object(model.router, "forward", capture):
        yield maps


@contextmanager
def replay_visual_maps(model, recorded):
    maps = iter(recorded)
    weighted_context = k26_attention.build(torch)["weighted_context"]

    def frozen(ha, keys, values, valid, sizes, hierarchical, **options):
        prob = next(maps).to(device=ha.device)
        with torch.autocast(ha.device.type, enabled=False):
            context = weighted_context(prob, values)
        update = model.router.gamma * model.router.Wo(context).to(ha.dtype)
        return ha + update, None

    with patch.object(model.router, "forward", frozen):
        yield
    if next(maps, None) is not None:
        raise RuntimeError("Frozen router did not replay all calls")


def contract(arm, permutation, order=None, *, flat=False, after_expand=False):
    if arm not in ARMS or (order is not None and arm != "custom"):
        raise ValueError("Select a registered intervention")
    if arm in ("distance", "local", "custom"):
        if arm == "distance":
            if not 0 <= permutation < 8:
                raise ValueError("Choose a cyclic shift between zero and seven parent slots")
            order = [(i + permutation) % 8 for i in range(8)]
        if arm == "local":
            order = [i ^ 1 for i in range(8)]
        if order is None or sorted(order) != list(range(8)):
            raise ValueError("Supply a permutation of all eight parent slots")
        offsets = [abs(i - j) for i, j in enumerate(order)]
        query_order = [2 * parent + side for parent in order for side in (0, 1)]
        after = flat or after_expand
        return dict(arm=arm, permutations=[None, None if after else list(order)],
                    flat_query_order=query_order if after else None, parent_order=list(order),
                    site="before_layer17" if after else "before_expand2",
                    mean_absolute_slot_distance=sum(offsets) / len(offsets),
                    mean_circular_slot_distance=sum(min(d, 8 - d) for d in offsets) / len(offsets),
                    moved_parent_slots=sum(d > 0 for d in offsets),
                    geometry="per_observation_baseline", visual_maps="per_observation_baseline")
    if flat or after_expand or not 0 <= permutation < len(ORDERS):
        raise ValueError("Select a registered Tree intervention")
    first, second = ORDERS[permutation]
    return dict(arm=arm, permutations=[
        list(first) if arm in ("P10", "P11") else None,
        list(second) if arm in ("P01", "P11") else None,
    ], geometry="per_observation_baseline", visual_maps="per_observation_baseline")


def install(model, arm, permutation, order=None, *, after_expand=False):
    flat = model.mode in ("flat_attn24", "progressive_flat_attn24")
    variant = getattr(model, "tree_variant", {})
    temporal_probe = arm in ("distance", "local", "custom")
    geometry = variant.get("temporal_geometry", "learned")
    if (model.router_mode != "on" or (not flat and (
            not model.hierarchical or getattr(model, "prefix_pilot", {})
            or variant.get("parent_feature", "own") != "own"
            or (geometry != "learned" and not (temporal_probe and geometry == "uniform"))))):
        raise ValueError("Use an unmodified S00 or a routed Flat control")
    plan = contract(arm, permutation, order, flat=flat, after_expand=after_expand)
    query_order = plan.get("flat_query_order")
    identity = arm == "identity" or (arm in ("distance", "local", "custom") and plan["moved_parent_slots"] == 0)
    forward = model.forward

    def intervened(*args, **kwargs):
        if kwargs.get("all_exits") or kwargs.get("exit_depth", model.exit_depth) != 24:
            raise ValueError("Parent permutation is registered for L24")
        snapshots = {"root": [], "split": []}
        ops = model.T

        def capture_geometry(key):
            def capture(*values, **options):
                out = ops[key](*values, **options)
                snapshots[key].append(out)
                return out
            return capture

        with patch.object(model, "T", {**ops, **{key: capture_geometry(key) for key in snapshots}}):
            with record_visual_maps(model) as maps:
                baseline = forward(*args, **kwargs)

        with ExitStack() as stack:
            frozen_ops = {**ops, **{key: (lambda *a, key=key, **kw: snapshots[key].pop(0))
                                     for key in snapshots}}
            stack.enter_context(patch.object(model, "T", frozen_ops))
            stack.enter_context(replay_visual_maps(model, maps))
            if query_order is not None:
                layer = model._layer

                def permute_final_block(index, text, actions, *args):
                    if index == 16:
                        last = actions[:, -16:][:, query_order]
                        actions = torch.cat((actions[:, :-16], last), dim=1)
                    return layer(index, text, actions, *args)

                stack.enter_context(patch.object(model, "_layer", permute_final_block))
            else:
                for expansion, order in zip((model.exp1, model.exp2), plan["permutations"], strict=True):
                    if arm == "mean":
                        hook = lambda module, a: (blend_parents(a[0], 0.), a[1])
                    elif order is not None:
                        hook = lambda module, a, order=order: (a[0][:, order], a[1])
                    else:
                        continue
                    stack.callback(expansion.register_forward_pre_hook(hook).remove)
            changed = forward(*args, **kwargs)

        if any(snapshots.values()):
            raise RuntimeError("Frozen geometry did not replay all calls")
        if identity and any(not torch.equal(baseline[key], changed[key])
                            for key in ("arm", "grip_logit", "leaves", "weights")):
            raise RuntimeError("Identity intervention changed the original prediction")
        return changed

    model.forward = intervened
    return plan
