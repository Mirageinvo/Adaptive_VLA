"""Square inputs and signed K-34 sources for the new tree mechanism studies."""
from pathlib import Path
from time import perf_counter
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
import torch

import k21_model
import k35_model
import k35_topology
from robomimic_measurements import checkpoint, freeze_arm, linked_parent, read
from robomimic_square_tree import matched_windows, window_inputs
from robomimic_square_tree_exits import POSITION_OFFSET, load_trained
from square_tree_variants import recorded_variant
from tree_ablation_square import require_tree


def square_base(run):
    manifest = run / "train.json"
    m = read(manifest)
    src_path, source = linked_parent(manifest, m, "source", "source")
    base_path, bar = linked_parent(src_path, source, "base_run", "base")
    entry = freeze_arm(manifest, 24)
    require_tree(entry["policy"], source["mode"])
    k26, bar_pin = checkpoint(src_path, source), checkpoint(base_path, bar)
    contract = entry["policy"]
    if (entry["task"] != "square" or entry["seed"] not in (101, 102) or k26["seed"] != entry["seed"]
            or (bar_pin["step"], k26["step"], entry["step"]) != (16000, 16000, 4500)
            or (m["warm_updates"], m["main_updates"], m["accumulation"]) != (500, 4000, 4)
            or contract["execute"] != 8 or contract["plan_horizon"] != 20 or contract["temporal_ensemble"]
            or any(x.get("include_tail_windows", False) for x in (m, source, bar))
            or source["window_counts"] != {"train": 23745, "valid": 2609}
            or m.get("split_regularization", {}).get("mode", "none") != "none" or m.get("control_of")):
        raise ValueError("Expected the registered joint Square K-34 baseline chain")
    for meta in (source, m):
        variant = recorded_variant(meta)
        if variant and (variant["parent_feature"], variant["temporal_geometry"]) != ("own", "learned"):
            raise ValueError("Side studies start from a learned, unmodified baseline")
    return dict(k34=entry, k26=k26, bar=bar_pin, dataset_sha256=m["dataset_sha256"],
                window_counts=source["window_counts"], env_metadata=bar["env_metadata"],
                state_center=bar["state_center"], state_scale=bar["state_scale"], episode_splits=bar["episode_splits"])


def load_square(run, device, dataset):
    provenance = square_base(run)
    policy, parent, _ = load_trained(SimpleNamespace(run=run, device=device, profile="v100"))
    windows, counts = matched_windows(parent, dataset)
    if counts != provenance["window_counts"]:
        raise ValueError("Square window counts differ from the signed source")
    return policy, windows, provenance


def compact_from_square(model):
    if model.mode != "parents_attn24" or not model.exits_attached:
        raise ValueError("K-35 requires the routed K-34 with all three heads")
    tensors = model.readout.L, model.readout.U, model.state_mean, model.state_std
    bounds = [p.detach().cpu().numpy() for p in tensors]
    flags = {name: p.requires_grad for name, p in model.named_parameters()}
    compact = k35_model.build(torch)["make"](model.bar, *bounds, lora=False, backend=model.backend,
                                             checkpoint=model.checkpoint).to(model.readout.L.device)
    compact.attach_exits()
    compact.load_state_dict(model.state_dict(), strict=True)
    for name, p in compact.named_parameters():
        p.requires_grad_(flags[name])
    return compact.eval()


def masked_reference(model, batch, offset, state, cut):
    """Pad each attention layer to the dense width with invisible dummy action keys."""
    from torch.nn.functional import pad

    compact_layer = model._layer

    def dense_width(layer, hv, ha, mask, cos, sin):
        width = (4, 12, 28)[layer // 8]
        missing = width - ha.shape[1]
        if not missing:
            return compact_layer(layer, hv, ha, mask, cos, sin)
        action = pad(ha, (0, 0, 0, missing))
        # Existing queries never see the dummy keys. Dummy queries are discarded.
        attention = pad(mask, (0, missing, 0, missing), value=-1e9)
        cos = pad(cos, (0, 0, 0, missing), value=1)
        sin = pad(sin, (0, 0, 0, missing), value=0)
        hv, result = compact_layer(layer, hv, action, attention, cos, sin)
        return hv, result[:, :ha.shape[1]]

    with patch.object(model, "_layer", dense_width):
        return model(batch, offset, state, cuts=[cut])


def require_finite_plan(output, name):
    # A NaN grip logit and a negative logit both compare False against zero.
    for key in ("arm", "grip_logit", "y"):
        if not torch.isfinite(output[key]).all():
            raise FloatingPointError(f"A02 {name} produced nonfinite {key}")


@torch.inference_mode()
def route_parity(policy, windows, rows=16):
    compact = compact_from_square(policy.model)
    offsets = np.linspace(0, len(windows.splits["valid"]) - 1, rows, dtype=int)
    results, samples = [], []
    for ordinal, index in enumerate(offsets):
        batch, state, _ = window_inputs(policy, windows, "valid", index)
        state = k21_model.state11(state)
        with torch.autocast(policy.device.type, dtype=policy.dtype, enabled=policy.device.type == "cuda"):
            baseline = policy.model(batch, POSITION_OFFSET, state, exit_depth=24)
            dense = compact.source_forward(batch, POSITION_OFFSET, state)
            for key in ("arm", "grip_logit", "y"):
                torch.testing.assert_close(dense[key], baseline[key], rtol=0, atol=0)
            # 17 is coprime to 36. Vary the cut independently of window spacing.
            row = (17 * ordinal) % k35_topology.N_CUTS
            mixed = compact(batch, POSITION_OFFSET, state, cuts=[row])
            counters = compact.counters
            issues = k35_model.counters_problems(counters, decisions=0)
            if issues:
                raise ValueError(f"Unexpected compact execution: {issues}")
            padded = masked_reference(compact, batch, POSITION_OFFSET, state, row)
            alt = compact(batch, POSITION_OFFSET, state, cuts=[6 * (row // 6) + (row + 1) % 6])
        for name, output in (("baseline", baseline), ("dense", dense), ("mixed", mixed),
                             ("masked", padded), ("alternative", alt)):
            require_finite_plan(output, f"{name} window={index} cut={row}")
        for key in ("roots_n", "iv_root", "mids_n", "iv_mid"):
            torch.testing.assert_close(mixed["snap"][key], alt["snap"][key], rtol=0, atol=0)

        torch.testing.assert_close(mixed["w_sum"], torch.ones_like(mixed["w_sum"]), rtol=0, atol=1e-5)
        diff = (mixed["arm"].float() - padded["arm"].float()).abs()
        max_abs, rmse = float(diff.max()), float(diff.square().mean().sqrt())
        if max_abs > .002 or rmse > .0005 or not torch.equal(mixed["grip_logit"] > 0, padded["grip_logit"] > 0):
            raise ValueError(f"Compact route {row} differs from masked attention reference ({max_abs=}, {rmse=})")
        results.append(dict(window=list(windows.splits["valid"][index]), cut=row, counters=counters,
                            masked_reference=dict(max_abs=max_abs, rmse=rmse, grip_sign_match=True)))
        if policy.device.type == "cuda":
            calls = (
                ("dense_l24", lambda: policy.model(batch, POSITION_OFFSET, state, exit_depth=24)),
                ("compact_fixed_route", lambda: compact(batch, POSITION_OFFSET, state, cuts=[row])),
            )
            if ordinal % 2:
                calls = calls[::-1]
            times, measured = {}, {}
            with torch.autocast("cuda", dtype=policy.dtype):
                if ordinal == 0:
                    for _, forward in calls:
                        for _ in range(5):
                            forward()
                for name, forward in calls:
                    torch.cuda.synchronize(policy.device)
                    start = perf_counter()
                    measured[name] = forward()
                    torch.cuda.synchronize(policy.device)
                    times[name] = (perf_counter() - start) * 1e3
            for name in measured:
                require_finite_plan(measured[name], f"{name} window={index} cut={row}")
            del measured
            samples.append(dict(window=results[-1]["window"], cut=row, forward_ms=times))
    if not samples:
        return results, None
    summary = {
        name: dict(zip(("p50", "p95"), np.percentile([sample["forward_ms"][name] for sample in samples],
                                                     (50, 95)).tolist(), strict=True))
        for name in samples[0]["forward_ms"]
    }
    return results, dict(scope="synchronized model forward on prepared inputs, fixed compact routes",
                         batch_size=1, warmup_per_policy=5, samples=samples, forward_ms=summary)


def base_inventory(paths):
    verified = {}
    for seed, path in paths.items():
        path = Path(path)
        item = square_base(path)
        if str(item["k34"]["seed"]) != str(seed):
            raise ValueError(f"{path}: incorrect training seed")
        verified[str(seed)] = item
    if set(verified) == {"101", "102"} and verified["101"]["bar"] != verified["102"]["bar"]:
        raise ValueError("The two Square baselines do not use one BAR checkpoint")
    return verified
