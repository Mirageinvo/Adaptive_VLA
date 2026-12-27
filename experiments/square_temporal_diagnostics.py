"""Offline temporal geometry and feature intervention probes for Square K-34."""
import argparse
from contextlib import contextmanager
from pathlib import Path
from unittest.mock import patch

import numpy as np
import torch

import k21_model
from robomimic_can_replay import sha256, write_json
from robomimic_square_tree import DATASETS, matched_windows, window_inputs
from robomimic_square_tree_exits import POSITION_OFFSET, load_trained
from tree_mechanisms_cache import capture, demonstration_poses, sampled_rows


def interval_overlap(intervals, horizon):
    ticks = np.arange(horizon)
    return np.maximum(0., np.minimum(intervals[:, 1, None], ticks + 1)
                      - np.maximum(intervals[:, 0, None], ticks))


def influence_metrics(influence, intervals, response_floor=1e-6):
    region = interval_overlap(intervals, influence.shape[-1])
    total = influence.sum(axis=-1)
    inside = (influence * region).sum(axis=-1)
    defined = total > response_floor
    fraction = np.divide(inside, total, out=np.zeros_like(inside), where=defined)
    expected = region.mean(axis=1)
    def nullable(values, valid):
        return [float(x) if ok else None for x, ok in zip(values, valid, strict=True)]

    maximum_gain = 1. - expected
    normalized = np.divide(fraction - expected, maximum_gain, out=np.zeros_like(fraction), where=maximum_gain > 0)
    return dict(inside_fraction=nullable(fraction, defined),
                uniform_fraction=expected.tolist(),
                excess_fraction=nullable(fraction - expected, defined),
                normalized_locality=nullable(normalized, defined & (maximum_gain > 0)),
                total=total.tolist(), defined=defined.tolist(), response_floor=response_floor,
                zero_response_count=int((total == 0).sum()),
                negligible_response_count=int(((total > 0) & ~defined).sum()))


def temporal_density(intervals, horizon):
    overlap = interval_overlap(intervals, horizon)
    return (overlap / (intervals[:, 1] - intervals[:, 0])[:, None]).sum(axis=0)


def observable_geometry(features, actions, positions, rotations):
    from scipy.spatial.transform import Rotation

    intervals = features["iv24"][0].cpu().numpy()
    density = temporal_density(intervals, len(actions))
    delta_position = np.diff(positions, axis=0)
    rotation = Rotation.from_matrix(rotations[:-1].transpose(0, 2, 1) @ rotations[1:]).magnitude()
    grip = np.sign(actions[:, 6])
    switch = np.zeros(len(grip), dtype=bool)
    switch[1:] = (grip[1:] != grip[:-1]) & (grip[1:] != 0) & (grip[:-1] != 0)
    return dict(density=density.tolist(), translation=np.linalg.norm(delta_position, axis=1).tolist(),
                rotation_rad=rotation.tolist(),
                translation_change=[None, *np.linalg.norm(np.diff(delta_position, axis=0), axis=1).tolist()],
                grip_switch=[None, *switch[1:].tolist()],
                intervals=intervals.tolist())


def geometry_correlations(rows, density_key):
    from scipy.stats import rankdata

    fields = ("translation", "rotation_rad", "translation_change", "grip_switch")
    output = {}
    for metric in fields:
        correlations = {}
        for row in rows:
            a = np.asarray(row[density_key], dtype=float)
            b = np.asarray(row[metric], dtype=float)
            keep = np.isfinite(a) & np.isfinite(b)
            if keep.sum() <= 2 or np.ptp(a[keep]) < 1e-6 or np.ptp(b[keep]) < 1e-8:
                continue
            rho = np.corrcoef(rankdata(a[keep]), rankdata(b[keep]))[0, 1]
            correlations[row["index"]] = float(rho)
        output[metric] = correlations
    return output


def summarize_correlations(rows, correlations):
    output = {}
    for metric, by_window in correlations.items():
        by_demo = {}
        for row in rows:
            if row["index"] in by_window:
                by_demo.setdefault(row["demo"], []).append(by_window[row["index"]])
        values = np.array([np.mean(v) for v in by_demo.values()])
        if len(values):
            rng = np.random.default_rng(442)
            draws = rng.choice(values, (10_000, len(values))).mean(axis=1)
            output[metric] = dict(mean_demo_spearman=float(values.mean()),
                                  ci95=np.quantile(draws, [.025, .975]).tolist(),
                                  windows=sum(map(len, by_demo.values())), demos=len(values))
        else:
            output[metric] = dict(mean_demo_spearman=None, windows=0, demos=0)
    return output


def geometry_controls(rows, seed):
    """Compare alignment with an average grid and a cross-demonstration grid."""
    groups = {}
    for i, row in enumerate(rows):
        groups.setdefault(row["demo"], []).append(i)
    rng = np.random.default_rng([443, seed])
    order = np.concatenate([rng.permutation(groups[demo]) for demo in rng.permutation(sorted(groups))])
    largest = max(map(len, groups.values()))
    if largest > len(order) // 2:
        raise ValueError("Cross-demonstration permutation needs no majority demonstration")
    donors = np.roll(order, largest)
    mean_intervals = np.mean([row["intervals"] for row in rows], axis=0)
    for i, donor in zip(order, donors, strict=True):
        row = rows[i]
        if row["demo"] == rows[donor]["demo"]:
            raise RuntimeError("The permuted geometry came from the target demonstration")
        row["density_mean"] = temporal_density(mean_intervals, len(row["density"])).tolist()
        row["density_permuted"] = rows[donor]["density"]
        row["geometry_donor_index"] = rows[donor]["index"]
    return mean_intervals.tolist()


def geometry_analysis(rows, seed):
    own = geometry_correlations(rows, "density")
    summary = summarize_correlations(rows, own)
    if len(rows) < 2:
        return summary, None
    mean_intervals = geometry_controls(rows, seed)
    controls = {"mean_intervals": mean_intervals, "permutation_seed": seed}
    for mode in ("mean", "permuted"):
        reference = geometry_correlations(rows, f"density_{mode}")
        paired = {
            metric: {index: value - reference[metric][index] for index, value in windows.items()
                     if index in reference[metric]}
            for metric, windows in own.items()
        }
        controls[mode] = summarize_correlations(rows, reference)
        controls[f"own_minus_{mode}"] = summarize_correlations(rows, paired)
    return summary, controls


@contextmanager
def perturb(policy, site, stage, node, offsets):
    model = policy.model
    applied = []

    def add_offset(hidden):
        perturbed = hidden.clone()
        perturbed[:, node] += offsets.to(hidden.dtype)
        applied.append((perturbed[:, node].float() - hidden[:, node].float()).norm(dim=-1))
        return perturbed

    if site == "backbone":
        original = model._layer

        def layer(index, h_text, h_action, *args):
            if index == stage:
                h_action = add_offset(h_action)
            return original(index, h_text, h_action, *args)

        with patch.object(model, "_layer", layer):
            yield applied
    else:
        original = model._head

        def head(depth, h, iv, w, counts):
            if depth == stage:
                h = add_offset(h)
            return original(depth, h, iv, w, counts)

        with patch.object(model, "_head", head):
            yield applied


def signed_response(policy, inputs, state, depth, site, stage, node, offsets):
    output, norms = [], []
    for sign in (1, -1):
        with perturb(policy, site, stage, node, sign * offsets) as applied:
            with torch.autocast(policy.device.type, dtype=policy.dtype, enabled=policy.device.type == "cuda"):
                prediction = policy.model(inputs, POSITION_OFFSET, k21_model.state11(state), exit_depth=depth)
        if len(applied) != 1:
            raise RuntimeError("Expected exactly one intervention")
        norms.append(float(applied[0][0]))
        output.append(torch.cat((prediction["arm"].float(), prediction["grip_logit"].float()[..., None]), dim=-1))
    change = ((output[0] - output[1]) * .5)[0]
    return change[:, :6].norm(dim=-1).cpu().numpy(), change[:, 6].abs().cpu().numpy(), norms


def locality(policy, inputs, state, features, radius, index, response_floor):
    model = policy.model
    observations = []
    # Compare newly introduced Tree nodes against all active Flat queries.
    progressive = model.hierarchical or model.mode == "progressive_flat_attn24"
    starts = (0, 4, 12) if progressive else (0, 0, 0)
    width = features["h8"].shape[-1]
    for depth, stage, start in zip((8, 16, 24), (0, 8, 16), starts, strict=True):
        intervals = features[f"iv{depth}"][0].cpu().numpy()
        comparisons = [("backbone", 24), ("readout", depth)]
        if depth != 24:
            comparisons.insert(1, ("backbone", depth))
        for site, target in comparisons:
            motion, grip, norms = [], [], []
            for slot in range(len(intervals)):
                # The orthant/direction and absolute L2 scale are matched across architectures.
                rng = np.random.default_rng([601, index, depth, slot])
                direction = torch.as_tensor(rng.normal(size=width), device=policy.device, dtype=torch.float32)
                offsets = direction * (radius / direction.norm())
                point, node = (stage, start + slot) if site == "backbone" else (depth, slot)
                move, gripper, applied = signed_response(policy, inputs, state, target, site, point, node, offsets)
                motion.append(move)
                grip.append(gripper)
                norms.append(applied)
            m = np.stack(motion)
            observations.append(dict(level=depth, site=site, output_depth=target,
                                     intervals=intervals.tolist(), motion=m.tolist(),
                                     grip_logit=np.stack(grip).tolist(), actual_l2_plus_minus=norms,
                                     localization=influence_metrics(m, intervals, response_floor)))
    return observations


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("stage", choices=("geometry", "locality"))
    source = p.add_mutually_exclusive_group(required=True)
    source.add_argument("--run", type=Path)
    source.add_argument("--pilot", type=Path)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--base", type=Path)
    p.add_argument("--pilot-arm", choices=("parents_attn24", "progressive_flat_attn24"))
    p.add_argument("--dataset", type=Path)
    p.add_argument("--device", default="cuda:0")
    p.add_argument("--count", type=int, default=16)
    p.add_argument("--sample-seed", type=int, default=101)
    p.add_argument("--radius", type=float, default=.1)
    p.add_argument("--response-floor", type=float, default=1e-6)
    p.add_argument("--permutations", type=int, default=1000)
    p.add_argument("--source-revision")
    args = p.parse_args()
    args.profile = "v100"
    if args.count < 1 or not np.isfinite(args.radius) or args.radius <= 0 or args.out.exists():
        p.error("Use a fresh report, a positive count and a finite positive intervention radius")
    if not np.isfinite(args.response_floor) or args.response_floor < 0 or args.permutations < 0:
        p.error("The response floor and the number of permutations must be nonnegative")

    if args.pilot is None:
        policy, parent, report = load_trained(args)
        training_seed, manifest = report["seed"], args.run / "train.json"
    else:
        from square_progressive_flat_eval import load_matched_policy

        if args.stage != "locality" or args.base is None or args.pilot_arm is None:
            p.error("Matched locality requires --base and --pilot-arm")
        policy, parent, report, manifest, contract = load_matched_policy(args, args.pilot_arm)
        training_seed = contract["seed"]
    task = parent["task"]
    allowed = ("square", "can", "lift") if args.stage == "geometry" else ("square",)
    if task not in allowed or policy.spec.action_dim != 7:
        p.error("Use a supported single-arm K-34 checkpoint")
    dataset = args.dataset or DATASETS[task]
    windows, _ = matched_windows(parent, dataset)
    samples = sampled_rows(windows, dataset, "valid", args.count, args.sample_seed)
    output = dict(status="incomplete", stage=args.stage, task=task, mode=policy.model.mode, count=args.count,
                  seed=args.sample_seed, radius_l2=args.radius, dataset_sha256=report["dataset_sha256"],
                  training_seed=training_seed, source_revision=args.source_revision,
                  weights_sha256=report["weights_sha256"], train_sha256=sha256(manifest),
                  implementation_sha256=sha256(Path(__file__)), rows=[])
    with torch.inference_mode():
        for index in samples:
            _, demo, start = windows.splits["valid"][index]
            inputs, state, target, valid = window_inputs(policy, windows, "valid", index, include_valid=True)
            if not valid.all():
                raise ValueError("Temporal probes require 20 real actions")
            features = capture(policy, inputs, state)
            if args.stage == "geometry":
                positions, rotations = demonstration_poses(dataset, demo, start)
                result = observable_geometry(features, target[0].float().cpu().numpy(), positions, rotations)
            else:
                result = dict(influence=locality(policy, inputs, state, features,
                                                 args.radius, index, args.response_floor))
            output["rows"].append(dict(index=index, demo=demo, start=start, **result))
            write_json(args.out, output)
            print(f"{len(output['rows'])}/{args.count} {demo} {start}", flush=True)
    if args.stage == "geometry":
        if args.permutations and args.count > 1:
            from square_geometry_statistics import analyze

            output["permutations"] = args.permutations
            output["geometry_inference"] = analyze(output["rows"], args.sample_seed, args.permutations)
            if (task == "square" and report["seed"] == 102
                    and report.get("parent_feature") == "level_mean"
                    and report.get("temporal_geometry") == "learned" and not report.get("prefix_pilot")):
                output["registered_check"] = dict(metric="rotation_rad", contrast="own_minus_permuted",
                                                  direction="positive", seed=102, model="S10")
        else:
            output["summary"], output["geometry_controls"] = geometry_analysis(output["rows"], args.sample_seed)
    output["status"] = "completed"
    write_json(args.out, output)


if __name__ == "__main__":
    main()
