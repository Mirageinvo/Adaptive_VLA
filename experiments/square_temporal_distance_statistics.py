"""Paired Square permutation summaries with demonstration-level resampling."""
import argparse
import json
from pathlib import Path

import numpy as np


METRICS = ("prefix_mae_delta", "tail_mae_delta")
SINGLE_EXCHANGE_ARMS = ("far_01", "far_02", "far_04", "far_08")
ACTION_ARMS = ("far_00", *SINGLE_EXCHANGE_ARMS, "far_15")


def far_exchange_order(mask):
    order = list(range(8))
    for i in range(4):
        if mask & (1 << i):
            order[i], order[i + 4] = order[i + 4], order[i]
    return order


def values(report, arms, metric):
    return np.array([[r["arms"][arm][metric] for arm in arms] for r in report["rows"]])


def by_demo(report, data):
    demos = np.asarray([r["demo"] for r in report["rows"]])
    return np.stack([data[demos == demo].mean(axis=0) for demo in np.unique(demos)])


def estimate(clusters, draws):
    distribution = clusters[draws].mean(axis=1)
    return dict(estimate=float(clusters.mean()), ci95=np.quantile(distribution, [.025, .975]).tolist(),
                demos=len(clusters))


def shifted_arms(report, prefix):
    return [f"{prefix}shift{i}" for i in range(8) if f"{prefix}shift{i}" in report["arms"]]


def slope_by_demo(report, arms, metric, distance):
    y = values(report, arms, metric)
    if distance == "circular_slots":
        x = np.array([[report["arms"][arm]["mean_circular_slot_distance"] for arm in arms]])
        x = np.broadcast_to(x, y.shape)
    else:
        x = values(report, arms, distance)
    # Center within each window so that the slope reflects only paired
    # variations across shifts on the same input.
    centered = x - x.mean(axis=1, keepdims=True)
    numerator = by_demo(report, (centered * (y - y.mean(axis=1, keepdims=True))).sum(axis=1))
    denominator = by_demo(report, np.square(centered).sum(axis=1))
    if (denominator <= 0).any():
        raise ValueError("Permutation distances must vary in every included demonstration")
    return numerator / denominator


def analyze_report(report):
    rng = np.random.default_rng([612, report["sample_seed"]])
    count = len({r["demo"] for r in report["rows"]})
    draws = rng.integers(count, size=(10000, count))
    arms = list(report["arms"])
    output = dict(arms={}, contrasts={}, slopes={}, far_by_moved_slots={})
    for metric in METRICS:
        clustered = dict(zip(arms, by_demo(report, values(report, arms, metric)).T, strict=True))
        for arm, cluster in clustered.items():
            output["arms"].setdefault(arm, {})[metric] = estimate(cluster, draws)
        for prefix in ("", "query_"):
            shifts = shifted_arms(report, prefix)
            if not shifts:
                continue
            for other in ("local_all", "shift1", "shift7"):
                right = f"{prefix}{other}"
                if right in clustered:
                    key = f"{prefix}shift4_minus_{other}"
                    output["contrasts"].setdefault(key, {})[metric] = estimate(
                        clustered[f"{prefix}shift4"] - clustered[right], draws)
            for forward in (1, 2, 3):
                reverse = 8 - forward
                left, right = f"{prefix}shift{reverse}", f"{prefix}shift{forward}"
                if left in clustered and right in clustered:
                    key = f"{left}_minus_shift{forward}"
                    output["contrasts"].setdefault(key, {})[metric] = estimate(
                        clustered[left] - clustered[right], draws)
            distances = ["circular_slots"]
            if "mean_distance_steps" in report["rows"][0]["arms"][shifts[0]]:
                distances += ["mean_distance_steps", "prefix_distance_steps"]
            family = output["slopes"].setdefault(prefix or "native_site", {})
            for distance in distances:
                family.setdefault(distance, {})[metric] = estimate(
                    slope_by_demo(report, shifts, metric, distance), draws)
        for moved in (0, 2, 4, 6, 8):
            subset = [clustered[arm] for arm in arms if arm.startswith("far_")
                      and report["arms"][arm]["moved_parent_slots"] == moved]
            if subset:
                output["far_by_moved_slots"].setdefault(str(moved), {})[metric] = dict(
                    estimate(np.mean(subset, axis=0), draws), combinations=len(subset))
    return output


def window_keys(report):
    return [(row["demo"], row["start"], row["index"]) for row in report["rows"]]


def matched_differences(left, right):
    fields = ("dataset_sha256", "source_manifest_sha256", "sample_seed", "training_seed")
    if (any(left[k] != right[k] for k in fields) or window_keys(left) != window_keys(right)
            or not left.get("matched_pair") or not right.get("matched_pair")
            or left["model_mode"] != "parents_attn24" or right["model_mode"] != "progressive_flat_attn24"):
        raise ValueError("Use the Tree and Progressive Flat arms evaluated on the same windows and matched training")
    left_shifts = shifted_arms(left, "query_")
    right_shifts = shifted_arms(right, "")
    if len(left_shifts) != 8 or len(right_shifts) != 8:
        raise ValueError("Both models must have all eight shifts at the same point before layer 17")
    return {d: {m: slope_by_demo(left, left_shifts, m, d) - slope_by_demo(right, right_shifts, m, d)
                for m in METRICS}
            for d in ("circular_slots", "mean_distance_steps", "prefix_distance_steps")}


def compare_matched(left, right):
    count = len({r["demo"] for r in left["rows"]})
    draws = np.random.default_rng([612, left["sample_seed"]]).integers(count, size=(10000, count))
    return {d: {m: estimate(clusters, draws) for m, clusters in metrics.items()}
            for d, metrics in matched_differences(left, right).items()}


def compare_two_seeds(reports):
    left, right, other_left, other_right = reports
    if (left["training_seed"] == other_left["training_seed"] or window_keys(left) != window_keys(other_left)
            or any(left[k] != other_left[k] for k in ("dataset_sha256", "sample_seed"))):
        raise ValueError("Both training seeds must use the same validation windows")
    a, b = matched_differences(left, right), matched_differences(other_left, other_right)
    count = len({r["demo"] for r in left["rows"]})
    draws = np.random.default_rng([612, left["sample_seed"]]).integers(count, size=(10000, count))
    return {d: {m: estimate((a[d][m] + b[d][m]) * .5, draws) for m in METRICS} for d in a}


def action_additivity_by_demo(report):
    plans = np.asarray([[row["arms"][label]["predicted_movement"] for label in ACTION_ARMS]
                        for row in report["rows"]], dtype=np.float64)
    start = report["action_additivity"]["executed_steps"]
    if plans.ndim != 4 or plans.shape[-1] != 6 or not 0 < start < plans.shape[2] or not np.isfinite(plans).all():
        raise ValueError("Expected finite movement plans with the same horizon and a nonempty prefix and tail")
    baseline, full = plans[:, 0], plans[:, -1]
    predicted_full = baseline + (plans[:, 1:-1] - baseline[:, None]).sum(axis=1)
    errors = {
        "nonadditive_residual": np.abs(full - predicted_full),
        "full_exchange_change": np.abs(full - baseline),
    }
    return {
        name: {"prefix": by_demo(report, error[:, :start].mean(axis=(1, 2))),
               "tail": by_demo(report, error[:, start:].mean(axis=(1, 2)))}
        for name, error in errors.items()
    }


def far_curve_by_demo(report, metric):
    groups = [[f"far_{mask:02d}" for mask in range(16) if mask.bit_count() == pairs]
              for pairs in range(5)]
    return by_demo(report, np.column_stack([values(report, group, metric).mean(axis=1) for group in groups]))


def quadratic_by_demo(clusters):
    # One exchange moves two of the eight parents. Fit a free intercept and slope.
    return np.polynomial.polynomial.polyfit(np.arange(clusters.shape[1]), clusters.T, deg=2)[2]


def compare_far_two_seeds(left, right):
    if (left["training_seed"] == right["training_seed"] or window_keys(left) != window_keys(right)
            or any(left[k] != right[k] for k in ("dataset_sha256", "sample_seed"))
            or left["model_mode"] != right["model_mode"]):
        raise ValueError("Both training seeds must use the same architecture and validation windows")
    labels = [f"far_{i:02d}" for i in range(16)]
    for report in (left, right):
        for mask, label in enumerate(labels):
            arm = report["arms"][label]
            if (arm["parent_order"] != far_exchange_order(mask)
                    or arm["moved_parent_slots"] != 2 * mask.bit_count()):
                raise ValueError("Expected each of the 16 distinct distant exchanges in its registered arm")
    count = len({r["demo"] for r in left["rows"]})
    draws = np.random.default_rng([612, left["sample_seed"]]).integers(count, size=(10000, count))
    levels = (0, 2, 4, 6, 8)
    by_moved_slots = {moved: {} for moved in levels}
    contrasts = {name: {} for name in (
        "full_minus_four_single_exchanges",
        "quadratic_coefficient_per_exchange_squared",
        "adjacent_levels",
    )}
    for metric in METRICS:
        clusters = (far_curve_by_demo(left, metric) + far_curve_by_demo(right, metric)) * .5
        for index, moved in enumerate(levels):
            by_moved_slots[moved][metric] = estimate(clusters[:, index], draws)
        # Marginal effects are measured relative to the zero-exchange arm.
        additive_excess = clusters[:, 4] - 4 * clusters[:, 1] + 3 * clusters[:, 0]
        contrasts["full_minus_four_single_exchanges"][metric] = estimate(additive_excess, draws)
        contrasts["quadratic_coefficient_per_exchange_squared"][metric] = estimate(quadratic_by_demo(clusters), draws)
        contrasts["adjacent_levels"][metric] = {
            f"{high}_minus_{low}_moved_slots": estimate(delta, draws)
            for low, high, delta in zip(levels[:-1], levels[1:], np.diff(clusters, axis=1).T, strict=True)
        }
    if "action_additivity" in left or "action_additivity" in right:
        if left.get("action_additivity") != right.get("action_additivity"):
            raise ValueError("Both seeds must record movement plans with the same action additivity protocol")
        a, b = action_additivity_by_demo(left), action_additivity_by_demo(right)
        contrasts["action_additivity"] = {
            name: {region: estimate((clusters + b[name][region]) * .5, draws)
                   for region, clusters in regions.items()}
            for name, regions in a.items()
        }
    return by_moved_slots, contrasts


def compare_matched_far(reports):
    tree, flat, other_tree, other_flat = reports
    for left, right in ((tree, flat), (other_tree, other_flat)):
        fields = ("dataset_sha256", "source_manifest_sha256", "training_seed", "sample_seed", "action_additivity")
        if (left["model_mode"] != "parents_attn24" or right["model_mode"] != "progressive_flat_attn24"
                or not left["matched_pair"] or not right["matched_pair"]
                or window_keys(left) != window_keys(right) or any(left[k] != right[k] for k in fields)):
            raise ValueError("Use the trained matched pairs on the same windows")
    for report in reports:
        if any(report["arms"][f"far_{mask:02d}"]["site"] != "before_layer17" for mask in range(16)):
            raise ValueError("All matched interventions must swap complete queries before layer 17")
    tree_summary = compare_far_two_seeds(tree, other_tree)
    flat_summary = compare_far_two_seeds(flat, other_flat)
    count = len({r["demo"] for r in tree["rows"]})
    draws = np.random.default_rng([612, tree["sample_seed"]]).integers(count, size=(10000, count))
    result = {"tree": tree_summary, "progressive_flat": flat_summary, "tree_minus_progressive_flat": {}}
    diff = result["tree_minus_progressive_flat"]
    diff["quadratic_coefficient_per_exchange_squared"] = {
        metric: estimate((quadratic_by_demo(far_curve_by_demo(tree, metric) - far_curve_by_demo(flat, metric))
                          + quadratic_by_demo(far_curve_by_demo(other_tree, metric)
                                              - far_curve_by_demo(other_flat, metric))) * .5, draws)
        for metric in METRICS
    }
    a, b, c, d = map(action_additivity_by_demo, reports)
    diff["action_additivity"] = {
        name: {region: estimate((values + c[name][region] - b[name][region] - d[name][region]) * .5, draws)
               for region, values in regions.items()}
        for name, regions in a.items()
    }
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("reports", nargs="+", type=Path)
    compare = parser.add_mutually_exclusive_group()
    compare.add_argument("--matched-query-comparison", action="store_true")
    compare.add_argument("--matched-two-seed-comparison", action="store_true")
    compare.add_argument("--far-two-seed-comparison", action="store_true")
    compare.add_argument("--matched-far-comparison", action="store_true")
    args = parser.parse_args()
    reports = [json.loads(path.read_text()) for path in args.reports]
    if any(r["status"] != "completed" or len(r["rows"]) != r["count"] for r in reports):
        raise ValueError("Use completed reports with all registered windows")
    output = {str(path): analyze_report(report) for path, report in zip(args.reports, reports, strict=True)}
    if args.matched_query_comparison:
        if len(reports) != 2:
            parser.error("Supply the matched Tree and Progressive Flat reports in that order")
        output["tree_minus_progressive_flat_query_slope"] = compare_matched(*reports)
    elif args.matched_two_seed_comparison:
        if len(reports) != 4:
            parser.error("Supply Tree and Progressive Flat for seed 1, followed by Tree and Progressive Flat for seed 2")
        output["joint_tree_minus_progressive_flat_query_slope"] = compare_two_seeds(reports)
    elif args.far_two_seed_comparison:
        if len(reports) != 2:
            parser.error("Supply the Tree reports with all distant exchanges for both seeds")
        output["joint_far_by_moved_slots"], output["joint_far_contrasts"] = compare_far_two_seeds(*reports)
    elif args.matched_far_comparison:
        if len(reports) != 4:
            parser.error("Supply Tree and Progressive Flat for each of the two training seeds")
        output["matched_far_comparison"] = compare_matched_far(reports)
    print(json.dumps(output, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
