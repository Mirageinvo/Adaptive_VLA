"""Demonstration-level inference for observation-dependent Square geometry."""
import argparse
import json
from pathlib import Path

import numpy as np
from scipy.stats import rankdata


METRICS = ("translation", "rotation_rad", "translation_change", "grip_switch")


def paired_geometry(intervals, demos, seed, permutations):
    """Mean over other demonstrations and restricted cross-demonstration permutations."""
    _, ids = np.unique(demos, return_inverse=True)
    groups = [np.flatnonzero(ids == d) for d in np.unique(ids)]
    largest = max(map(len, groups))
    if largest > len(ids) // 2:
        raise ValueError("Cross-demonstration permutation needs no majority demonstration")
    means = np.array([intervals[g].mean(axis=0) for g in groups])
    leave_out = (means.sum(axis=0) - means) / (len(groups) - 1)
    rng = np.random.default_rng([443, seed])
    donors = np.empty((permutations, len(ids)), dtype=int)
    for row in donors:
        order = np.concatenate([rng.permutation(groups[i]) for i in rng.permutation(len(groups))])
        shift = rng.integers(largest, len(ids) - largest + 1)
        row[order] = np.roll(order, shift)
    return leave_out[ids], donors


def normalized_ranks(values):
    ranks = rankdata(values, axis=-1)
    centered = ranks - ranks.mean(axis=-1, keepdims=True)
    norm = np.linalg.norm(centered, axis=-1, keepdims=True)
    return np.divide(centered, norm, out=np.zeros_like(centered), where=norm > 0)


def rank_matches(density, mean_density, observable):
    count = len(density)
    pairs = np.full((count, count), np.nan)
    mean = np.full(count, np.nan)
    for mask in np.unique(np.isfinite(observable), axis=0):
        if mask.sum() <= 2:
            continue
        windows = np.flatnonzero((np.isfinite(observable) == mask).all(axis=1))
        y = observable[windows][:, mask]
        x = density[:, mask]
        m = mean_density[windows][:, mask]
        target_valid = np.ptp(y, axis=1) >= 1e-8
        source_valid = np.ptp(x, axis=1) >= 1e-6
        ranks = normalized_ranks(y[target_valid])
        valid_rows = windows[target_valid]
        pairs[np.ix_(valid_rows, source_valid)] = ranks @ normalized_ranks(x[source_valid]).T
        mean_valid = np.ptp(m, axis=1) >= 1e-6
        matched = target_valid & mean_valid
        mean[windows[matched]] = np.sum(normalized_ranks(y[matched]) * normalized_ranks(m[matched]), axis=1)
    return pairs, mean


def demo_means(values, demos):
    from warnings import catch_warnings, simplefilter

    with catch_warnings():
        simplefilter("ignore", RuntimeWarning)
        return np.stack([np.nanmean(values[..., demos == d], axis=-1) for d in np.unique(demos)], axis=-1)


def summarize(values, demos, seed, *, contrast=False):
    by_demo = demo_means(values, demos)
    valid_demos = np.isfinite(by_demo).any(axis=0) if by_demo.ndim == 2 else np.isfinite(by_demo)
    if not valid_demos.any():
        return dict(estimate=None, ci95=None, demos=0, p_two_sided=None)
    by_demo = by_demo[..., valid_demos]
    rng = np.random.default_rng([449, seed])
    indices = rng.integers(by_demo.shape[-1], size=(10000, by_demo.shape[-1]))
    if by_demo.ndim == 2:
        # Each resample draws a donor assignment as well as target demonstrations.
        picks = rng.integers(len(by_demo), size=(len(indices), 1))
        draws = by_demo[picks, indices]
        counts = np.isfinite(by_demo).sum(axis=1)
        estimate = np.mean(np.nansum(by_demo, axis=1)[counts > 0] / counts[counts > 0])
    else:
        draws = by_demo[indices]
        estimate = by_demo.mean()
    valid = np.isfinite(draws).sum(axis=1)
    distribution = np.nansum(draws, axis=1)[valid > 0] / valid[valid > 0]
    centered = distribution - estimate
    p = (1 + np.count_nonzero(np.abs(centered) >= abs(estimate))) / (1 + len(centered))
    return dict(estimate=float(estimate), ci95=np.quantile(distribution, [.025, .975]).tolist(),
                demos=int(valid_demos.sum()), p_two_sided=float(p) if contrast else None)


def holm(values):
    ordered = sorted((p, key) for key, p in values.items() if p is not None)
    adjusted, previous = {}, 0.
    for i, (p, key) in enumerate(ordered):
        previous = min(1., max(previous, (len(ordered) - i) * p))
        adjusted[key] = previous
    return adjusted


def analyze(rows, sample_seed, permutations):
    from square_temporal_diagnostics import temporal_density

    intervals = np.asarray([r["intervals"] for r in rows])
    demos = np.asarray([r["demo"] for r in rows])
    density = np.asarray([r["density"] for r in rows])
    leave_out, donors = paired_geometry(intervals, demos, sample_seed, permutations)
    mean_density = np.stack([temporal_density(iv, density.shape[1]) for iv in leave_out])
    fixed = np.all(intervals == intervals[0])
    eligible = demos[:, None] != demos[None, :]
    result = {}
    for metric in METRICS:
        pair, mean = rank_matches(density, mean_density, np.asarray([r[metric] for r in rows], dtype=float))
        own = pair.diagonal()
        # Identical grids are identical controls. Avoid ranking floating-point
        # noise introduced by averaging a constant grid or recomputing its density.
        if fixed:
            mean, perm = own, np.broadcast_to(own, donors.shape)
            all_donors = own
        else:
            perm = pair[np.arange(len(rows)), donors]
            valid = eligible & np.isfinite(pair)
            count = valid.sum(axis=1)
            all_donors = np.divide(np.where(valid, pair, 0.).sum(axis=1), count,
                                   out=np.full(len(rows), np.nan), where=count > 0)
        result[metric] = {
            "own": summarize(own, demos, sample_seed),
            "leave_demo_out": summarize(mean, demos, sample_seed),
            "permuted": summarize(perm, demos, sample_seed),
            "own_minus_leave_demo_out": summarize(own - mean, demos, sample_seed, contrast=True),
            "own_minus_permuted": summarize(own - perm, demos, sample_seed, contrast=True),
            "own_minus_all_donors": summarize(own - all_donors, demos, sample_seed),
        }
    adjusted = holm({(metric, name): row["p_two_sided"]
                     for metric, values in result.items() for name, row in values.items()})
    for (metric, name), p in adjusted.items():
        result[metric][name]["p_holm_model"] = p
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("reports", type=Path, nargs="+")
    args = parser.parse_args()
    from robomimic_can_replay import sha256

    result = {}
    match = None
    implementation_sha256 = sha256(Path(__file__))
    for path in args.reports:
        report = json.loads(path.read_text())
        if (report["status"] != "completed" or report["stage"] != "geometry"
                or len(report["rows"]) != report["count"] or report.get("permutations", 0) < 1):
            raise ValueError(f"Expected a complete geometry report with permutations: {path}")
        keys = [(r["demo"], r["start"]) for r in report["rows"]]
        protocol = (report["dataset_sha256"], keys, report["seed"], report["permutations"])
        if match is not None and protocol != match:
            raise ValueError("Reports must use the same dataset, validation windows and permutation protocol")
        match = protocol
        # Reports can predate a statistics correction. Apply a single version
        # of the analysis to every set of saved observations in the family.
        metrics = analyze(report["rows"], report["seed"], report["permutations"])
        result[str(path)] = dict(sha256=sha256(path), training_seed=report["training_seed"],
                                 implementation_sha256=implementation_sha256, metrics=metrics)
    p = holm({(file, metric, name): entry["p_two_sided"]
              for file, report in result.items() for metric, rows in report["metrics"].items()
              for name, entry in rows.items()})
    for (file, metric, name), value in p.items():
        result[file]["metrics"][metric][name]["p_holm_family"] = value
    print(json.dumps(result, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
