"""Summarize the existing Square locality and robustness probes across both seeds."""
import argparse
from pathlib import Path

import numpy as np

from robomimic_can_replay import sha256, write_json
from robomimic_measurements import episodes, start_keys
from smolvla_prepare import read
from square_temporal_distance_statistics import by_demo, estimate, window_keys


SEEDS = (101, 102)
MODES = ("parents_attn24", "progressive_flat_attn24", "flat_attn24")
CONDITIONS = ("rgb_noise", "camera_shift", "position_noise")


def demo_interval(report, values):
    keep = np.isfinite(values)
    if not keep.any():
        return dict(estimate=None, ci95=None, demos=0, windows=0)
    selected = dict(rows=[row for row, valid in zip(report["rows"], keep, strict=True) if valid])
    clusters = by_demo(selected, values[keep])
    draws = np.random.default_rng(618).integers(len(clusters), size=(10000, len(clusters)))
    return dict(estimate(clusters, draws), windows=int(keep.sum()))


def require_same_windows(reports):
    first = window_keys(reports[0])
    if not first or len(first) != len(set(first)) or any(window_keys(report) != first for report in reports[1:]):
        raise ValueError("The probe outputs do not share the same unique ordered windows")


def locality(root):
    paths = {(mode, seed): root / "square_final_offline" / f"seed_{seed}"
             / f"locality_{mode if mode != 'flat_attn24' else 'flat16'}.json"
             for mode in MODES for seed in SEEDS}
    reports = {key: read(path) for key, path in paths.items()}
    reference = reports[MODES[0], SEEDS[0]]
    require_same_windows(list(reports.values()))
    sites = [(x["level"], x["site"], x["output_depth"]) for x in reference["rows"][0]["influence"]]
    for (mode, seed), report in reports.items():
        fields = ("dataset_sha256", "radius_l2", "count")
        if (report["status"] != "completed" or report["mode"] != mode or report["training_seed"] != seed
                or len(report["rows"]) != report["count"] or any(report[k] != reference[k] for k in fields)
                or any([(x["level"], x["site"], x["output_depth"]) for x in r["influence"]] != sites
                       for r in report["rows"])):
            raise ValueError(f"Invalid locality panel for {mode}/{seed}")

    result = {}
    for index, (level, site, output_depth) in enumerate(sites):
        scores, defined = {}, {}
        for key, report in reports.items():
            values, fractions = [], []
            for row in report["rows"]:
                summary = row["influence"][index]["localization"]
                normalized = np.asarray(summary["normalized_locality"], dtype=float)
                finite = np.isfinite(normalized)
                values.append(normalized[finite].mean() if finite.any() else np.nan)
                fractions.append(np.mean(summary["defined"]))
            scores[key], defined[key] = np.asarray(values), np.asarray(fractions)
        result[f"L{level}_{site}_to_L{output_depth}"] = dict(
            models={mode: [dict(seed=seed, normalized_locality=demo_interval(reference, scores[mode, seed]),
                               defined_fraction=float(defined[mode, seed].mean())) for seed in SEEDS]
                    for mode in MODES},
            tree_minus_progressive=demo_interval(reference, np.mean(
                [scores[MODES[0], s] - scores[MODES[1], s] for s in SEEDS], axis=0)),
        )
    return dict(role="exploratory", note="Mean over responding queries within a window, then equal-weight demos. "
                "The paired contrast uses windows with a defined score in all four model/seed cells. "
                "Fixed Flat16 has a different number and width of readout intervals at L8/L16.",
                inputs={str(path.relative_to(root)): sha256(path) for path in paths.values()}, sites=result)


def robustness(root):
    support = root / "square_final_support"
    stress = {s: read(support / f"stress_{s}.json") for s in SEEDS}
    reference = dict(rows=stress[101]["observations"][MODES[0]])
    if any(r["status"] != "completed" or r["conditions"] != stress[101]["conditions"] for r in stress.values()):
        raise ValueError("Incomplete or differently configured visual stress panels")
    require_same_windows([dict(rows=r["observations"][mode]) for r in stress.values() for mode in MODES[:2]])
    results = {}
    for condition in CONDITIONS:
        results[condition] = {}
        for depth in ("8", "16", "24"):
            for region in ("prefix", "tail"):
                shifts = {mode: np.mean([
                    [row["errors"][condition][depth][region] - row["errors"]["clean"][depth][region]
                     for row in stress[s]["observations"][mode]] for s in SEEDS], axis=0) for mode in MODES[:2]}
                results[condition][f"L{depth}_{region}"] = dict(
                    tree=demo_interval(reference, shifts[MODES[0]]),
                    progressive_flat=demo_interval(reference, shifts[MODES[1]]),
                    tree_minus_progressive=demo_interval(reference, shifts[MODES[0]] - shifts[MODES[1]]))
    controls, panel, files, banks = {}, {}, {}, {}
    for seed in SEEDS:
        moved = support / f"shifted_nut_seed_{seed}"
        bank = read(moved / "bank.json")
        banks[seed] = bank
        for mode in MODES[:2]:
            basename = f"{mode}_L24_sr.json"
            clean_path = root / "square_progressive_full_sr_31247da" / f"seed_{seed}/dev64_L24" / basename
            moved_path = moved / "rollouts" / basename
            clean, clean_rows = episodes(clean_path)
            changed, changed_rows = episodes(moved_path)
            clean_rows = clean_rows[:len(changed_rows)]
            if (len(changed_rows) != len(bank["rows"]) or start_keys(changed_rows, True) != start_keys(bank["rows"], True)
                    or [row["seed"] for row in clean_rows] != [row["seed"] for row in changed_rows]
                    or any(x["state_sha256"] == y["state_sha256"] for x, y in zip(clean_rows, changed_rows, strict=True))
                    or changed["study_bank_sha256"] != sha256(moved / "bank.json")
                    or any(clean[k] != changed[k] for k in ("checkpoint_sha256", "pilot_manifest_sha256",
                                                            "study_renderer", "gpu", "execute", "horizon", "exit_depth"))):
                raise ValueError(f"Invalid shifted-nut contrast for {mode}/{seed}")
            for name, rows in (("clean", clean_rows), ("shifted", changed_rows)):
                keys = start_keys(rows, True)
                if controls.setdefault(name, keys) != keys:
                    raise ValueError(f"Different {name} observations across architectures/seeds")
                panel[name, mode, seed] = np.asarray([r["success"] for r in rows], dtype=int)
            files[f"{mode}/{seed}"] = dict(clean=sha256(clean_path), shifted=sha256(moved_path))
    if banks[101] != banks[102] or len(controls["clean"]) != 16:
        raise ValueError("Expected the same 16 shifted starts across seeds")
    n = len(controls["clean"])
    draws = np.random.default_rng(618).integers(n, size=(20000, n))
    drops = {mode: np.mean([panel["shifted", mode, s] - panel["clean", mode, s] for s in SEEDS], axis=0)
             for mode in MODES[:2]}
    changes = dict(drops, tree_minus_progressive=drops[MODES[0]] - drops[MODES[1]])
    return dict(role="exploratory",
                offline=dict(conditions=stress[101]["conditions"], mae_change_from_clean=results,
                             inputs={str(s): sha256(support / f"stress_{s}.json") for s in SEEDS}),
                closed_loop=dict(shift_m=banks[101]["nut_shift_x_m"], starts_per_seed=n, inputs=files,
                                 successes={name: {m: [int(panel[name, m, s].sum()) for s in SEEDS]
                                                   for m in MODES[:2]} for name in ("clean", "shifted")},
                                 shifted_minus_clean_pp={m: dict(delta_pp=float(100 * v.mean()),
                                     ci95_pp=np.quantile(100 * v[draws].mean(axis=1), [.025, .975]).tolist())
                                     for m, v in changes.items()}))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--reports", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    write_json(args.out, dict(locality=locality(args.reports), robustness=robustness(args.reports)))


if __name__ == "__main__":
    main()
