"""Compute paired contrasts for the Square prefix and K-53 noise pilots."""
import argparse
from pathlib import Path

import numpy as np

from robomimic_can_replay import sha256
from robomimic_measurements import episodes, start_keys
from smolvla_prepare import read
from tree_ablation_manifest import freeze_json
from tree_ablation_statistics import bootstrap


def compare(reference, candidate, *, name):
    if len(reference) != len(candidate) or len(reference) not in (1, 2):
        raise ValueError("Use matching inputs for one or two training seeds")
    outcomes, anchors, arms = {}, None, {}
    protocol = ("study_bank_sha256", "study_renderer", "gpu", "simulator_versions",
                "horizon", "execute", "temporal_ensemble", "exit_depth")
    for left, right in zip(reference, candidate, strict=True):
        left_plan, left_rows = episodes(left)
        right_plan, right_rows = episodes(right)
        if any(key not in left_plan or key not in right_plan
               or left_plan[key] != right_plan[key] for key in protocol):
            raise ValueError("Square comparison requires matching development-bank and evaluation settings")
        seed = left_plan.get("training_seed")
        if seed not in (101, 102) or seed != right_plan.get("training_seed") or ("reference", seed) in outcomes:
            raise ValueError("Use distinct paired reports for training seeds 101 or 102")
        schedules = []
        for label, plan in (("reference", left_plan), ("candidate", right_plan)):
            trial = plan.get("square_trial")
            if not isinstance(trial, dict) or not set((
                "architecture", "policy_mode", "parent_feature", "temporal_geometry", "prefix_pilot",
                "visual_parent_override", "effective_loss", "training", "batch_schedule_sha256",
            )).issubset(trial):
                raise ValueError("Regenerate the rollout with its Square trial contract")
            schedule = trial["batch_schedule_sha256"]
            if not isinstance(schedule, str) or len(schedule) != 64 or any(c not in "0123456789abcdef" for c in schedule):
                raise ValueError("Invalid matchable batch schedule")
            schedules.append(schedule)
            variant = {key: value for key, value in trial.items() if key != "batch_schedule_sha256"}
            if arms.setdefault(label, variant) != variant:
                raise ValueError(f"Mixed experimental variants in {label}")
        if schedules[0] != schedules[1] or arms["reference"]["training"] != arms["candidate"]["training"]:
            raise ValueError("Paired Square variants must share the training budget, dataset and batch schedule")
        left_starts = start_keys(left_rows, True)
        if left_starts != start_keys(right_rows, True) or (anchors is not None and anchors != left_starts):
            raise ValueError("Square comparison requires identical physical and RGB starts")
        anchors = left_starts
        outcomes["reference", seed] = [row["success"] for row in left_rows]
        outcomes["candidate", seed] = [row["success"] for row in right_rows]
    return paired(name, outcomes)


def paired(name, outcomes):
    first_seed = min(seed for _, seed in outcomes)
    n = len(outcomes["reference", first_seed])
    contrast = {name: {"candidate": 1, "reference": -1}}
    by_seed, mean, _ = bootstrap(outcomes, np.zeros(n), contrast)
    if not mean:
        shift = np.asarray(outcomes["candidate", first_seed], dtype=float) - outcomes["reference", first_seed]
        draws = np.random.default_rng(42).integers(n, size=(20_000, n))
        lo, hi = np.quantile(100 * shift[draws].mean(1), (.025, .975))
        mean = [dict(contrast=name, n=n, delta_pp=100 * float(shift.mean()),
                     ci95_low_pp=float(lo), ci95_high_pp=float(hi))]
    return dict(outcomes=[dict(policy=policy, seed=seed, n=n, successes=int(sum(values)))
                          for (policy, seed), values in outcomes.items()],
                by_seed=by_seed, mean=mean)


def analyze_noise(report_path):
    report = read(report_path)
    contract, rows = report["contract"], report["episodes"]
    if (report["status"] != "completed" or len(rows) != report["target"]
            or contract["protocol"] != "square_noise_controls_v1" or not rows):
        raise ValueError("Expected a completed K-53 noise-controls report")
    starts = start_keys(rows)
    if len({seed for seed, _ in starts}) != len(rows) or len({state for _, state in starts}) != len(rows):
        raise ValueError("Duplicate seeds or physical states")
    eligible = [row for row in rows if row["eligible"]]
    if not eligible or any(row["branches"]["placebo"]["success"] != row["keep"] for row in eligible):
        raise ValueError("Expected eligible forks and placebo matching KEEP")
    seed = contract["policy"]["seed"]
    arms = contract["branches"]
    results = {}
    for arm in arms:
        candidate = [row["branches"][arm]["success"] if row["eligible"] else row["keep"] for row in rows]
        results[arm] = paired(arm + "-KEEP", {("reference", seed): [row["keep"] for row in rows],
                                             ("candidate", seed): candidate})
        results[arm]["mean_applied_rms"] = float(np.mean([row["branches"][arm]["applied_rms"] for row in eligible]))
        results[arm]["mean_applied_peak"] = float(np.mean([row["branches"][arm]["applied_peak"] for row in eligible]))
    for control in ("flat_profile", "uniform_time", "permuted_leaf"):
        candidate = [row["branches"]["leaf"]["success"] if row["eligible"] else row["keep"] for row in rows]
        reference = [row["branches"][control]["success"] if row["eligible"] else row["keep"] for row in rows]
        results[f"leaf-{control}"] = paired("leaf-" + control, {("reference", seed): reference,
                                                               ("candidate", seed): candidate})
    return dict(n=len(rows), eligible=len(eligible), contrasts=results)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    modes = parser.add_subparsers(dest="mode", required=True)
    fit = modes.add_parser("prefix")
    fit.add_argument("--reference", type=Path, nargs="+", required=True, help="Reports in seed 101, 102 order")
    fit.add_argument("--candidate", type=Path, nargs="+", required=True, help="Reports in seed 101, 102 order")
    fit.add_argument("--name", required=True)
    noise = modes.add_parser("noise")
    noise.add_argument("--report", type=Path, required=True)
    for mode in (fit, noise):
        mode.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    if args.mode == "prefix":
        result = compare(args.reference, args.candidate, name=args.name)
        inputs = [*args.reference, *args.candidate]
    else:
        result, inputs = analyze_noise(args.report), [args.report]
    freeze_json(args.out, dict(result, input_sha256={str(path): sha256(path) for path in inputs}))


if __name__ == "__main__":
    main()
