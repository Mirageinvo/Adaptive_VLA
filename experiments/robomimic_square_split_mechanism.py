"""Verify and summarize Square runs with fixed mean split fractions."""
import argparse
import json
from pathlib import Path

import numpy as np

from robomimic_can_replay import sha256, write_json
from robomimic_measurements import episodes, policy_contract, signature, start_keys, summarize_diff


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--archive", type=Path, required=True)
    parser.add_argument("--confirm", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--verify-existing", action="store_true", help="Validate completed reports before starting missing runs")
    args = parser.parse_args()
    archive = json.loads(args.archive.read_text())
    if (len(archive["train"]), len(archive["validation"])) != (96, 60):
        raise ValueError("Expected the pinned archive of 96 training and 60 validation observations")
    archive_sha = sha256(args.archive)
    outcomes, policy_rows, contrasts, bank = {}, [], {}, None
    draws = np.random.default_rng(42).integers(0, 256, (20_000, 256))
    for seed in (101, 102):
        for mode in ("none", "adaptive"):
            label = f"s{seed}_{mode}"
            fixed_path = args.out / label / "fixed_ratio_mean.json"
            if args.verify_existing and (not fixed_path.is_file() or json.loads(fixed_path.read_text())["status"] == "incomplete"):
                continue
            learned_path = args.confirm / f"{label}.json"
            plan, learned = episodes(learned_path)
            fixed_plan, fixed = episodes(fixed_path)
            geometry_path = fixed_path.with_name("geometry_eval.json")
            geometry = json.loads(geometry_path.read_text())
            if geometry.get("archive_sha256") != archive_sha:
                raise ValueError(f"{label}: geometry report uses a different observation archive")
            # The old runner wrote tree101 for every model. Match those reports by their signed checkpoint and rollout.
            if geometry.get("arm") not in (label, "tree101") or geometry.get("checkpoint_sha256") != plan["checkpoint_sha256"]:
                raise ValueError(f"{label}: geometry report belongs to a different policy")
            starts = start_keys(learned, True)
            if (len(starts) != 256 or (bank is not None and bank != starts) or starts != start_keys(fixed, True)
                    or signature(plan) != signature(fixed_plan) or policy_contract(plan) != policy_contract(fixed_plan)
                    or any(plan[key] != fixed_plan[key] for key in ("checkpoint_sha256", "train_sha256"))
                    or fixed_plan["geometry_report_sha256"] != sha256(geometry_path)
                    or fixed_plan["temporal_geometry"] != "fixed_ratio_mean"
                    or fixed_plan["reference_report_sha256"] != sha256(learned_path)):
                raise ValueError(f"{label}: incomparable starts or intervention")
            bank = starts
            a, b = (np.array([int(row["success"]) for row in rows]) for rows in (learned, fixed))
            loss = a - b
            outcomes[label] = loss
            policy_rows.append(dict(arm=label, seed=seed, mode=mode, episodes=len(a),
                                    learned_successes=int(a.sum()), fixed_successes=int(b.sum()),
                                    learned_sr_pp=100 * float(a.mean()), fixed_sr_pp=100 * float(b.mean()),
                                    loss=summarize_diff(loss, draws), geometry_arm=geometry["arm"]))
        if not args.verify_existing:
            contrasts[seed] = outcomes[f"s{seed}_adaptive"] - outcomes[f"s{seed}_none"]

    if args.verify_existing:
        return
    by_seed = {seed: summarize_diff(difference, draws) for seed, difference in contrasts.items()}
    average = summarize_diff(np.stack(list(contrasts.values())).mean(0), draws)
    write_json(args.out / "paired_mechanism.json", dict(archive_sha256=archive_sha, policies=policy_rows,
                                                       by_seed=by_seed, two_seed_mean=average))
    lines = ["# Square fixed split fractions", "",
             "| Policy | Learned SR | Fixed SR | Loss (pp) |", "|---|---|---|---:|"]
    for row in policy_rows:
        name = "Baseline" if row["mode"] == "none" else "Adaptive"
        n = row["episodes"]
        lines.append(f"| {name}, seed {row['seed']} | {row['learned_successes']}/{n} ({row['learned_sr_pp']:.2f}%) | "
                     f"{row['fixed_successes']}/{n} ({row['fixed_sr_pp']:.2f}%) | {row['loss']['delta_pp']:+.2f} |")
    lines.extend(("", "Adaptive loss minus Baseline loss on matched starts.", "",
                  "| Comparison | Difference (pp) | Paired 95% CI (pp) |", "|---|---:|---:|"))
    for label, contrast in [(f"Seed {seed}", row) for seed, row in by_seed.items()] + [("Two-seed mean", average)]:
        lo, hi = contrast["ci95_pp"]
        lines.append(f"| {label} | {contrast['delta_pp']:+.2f} | [{lo:+.2f}, {hi:+.2f}] |")
    (args.out / "results.md").write_text("\n".join(lines) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
