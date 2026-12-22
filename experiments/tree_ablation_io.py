"""Freeze study artifacts and summarize only validated paired reports."""
import json
from pathlib import Path

from robomimic_can_replay import sha256, write_json
from robomimic_measurements import episodes, start_keys, verify_rollout_contract
from smolvla_prepare import read
from tree_ablation_statistics import CONTRASTS, PRIMARY, bootstrap, write_table


def entries(mapping):
    result = {}
    for label, path in mapping.items():
        arm, seed = label.rsplit("_", 1)
        result[arm, int(seed)] = Path(path)
    return result


def square_rows(path, entry, bank, bank_hash):
    plan, rows = episodes(path)
    verify_rollout_contract(path, plan, entry)
    if (plan["study_bank_sha256"] != bank_hash or plan["simulator_versions"] != bank["simulator_versions"]
            or start_keys(rows, True) != start_keys(bank["rows"], True)):
        raise ValueError(f"{path}: evaluation differs from the locked Square bank")
    return rows


def analyze(blocks, output, *, profiles=(), timings=()):
    from tree_ablation_smolvla import paired_rows
    from tree_ablation_reports import figures, resources

    sources, all_seeds, all_means, all_tasks = [], [], [], []
    policies, invalid = [], []
    for spec in blocks:
        suite = spec["suite"]
        bank_path = Path(spec["bank"])
        bank = read(bank_path)
        depth = spec.get("depth", 6 if suite == "smolvla" else 24)
        outcomes, scene_ids = {}, None
        pinned = {}
        if suite == "square":
            for path in map(Path, spec["locks"]):
                lock = read(path)
                if lock["bank_sha256"] != sha256(bank_path):
                    raise ValueError(f"{path}: locks a different Square bank")
                for label, entry in lock["arms"].items():
                    if label in pinned and pinned[label] != entry:
                        raise ValueError(f"Conflicting Square locks for {label}")
                    pinned[label] = entry
        for (arm, seed), path in entries(spec["reports"]).items():
            if suite == "square":
                entry = pinned.get(f"{arm}_{seed}")
                if entry is None:
                    raise ValueError(f"Unfrozen Square arm {arm}/{seed}")
                expected = dict(entry, policy=dict(entry["policy"], exit_depth=depth))
                rows = square_rows(path, expected, bank, sha256(bank_path))
                ids = start_keys(rows, True)
                task = [0] * len(rows)
                weights = entry["weights_sha256"]
            else:
                chosen = bank["arms"][f"{arm}_{seed}"]["policies"][str(depth)]
                reference = Path(spec["reference"])
                rows = paired_rows(path, chosen, bank, reference)
                from smolvla_eval import identity
                ids = [identity(row) for row in rows]
                task = [row["task_id"] for row in rows]
                weights = chosen["weights"]
            if scene_ids is not None and ids != scene_ids:
                raise ValueError(f"{path}: physical and sensor starts differ between arms")
            scene_ids = ids
            outcomes[arm, seed] = [int(row["success"]) for row in rows]
            sources.append(dict(path=str(path.resolve()), sha256=sha256(path), suite=suite, arm=arm, seed=seed, depth=depth))
            policies.append(dict(suite=suite, bank=bank_path.stem, depth=depth, arm=arm, seed=seed,
                                 n=len(rows), successes=sum(outcomes[arm, seed]), weights=weights))
        if not outcomes:
            continue
        main_depth = 6 if suite == "smolvla" else 24
        primary = PRIMARY[suite] if depth == main_depth and (suite == "square" or bank["split"] == "reserve") else ()
        b, m, tasks = bootstrap(outcomes, task, CONTRASTS[suite], primary)
        tag = dict(suite=suite, bank=bank_path.stem, depth=depth,
                   role="primary_bank" if primary else "exploratory")
        all_seeds.extend(dict(tag, **row) for row in b)
        all_means.extend(dict(tag, **row) for row in m)
        all_tasks.extend(dict(tag, **row) for row in tasks)
        missing = sorted(set(CONTRASTS[suite]) - {row["contrast"] for row in m})
        invalid.extend(f"{suite}/{bank_path.stem}/L{depth}: {label} awaits both seeds" for label in missing)
    output.mkdir(parents=True, exist_ok=True)
    write_table(output / "paired_by_seed.csv", all_seeds)
    write_table(output / "paired_mean.csv", all_means)
    write_table(output / "task_breakdown.csv", all_tasks)
    write_table(output / "square_interaction.csv", [row for row in all_means if row["contrast"] == "interaction"])
    write_table(output / "policy_sr.csv", policies)
    costs = resources(profiles, timings, output)
    figures(policies, all_means, costs, output / "figures")
    write_json(output / "provenance.json", dict(reports=sources, resources=costs, unresolved=invalid))
    summary = ["# Tree mechanisms", "", "Intervals resample shared physical starts with both seeds together. SmolVLA tasks are equally weighted.",
               "", "| Suite | Bank | Exit | Contrast | ΔSR (pp) | 95% CI (pp) | Family 98.75% CI (pp) |",
               "|---|---|---:|---|---:|---|---|"]
    for row in all_means:
        family = (f"[{row['ci98_75_low_pp']:+.2f}, {row['ci98_75_high_pp']:+.2f}]" if "ci98_75_low_pp" in row else "—")
        summary.append(f"| {row['suite']} | {row['bank']} | {row['depth']} | {row['contrast']} | {row['delta_pp']:+.2f} | "
                       f"[{row['ci95_low_pp']:+.2f}, {row['ci95_high_pp']:+.2f}] | {family} |")
    summary.extend(["", "## Pending comparisons", "", *(f"- {issue}" for issue in invalid)])
    (output / "summary.md").write_text("\n".join(summary) + "\n", encoding="utf-8")


def run(args, conf):
    if args.action == "audit-reserve":
        from tree_ablation_smolvla import audit_reserve
        prepared = Path(conf["smolvla_prepared"])
        result = audit_reserve(read(prepared / "bank.json"), [read(Path(p)) for p in conf.get("smolvla_history", [])])
        print({k: v for k, v in result.items() if k != "selected"})
        if not args.dry_run:
            write_json(args.out or args.results / "banks/smolvla_reserve_audit.json", result)
        return
    if args.dry_run:
        print(dict(action=args.action, suite=args.suite, bank=args.bank, stage=args.stage, configuration=conf))
        return
    if args.action == "freeze":
        from tree_ablation import protocol
        if read(args.results / "protocol.json") != json.loads(json.dumps(protocol())):
            raise ValueError("Freeze the registered study protocol before locking the first confirmation")
    if args.action == "analyze":
        analyze(conf["analysis"], args.results / "analysis", profiles=conf.get("profiles", []), timings=conf.get("timings", []))
    elif args.action == "aa":
        from tree_ablation_square import verify_aa
        verify_aa(args.bank_path, args.left, args.right, args.out or args.results / "banks/square_aa.json")
    elif args.suite == "smolvla":
        from tree_ablation_smolvla import freeze
        prepared = Path(conf["smolvla_prepared"])
        reserve = args.bank == "reserve"
        freeze(prepared, entries(conf["smolvla_weights"]), prepared / "fm10.json",
               prepared / "confirm_30k/fm10.json", args.out or args.results / "banks" / f"smolvla_{args.bank or 'confirm'}.json",
               historical=[Path(p) for p in conf.get("smolvla_history", [])], use_reserve=reserve)
    elif args.suite == "square":
        from tree_ablation_square import freeze_bank, freeze_weights
        if args.stage == "bank":
            freeze_bank(Path(conf["square_bar"]), [Path(p) for p in conf["square_history"]],
                        args.out or args.results / "banks/square_new256.json")
        else:
            freeze_weights(entries(conf["square_arms"]), args.bank_path, args.out or args.results / "weights.lock.json")
    else:
        raise ValueError("Select a suite to freeze its plan")
