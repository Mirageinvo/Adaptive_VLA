"""Freeze study artifacts and summarize only validated paired reports."""
from pathlib import Path

from robomimic_can_replay import sha256, write_json
from robomimic_measurements import episodes, start_keys, verify_rollout_contract
from smolvla_prepare import read
from tree_ablation_statistics import CONTRASTS, PRIMARY, SQUARE_MAIN_EFFECTS, bootstrap, write_table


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
            or plan.get("study_renderer") != bank.get("renderer")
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
        contrasts = CONTRASTS[suite]
        if suite == "square":
            contrasts = {**contrasts, **SQUARE_MAIN_EFFECTS}
        b, m, tasks = bootstrap(outcomes, task, contrasts, primary)
        tag = dict(suite=suite, bank=bank_path.stem, depth=depth,
                   bank_split=bank["split"] if suite == "smolvla" else "square_confirm",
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
    write_table(output / "square_factorial.csv", [row for row in all_means if row["suite"] == "square"
                and row["contrast"] in ("parent_main", "interval_main", "interaction")])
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
    return all_means


def validate_analysis_stage(stage, means):
    by_grid = {}
    for row in means:
        if row["suite"] == "smolvla" and stage in ("smolvla-paired", "primary", "final"):
            if row.get("role") != "primary_bank" or row.get("bank_split") != "reserve":
                continue
        by_grid.setdefault((row["suite"], row["bank"], row["depth"]), set()).add(row["contrast"])
    square = set(CONTRASTS["square"])
    smol = set(CONTRASTS["smolvla"])
    expected = {
        "smolvla-paired": [("smolvla", 6, smol)],
        "smolvla-curves": [("smolvla", d, {"T-J4", "T-F16"}) for d in (10, 16)],
        "square-paired": [("square", 24, square)],
        "primary": [("square", 24, set(PRIMARY["square"])), ("smolvla", 6, set(PRIMARY["smolvla"]))],
        "final": [("square", 24, square), ("smolvla", 6, smol)],
    }
    for suite, depth, names in expected[stage]:
        if not any(s == suite and d == depth and names <= contrasts for (s, _, d), contrasts in by_grid.items()):
            bank = "independent reserve" if suite == "smolvla" and depth == 6 else f"{suite} bank"
            raise ValueError(f"{stage}: missing complete two-seed contrasts on one {bank} at L{depth}")


def reuse_reference(args, conf):
    path = args.reference or Path(conf["smolvla_prepared"]) / "confirm_30k/fm10.json"
    selected, reference = read(args.selection), read(path)
    if (selected["split"] != "confirm" or reference["status"] != "completed" or reference["plan"]["split"] != "confirm"
            or reference["plan"]["policy"] != selected["anchor"] or len(reference["episodes"]) != 300
            or sha256(path) != selected["confirm_reference_sha256"]):
        raise ValueError("The FM-10 reference does not match the frozen confirm300 bank")
    print(path)
    return path


def audit_archive(args, conf):
    from smolvla_train import adaptation_signature, checkpoint, schedule
    from smolvla_prepare import digest

    prepared = Path(conf["smolvla_prepared"])
    weights = entries(conf["smolvla_weights"])
    root_only = args.stage == "root"
    labels = [("R", 102)] if root_only else [("T", 101), ("T", 102), ("F16", 101)]
    split = read(prepared / "split.json")
    base = read(prepared / "confirm_30k/fm10.json")
    report = {}
    for arm, seed in labels:
        mode = "flat" if arm == "F16" else "tree"
        weights_path = weights[arm, seed]
        state = checkpoint(weights_path, prepared)
        adaptation, depths = adaptation_signature(state)
        recipe = state["plan"]
        if (recipe["mode"] != mode or recipe["seed"] != seed or state["step"] != recipe["steps"]
                or state["step"] != 30000 or recipe["schedule"] != digest(schedule(split, 30000, seed))
                or state["applied"] != recipe["schedule"] or depths != ([6] if root_only else [6, 10, 16])):
            raise ValueError(f"Wrong archived weights for {arm}/{seed}")
        report[f"{arm}_{seed}"] = dict(policy=dict(base["plan"]["policy"], architecture=mode, depth=6, steps=None,
                                                   weights=sha256(weights_path), adaptation=adaptation),
                                         path=str(weights_path.resolve()))
    if root_only:
        from smolvla_tree_replication import check_report
        directory = Path(conf["smolvla_root_only_102"])
        path = directory / "confirm/L6.json"
        if not path.is_file() or read(path).get("status") != "completed":
            print("Root-only seed 102 has completed 30k; confirm300 is pending")
            return []
        bank = read(prepared / "bank.json")
        reference = sha256(prepared / "confirm_30k/fm10.json")
        result = read(path)
        policy = check_report(path, result, read(directory / "confirm_plan.json"), bank, base, reference)
        if policy != report["R_102"]["policy"]:
            raise ValueError("Root-only confirmation used different weights")
        report["R_102"]["confirmation"] = dict(path=str(path.resolve()), sha256=sha256(path))
    out = args.out or args.results / f"archive_{args.stage}.json"
    write_json(out, report)
    return [out]


def run(args, conf):
    if args.action == "audit-reserve":
        from tree_ablation_smolvla import audit_reserve
        from tree_ablation_reserve import legacy_start_exclusions
        prepared = Path(conf["smolvla_prepared"])
        bank = read(prepared / "bank.json")
        manifest = conf.get("libero_legacy_bank_manifest")
        legacy = legacy_start_exclusions(bank, manifest) if manifest else None
        result = audit_reserve(bank, [read(Path(p)) for p in conf.get("smolvla_history", [])], legacy=legacy)
        print({k: v for k, v in result.items() if k not in ("selected", "legacy")})
        if args.dry_run:
            return []
        out = args.out or args.results / "banks/smolvla_reserve_audit.json"
        write_json(out, result)
        return [out]
    if args.dry_run:
        print(dict(action=args.action, suite=args.suite, bank=args.bank, stage=args.stage, configuration=conf))
        return
    if args.action == "freeze":
        from tree_ablation import protocol
        if read(args.results / "protocol.json") != protocol():
            raise ValueError("Freeze the registered study protocol before locking the first confirmation")
    if args.action == "analyze":
        out = args.out or args.results / "analysis" / (args.stage or "exploratory")
        means = analyze(conf["analysis"], out, profiles=conf.get("profiles", []), timings=conf.get("timings", []))
        if args.stage:
            validate_analysis_stage(args.stage, means)
            return [out / "paired_mean.csv", out / "provenance.json"]
        return []
    if args.action == "audit-archive":
        return audit_archive(args, conf)
    elif args.action == "aa":
        from tree_ablation_square import verify_aa
        out = args.out or args.results / "banks/square_aa.json"
        verify_aa(args.bank_path, args.left, args.right, out)
    elif args.suite == "smolvla":
        from tree_ablation_smolvla import freeze
        prepared = Path(conf["smolvla_prepared"])
        reserve = args.bank == "reserve"
        out = args.out or args.results / "banks" / f"smolvla_{args.bank or 'confirm'}.json"
        freeze(prepared, entries(conf["smolvla_weights"]), prepared / "fm10.json",
               prepared / "confirm_30k/fm10.json", out,
               historical=[Path(p) for p in conf.get("smolvla_history", [])], use_reserve=reserve,
               legacy_manifest=conf.get("libero_legacy_bank_manifest"))
    elif args.suite == "square":
        from tree_ablation_square import freeze_bank, freeze_weights, rebind_renderer
        if args.stage == "bank":
            out = args.out or args.results / "banks/square_new256.json"
            freeze_bank(Path(conf["square_bar"]), [Path(p) for p in conf["square_history"]],
                        out)
        elif args.stage == "rebind-renderer":
            if args.out is None or args.bank_path is None:
                raise ValueError("Supply the input bank and a separate output for its new RGB fingerprints")
            out = args.out
            rebind_renderer(args.bank_path, out)
        elif args.stage == "pilot-bank":
            if args.out is None or args.bank_path is None:
                raise ValueError("Supply the confirmation bank and a separate D03 pilot output")
            out = args.out
            bar = Path(read(args.bank_path)["bar"]["manifest"]).parent
            freeze_bank(bar, [], out, count=64, seed_start=71000, pilot_against=args.bank_path)
        else:
            arms = entries(conf["square_arms"])
            selected = {"CL", "CU"} if args.stage == "cold" else {"S00", "S10", "S01", "S11"}
            out = args.out or args.results / ("cold_weights.lock.json" if args.stage == "cold" else "weights.lock.json")
            freeze_weights({key: value for key, value in arms.items() if key[0] in selected}, args.bank_path, out)
    else:
        raise ValueError("Select a suite to freeze its plan")
    return [out]
