"""Resolve exact 30k SmolVLA controls and audit the archived start banks."""
from collections import Counter

from smolvla_eval import compatible_env, identity
from smolvla_prepare import digest, read, sha
from smolvla_train import adaptation_signature, checkpoint, schedule
from tree_ablation_manifest import freeze_json
from tree_ablation_reserve import SPACES, legacy_start_exclusions


VARIANTS = {"R": ("tree", "root_only"), "J4": ("flat4_joint", "joint"),
            "T": ("tree", "joint"), "F16": ("flat", "joint")}


def archive_identities(report):
    return [(row["task_id"], row["state_sha256"]) for row in report["episodes"]]


def audit_reserve(bank, historical, *, legacy=None):
    known = {(row["task_id"], row["raw_init_sha256"]) for split in ("dev", "confirm") for row in bank[split]}
    excluded = set(known)
    historical_coverage = Counter()
    for report in historical:
        rows = report["episodes"]
        if (not rows or report.get("status") != "completed" or report.get("target") != len(rows)
                or any(row.get("task_id") not in range(10) or not row.get("raw_init_sha256")
                       or not row.get("state_sha256") for row in rows)):
            raise ValueError("Historical SmolVLA report lacks completed, comparable start rows")
        excluded.update((row["task_id"], row["raw_init_sha256"]) for row in rows)
        historical_coverage.update(row["task_id"] for row in rows)
    if legacy:
        coverage = {(row["space"], row["task_id"]): row["count"] for row in legacy["coverage"]}
        if coverage != {(space, task): count for space, count in SPACES.items() for task in range(10)}:
            raise ValueError("The legacy archive does not cover both K-33/K-34 bank spaces")
        excluded.update((row["task_id"], row["raw_init_sha256"]) for row in legacy["matches"])
    available = {task: [] for task in range(10)}
    duplicates = []
    for row in bank["reserve"]:
        key = row["task_id"], row["raw_init_sha256"]
        if key in excluded:
            duplicates.append(row)
            continue
        excluded.add(key)
        available[row["task_id"]].append(row)
    limit = min(map(len, available.values()))
    rows = [available[task][i] for i in range(limit) for task in available]
    # Preserve the archive's ordering even after exclusions.
    rows = [row for row in bank["reserve"] if row in rows]
    return dict(candidate_count=len(bank["reserve"]), available_by_task={str(k): len(v) for k, v in available.items()},
                overlap=duplicates, balanced_count=len(rows), selected=rows,
                historical_coverage={str(k): v for k, v in historical_coverage.items()}, legacy=legacy,
                independence_ready=bool(legacy and rows))


def freeze(prepared, paths, dev_reference, confirm_reference, output, *, historical=(), use_reserve=False,
           legacy_manifest=None):
    bank = read(prepared / "bank.json")
    training_split = read(prepared / "split.json")
    dev, old = read(dev_reference), read(confirm_reference)
    native = old["plan"]["policy"]
    for report, name in ((dev, "dev"), (old, "confirm")):
        if (report["status"] != "completed" or report["plan"]["split"] != name or report["plan"]["smoke"]
                or report["plan"]["policy"] != native or native["bank"] != digest(bank)
                or len(report["episodes"]) != len(bank[name])
                or any(any(e[k] != value for k, value in row.items())
                       for e, row in zip(report["episodes"], bank[name], strict=True))):
            raise ValueError(f"Invalid FM-10 {name} reference")
    if native["architecture"] != "fm" or native["steps"] != 10 or "adaptation" in native:
        raise ValueError("Use exact native FM-10 references")
    if set(paths) != {(arm, seed) for arm in VARIANTS for seed in (101, 102)}:
        raise ValueError("Freeze all four architectures on both seeds together")
    previous = [read(path) for path in historical]
    legacy = legacy_start_exclusions(bank, legacy_manifest) if use_reserve and legacy_manifest else None
    audit = audit_reserve(bank, previous, legacy=legacy)
    if use_reserve and not audit["independence_ready"]:
        raise ValueError("An independent reserve requires the full K-33/K-34 bank audit and starts on all ten tasks")
    summaries, plans = {}, {}
    for (arm, seed), weights in paths.items():
        expected_mode, expected_objective = VARIANTS[arm]
        state = checkpoint(weights, prepared)
        p = state["plan"]
        expected_schedule = schedule(training_split, 30000, seed)
        if (p["mode"] != expected_mode or p.get("training_objective", "joint") != expected_objective
                or p["seed"] != seed or state["step"] != p["steps"] or p["steps"] != 30000
                or p["warm"] != 0 or p["micro"] != 2 or p["precision"] != "fp32" or p["overfit"]
                or state["applied"] != p["schedule"] or p["schedule"] != digest(expected_schedule)
                or p["continuation"]["step"] != 4000 or p["continuation"]["batches"] != digest(expected_schedule[:4000])):
            raise ValueError(f"{arm}/{seed}: checkpoint is outside the fixed-budget recipe")
        adapt, depths = adaptation_signature(state)
        plans[arm, seed] = p
        stub = dict(native, architecture=expected_mode, steps=None, weights=sha(weights), adaptation=adapt)
        summaries[f"{arm}_{seed}"] = dict(path=str(weights.resolve()), policies={str(d): dict(stub, depth=d) for d in depths})
    for seed in (101, 102):
        baseline = plans["T", seed]
        early = {k: v for k, v in baseline["initial_sha"].items() if k in plans["R", seed]["initial_sha"]}
        if not {"query", "duration.lin.weight", "heads.6.norm.weight"} <= set(early):
            raise ValueError("Missing common root initialization tensors")
        for arm in VARIANTS:
            plan = plans[arm, seed]
            if any(plan[k] != baseline[k] for k in ("sources", "split", "recipe", "schedule")):
                raise ValueError(f"{arm}/{seed}: different SmolVLA data or training recipe")
            if arm in ("J4", "R") and any(plan["initial_sha"].get(k) != v for k, v in early.items()):
                raise ValueError(f"{arm}/{seed}: root initialization differs from Joint Tree")
    selection = dict(split="reserve" if use_reserve else "confirm", anchor=native, policies=[native],
                     environment=old["plan"]["environment"], dev_states=archive_identities(dev),
                     confirm_states=archive_identities(old), bank_sha256=digest(bank), reserve=audit,
                     dev_reference_sha256=sha(dev_reference), confirm_reference_sha256=sha(confirm_reference),
                     reserve_exclusions=[dict(path=str(p.resolve()), sha256=sha(p)) for p in historical], arms=summaries)
    if use_reserve:
        selection["bank_rows"] = audit["selected"]
        selection["historical_states"] = sorted(set(key for report in previous for key in archive_identities(report)))
        selection["independence_scope"] = "Pinned SmolVLA archives and K-33/K-34 bank spaces 0 and 1 (pre-wait joint positions)"
    selection["policies"].extend(p for arm in summaries.values() for depth, p in arm["policies"].items()
                                 if not use_reserve or depth == "6")
    freeze_json(output, selection)
    return selection


def paired_rows(path, expected, selection, reference):
    report = read(path)
    plan, rows = report["plan"], report["episodes"]
    anchor = read(reference)
    anchor_plan = anchor["plan"]
    counts = Counter(x["task_id"] for x in rows)
    keys = list(map(identity, rows))
    if (report["status"] != "completed" or anchor["status"] != "completed" or plan["smoke"]
            or plan["split"] != selection["split"] or anchor_plan["split"] != selection["split"]
            or plan["policy"] != expected or anchor_plan["policy"] != selection["anchor"]
            or not compatible_env(plan["environment"], anchor_plan["environment"])
            or plan["reference_report_sha256"] != sha(reference)
            or keys != list(map(identity, anchor["episodes"])) or len(set(keys)) != len(keys)
            or len(counts) != 10 or len({(r["task_id"], r["state_sha256"]) for r in rows}) != len(rows)
            or any(type(row["success"]) is not bool for row in rows)
            or set(archive_identities(report)).intersection(map(tuple, selection["dev_states"]))):
        raise ValueError(f"{path}: SmolVLA outcomes do not match the frozen weights and starts")
    if selection["split"] == "reserve":
        if (not selection["reserve"].get("independence_ready")
                or plan["selection"] != digest(selection) or anchor_plan["selection"] != digest(selection)
                or len(rows) != len(selection["bank_rows"])
                or any(any(row[k] != value for k, value in official.items())
                       for row, official in zip(rows, selection["bank_rows"], strict=True))
                or set(archive_identities(report)).intersection(
                    map(tuple, selection["confirm_states"] + selection["historical_states"]))):
            raise ValueError(f"{path}: reserve bank, stage or disjointness check failed")
    elif archive_identities(report) != list(map(tuple, selection["confirm_states"])):
        raise ValueError("Known confirmation does not cover the frozen start list")
    return rows
