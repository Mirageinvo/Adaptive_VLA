"""Freeze LIBERO-Long dev choices and compare paired outcomes."""
import argparse
import json
import math
from pathlib import Path

import numpy as np

from smolvla_eval import compatible_env, identity
from smolvla_latency import MAX_COMMAND_ERROR, MAX_COMMAND_RMSE, PREFLIGHT_FRAGMENTS
from smolvla_prepare import digest, immutable, read, sha


DEV_STEPS = (4000, 8000, 12000, 16000, 20000, 24000, 28000, 30000)
FULL_ADAPTATIONS = ("tree16", "flat16", "fm10_adapt")


def contrast(a, b, tasks):
    diff = np.asarray(a, dtype=int) - np.asarray(b, dtype=int)
    wins, losses = int(sum(diff > 0)), int(sum(diff < 0))
    n = wins + losses
    p = min(1., 2 * sum(math.comb(n, i) for i in range(min(wins, losses)+1)) / (2**n))
    rng = np.random.default_rng(42)
    boot = np.zeros(20000)
    for task in range(10):
        group = diff[np.asarray(tasks) == task]
        if len(group)*10 != len(diff) or not len(group):
            raise ValueError("Expected balanced task counts")
        boot += rng.choice(group, (len(boot), len(group))).mean(1) * 10
    return dict(n=len(diff), sr_left_pp=100 * sum(a) / len(diff), sr_right_pp=100 * sum(b) / len(diff),
                wins=wins, losses=losses, both=int(sum(a))-wins, neither=len(a)-int(sum(a))-losses,
                delta_pp=float(diff.mean()*100), ci95_pp=np.percentile(boot, [2.5, 97.5]).tolist(), p_exact=p)


def arm_name(sig):
    name = sig["architecture"] + str(sig["steps"] or sig["depth"])
    return name + "_adapt" if sig["architecture"] == "fm" and sig.get("adaptation") else name


def report_name(signature, by_step):
    name = arm_name(signature)
    if by_step and signature.get("adaptation"):
        name += f"_{signature['adaptation']['step']}_{signature['weights'][:12]}"
    return name


def shared_adaptation(recipe):
    parent = recipe.get("continuation")
    return {**recipe, "continuation": {k: parent[k] for k in ("step", "batches")} if parent else None}


def common_recipe(left, right):
    return {k: v for k, v in shared_adaptation(left).items() if k != "shared_init"} == {
        k: v for k, v in shared_adaptation(right).items() if k != "shared_init"
    }


def checked(paths, bank, selection, *, by_step=False):
    split = "confirm" if selection else "dev"
    records = {}
    env = keys = None
    for path in paths:
        report = read(path)
        plan, episodes = report["plan"], report["episodes"]
        sig = plan["policy"]
        name = report_name(sig, by_step)
        if (report["status"] != "completed" or plan["smoke"] or plan["split"] != split
                or sig["bank"] != digest(bank) or name in records or not episodes
                or len(episodes) > len(bank[split]) or report["target"] != len(episodes)):
            raise ValueError(f"Invalid or duplicate report {path}")
        if selection and (plan["selection"] != digest(selection) or sig not in selection["policies"]
                          or not compatible_env(plan["environment"], selection["environment"]) or len(episodes) != len(bank[split])):
            raise ValueError("Not a frozen policy or bank")
        for ep, row in zip(episodes, bank[split]):
            if any(ep[k] != v for k,v in row.items()) or type(ep["success"]) is not bool:
                raise ValueError(f"Unexpected start or outcome in {path}")
            if selection and [ep["task_id"], ep["state_sha256"]] in selection["dev_states"]:
                raise ValueError("Overlap with dev")
        if env is None:
            env = plan["environment"]
            keys = list(map(identity, episodes))
        if not compatible_env(env, plan["environment"]) or keys != list(map(identity, episodes)):
            raise ValueError("Different environments, RGB, proprioception or physical starts")
        if len({(e["task_id"], e["state_sha256"]) for e in episodes}) != len(keys):
            raise ValueError("Repeated physical start")
        records[name] = (sig, [x["success"] for x in episodes], sha(path))
    if selection and any(x not in [r[0] for r in records.values()] for x in selection["policies"]):
        raise ValueError("Missing confirmation arm")
    return records, env, keys


def best_candidates(paths, bank):
    runs, env, keys = checked(paths, bank, None, by_step=True)
    if len(keys) != 100:
        raise ValueError("Checkpoint selection requires the complete dev100 bank")
    by_signature = {report_name(read(path)["plan"]["policy"], True): path for path in paths}
    grids = {name: {} for name in FULL_ADAPTATIONS}
    for key, (sig, outcomes, checksum) in runs.items():
        arm, recipe = arm_name(sig), sig.get("adaptation", {})
        step = recipe.get("step")
        if (arm not in grids or step not in DEV_STEPS or step in grids[arm] or recipe.get("overfit")
                or recipe.get("steps") != (4000 if step == 4000 else 30000)):
            raise ValueError("Expected one non-overfit full-depth candidate per arm and dev checkpoint")
        grids[arm][step] = dict(policy=sig, successes=sum(outcomes), sha256=checksum,
                                path=str(by_signature[key]), step=step)
    for name, grid in grids.items():
        if sorted(grid) != list(DEV_STEPS):
            raise ValueError(f"{name}: incomplete checkpoint selection grid")
        base = grid[4000]["policy"]
        for step in DEV_STEPS[1:]:
            recipe = grid[step]["policy"]["adaptation"]
            origin = recipe.get("continuation", {})
            if (origin.get("weights") != base["weights"] or origin.get("step") != 4000
                    or origin.get("batches") != base["adaptation"]["applied"]):
                raise ValueError(f"{name}: candidate is from a different 4k parent")
    for step in DEV_STEPS:
        tree, flat, fm = (grids[name][step]["policy"]["adaptation"] for name in FULL_ADAPTATIONS)
        if shared_adaptation(tree) != shared_adaptation(flat) or not common_recipe(tree, fm):
            raise ValueError(f"Different training recipes at step {step}")
    best = {name: min(grid.values(), key=lambda row: (-row["successes"], row["step"]))
            for name, grid in grids.items()}
    return best, grids, env, keys


def table_comparisons(runs, tasks, arms, *, primary=True, left=None, primary_refs=("fm10", "flat16")):
    left = left or ("tree16" if "tree16" in arms else "fm10")
    pairs = {name: contrast(runs[arms[left]][1], runs[key][1], tasks) for name, key in arms.items() if name != left}
    for name, row in pairs.items():
        row["role"] = "primary" if primary and left == "tree16" and name in primary_refs else "secondary"
    tested = sorted((row for row in pairs.values() if row["role"] == "primary"), key=lambda row: row["p_exact"])
    adjusted = 0.
    for remaining, row in zip(range(len(tested), 0, -1), tested):
        adjusted = max(adjusted, min(1., remaining * row["p_exact"]))
        row.update(holm=adjusted, lower_gt_minus3=row["ci95_pp"][0] > -3)
    for depth in (6, 10):
        for a, b in ((f"tree{depth}", f"flat{depth}"), (f"tree{depth}", "tree16"), (f"flat{depth}", "flat16")):
            if a in arms and b in arms and a != left:
                pairs[f"{a}_vs_{b}"] = dict(contrast(runs[arms[a]][1], runs[arms[b]][1], tasks),
                                            left=a, right=b, role="secondary")
    return left, pairs


def matched_timings(timings, env, policy, checksum):
    matches = []
    for timing in timings:
        for row in timing["results"]:
            if row["policy"] != policy or row["report"] != checksum:
                continue
            if not compatible_env(timing["environment"], env):
                preflight = row.get("preflight", {})
                checks = preflight.get("metrics", [])
                if policy["architecture"] == "fm":
                    execution = all(r.get("fm_steps") == policy["steps"] for r in checks)
                else:
                    execution = all(r.get("heads") == [policy["depth"]] and r.get("prefix_layers") == 16
                                    and len(r.get("active", ())) == policy["depth"] for r in checks)
                if (preflight.get("mode") != "numeric" or not preflight.get("reference_sha256")
                        or len(checks) != PREFLIGHT_FRAGMENTS or not execution
                        or len({r["fragment"] for r in checks}) != PREFLIGHT_FRAGMENTS
                        or any(not r["grip_sign_match"] or not 0 <= r["max_abs"] <= MAX_COMMAND_ERROR
                               or not 0 <= r["rmse"] <= MAX_COMMAND_RMSE for r in checks)):
                    raise ValueError(f"Cross-GPU {arm_name(policy)} timings require plan parity and matching execution")
            matches.append(row)
    return matches


def analyze(a):
    bank = read(a.bank)
    selection = read(a.selection) if a.selection else None
    by_step = getattr(a, "by_step", False)
    if getattr(a, "select_best", False):
        best, grids, _, _ = best_candidates(a.reports, bank)
        return dict(bank_sha256=digest(bank), rule="max dev100 successes, then earliest checkpoint",
                    selected=best, grid={name: {str(step): row for step, row in g.items()} for name, g in grids.items()})
    groups = selection.get("groups") if selection else None
    runs, env, keys = checked(a.reports, bank, selection, by_step=by_step or bool(groups))
    n = len(keys)
    tasks = [k[0] for k in keys]
    stats = {k:dict(sr=sum(v)/n, successes=sum(v), sha256=checksum, policy=sig,
                    task_successes=[sum(x for x,t in zip(v,tasks) if t==i) for i in range(10)])
             for k,(sig,v,checksum) in runs.items()}
    if "tree16" in runs and "flat16" in runs:
        if shared_adaptation(runs["tree16"][0]["adaptation"]) != shared_adaptation(runs["flat16"][0]["adaptation"]):
            raise ValueError("Different training recipes or window order")
    if by_step:
        if a.freeze or selection:
            raise ValueError("Use by-step mode for dev comparisons")
        pairs = {}
        for name, (sig, outcomes, _) in runs.items():
            for ref_name, (ref, reference, _) in runs.items():
                step = sig.get("adaptation", {}).get("step")
                ref_step = ref.get("adaptation", {}).get("step")
                same_depth = sig["depth"] == ref["depth"]
                own_4k = step and step > 4000 and ref_step == 4000 and arm_name(sig) == arm_name(ref)
                equal_budget = step and step == ref_step and sig["architecture"] == "tree" and ref_name != name and same_depth
                if equal_budget and not common_recipe(sig["adaptation"], ref["adaptation"]):
                    raise ValueError("Different training recipes for a matched budget")
                if own_4k or equal_budget:
                    pairs[f"{name} - {ref_name}"] = contrast(outcomes, reference, tasks)
        return dict(n=n, results=stats, comparisons=pairs)

    if a.freeze:
        budget = getattr(a, "budget", 4000)
        required = {"tree16", "flat16", "fm10", "fm5", "fm2", "fm1", "fm10_adapt"}
        fast_adapt = budget == 30000 or getattr(a, "fast_adapt", False)
        if fast_adapt:
            required.add("fm1_adapt")
        if selection or not a.timing or n != 100 or not required <= runs.keys():
            raise ValueError(f"Freeze requires complete dev100 reports and timings for {', '.join(sorted(required))}")
        paths = a.timing if isinstance(a.timing, list) else [a.timing]
        timings = [read(p) for p in paths]
        anchor = runs["fm10"][0]
        anchors = {}
        for path, timing in zip(paths, timings, strict=True):
            if (timing["status"] != "completed"
                    or not compatible_env(timing["environment"], env, separate_timing=True)
                    or not compatible_env(timing["environment"], timings[0]["environment"])
                    or timing.get("observation_sha256") != timings[0].get("observation_sha256")):
                raise ValueError("Different timing environment or input bank")
            matches = [r for r in timing["results"] if r["policy"] == anchor and r["report"] == runs["fm10"][2]]
            if len(matches) != 1 or (len(timings) > 1 and not timing.get("observation_sha256")):
                raise ValueError("Separate timing batches need the same FM-10 anchor")
            p50 = matches[0]["plan_ms"]["p50"]
            if not math.isfinite(p50) or p50 <= 0:
                raise ValueError("Invalid FM-10 timing anchor")
            anchors[str(path)] = p50
        spread = 100 * (max(anchors.values()) - min(anchors.values())) / min(anchors.values())
        timing_stability = dict(fm10_p50_ms=anchors, spread_pct=spread, review_threshold_pct=5.,
                                needs_review=spread > 5.)
        if timing_stability["needs_review"]:
            print(f"FM-10 p50 spread is {spread:.2f}% across timing series. Recheck timing before interpretation.", flush=True)
        primary = runs["tree16"][0]["adaptation"]
        for k, (sig, _, checksum) in runs.items():
            match = matched_timings(timings, env, sig, checksum)
            if not match or (len(match) > 1 and k != "fm10"):
                raise ValueError(f"Missing or duplicated timing for {k}")
            row = match[0]
            stats[k].update(plan_ms=row["plan_ms"], ten_ms=row["ten_ms"], p50=row["plan_ms"]["p50"])
            if k not in ("fm10","fm5","fm2","fm1"):
                recipe = sig["adaptation"]
                if any(recipe[key] != primary[key] for key in primary if key not in ("shared_init", "continuation")):
                    raise ValueError("Different adaptation schedules")
                if recipe["steps"] != budget or recipe["step"] != budget or recipe["overfit"]:
                    raise ValueError("Primary comparison uses matched final snapshots")
                origin = recipe.get("continuation")
                expected = primary.get("continuation")
                if budget == 30000 and (not origin or not expected or origin.get("step") != 4000
                                        or origin.get("batches") != expected.get("batches")):
                    raise ValueError("Expected a shared 4k prefix for the continued arms")
        if fast_adapt and runs["fm1_adapt"][0]["weights"] != runs["fm10_adapt"][0]["weights"]:
            raise ValueError("Adapted FM-1 and FM-10 must use the same control weights")
        fast = ["fm5","fm2","fm1"]
        eligible = [k for k in fast if stats[k]["successes"] >= stats["fm10"]["successes"]-3]
        best = (min(eligible, key=lambda k:stats[k]["p50"]) if eligible else
                min(fast, key=lambda k:(-stats[k]["successes"], stats[k]["p50"])))
        chosen = [runs[k][0] for k in ("fm10","tree16","flat16","fm10_adapt",best)]
        if a.early:
            options = [d for d in (6,10) if (f"tree{d}" in stats and f"flat{d}" in stats
                       and stats[f"tree{d}"]["p50"] <= .85 * stats["tree16"]["p50"]
                       and stats[f"tree{d}"]["successes"] >= stats["tree16"]["successes"]-3)]
            if options:
                best_depth = min(options, key=lambda d: stats[f"tree{d}"]["p50"])
                chosen.extend(runs[f"{arch}{best_depth}"][0] for arch in ("tree", "flat"))
        if fast_adapt:
            chosen.append(runs["fm1_adapt"][0])
        result = dict(policies=chosen, dev=stats, fast=best, within_margin=bool(eligible), budget=budget,
                      timing=sha(paths[0]), timings=[sha(p) for p in paths], environment=env,
                      timing_stability=timing_stability,
                      timing_environment=timings[0]["environment"], dev_states=[[k[0],k[4]] for k in keys],
                      criterion=dict(noninferiority_lower_gt_pp=-3., draws=20000, seed=42, correction="Holm"))
        grid_paths = getattr(a, "best_grid", None)
        early_groups = [(step, depths, paths) for step, depths, paths in (
            (12000, (10, 16), getattr(a, "early12", None)),
            (24000, (6, 10, 16), getattr(a, "early24", None)),
        ) if paths]
        if early_groups and (budget != 30000 or not grid_paths):
            raise ValueError("Early exits at 12k and 24k are secondary groups of the 30k confirmation")
        if grid_paths:
            if budget != 30000:
                raise ValueError("Joint confirmation requires the 30k fixed budget")
            best_arms, grid, grid_env, grid_keys = best_candidates(grid_paths, bank)
            if not compatible_env(env, grid_env) or keys != grid_keys or any(
                    grid[name][budget]["policy"] != runs[name][0] or grid[name][budget]["sha256"] != runs[name][2]
                    for name in FULL_ADAPTATIONS):
                raise ValueError("Best-checkpoint selection and fixed-budget reports differ")
            best_groups = {name: runs[name][0] for name in ("fm10", best)}
            if fast_adapt:
                best_groups["fm1_adapt"] = runs["fm1_adapt"][0]
            result["groups"] = {"fixed_budget": {arm_name(sig): sig for sig in chosen.copy()},
                                "best_dev100": best_groups}
            result["primary_group"] = "fixed_budget"
            result["primary_references"] = ["fm10", "fm10_adapt", best]
            if fast_adapt:
                result["primary_references"].append("fm1_adapt")
            result["best_grid"] = {name: {str(step): row for step, row in g.items()} for name, g in grid.items()}
            result["best_rule"] = "max dev100 successes, then earliest checkpoint"
            for step, depths, early_paths in early_groups:
                group = f"early{step // 1000}"
                early_runs, early_env, early_keys = checked(early_paths, bank, None)
                if (set(early_runs) != {f"tree{depth}" for depth in depths}
                        or not compatible_env(env, early_env) or early_keys != keys):
                    raise ValueError(f"{group.capitalize()} requires Tree exits {depths} on the same dev100 bank")
                full, _, full_checksum = early_runs["tree16"]
                pinned = grid["tree16"][step]
                if (full != pinned["policy"] or full_checksum != pinned["sha256"]
                        or any(early_runs[f"tree{depth}"][0] != dict(full, depth=depth) for depth in depths)):
                    raise ValueError(f"{group.capitalize()} exits must use the exact Tree {step} weights from the dev grid")
                controls = ("fm10", "fm1" if step == 24000 else best, "fm10_adapt", "fm1_adapt")
                early_group = result["groups"][group] = {name: runs[name][0] for name in controls}
                for sig in early_group.values():
                    if sig not in chosen:
                        chosen.append(sig)
                for name, (sig, outcomes, checksum) in early_runs.items():
                    matches = matched_timings(timings, env, sig, checksum)
                    if not matches:
                        raise ValueError(f"Missing timing for {group} {name}")
                    row = matches[0]
                    stats[report_name(sig, True)] = dict(policy=sig, successes=sum(outcomes), sha256=checksum,
                                                         plan_ms=row["plan_ms"], ten_ms=row["ten_ms"])
                    early_group[name] = sig
                    if sig not in chosen:
                        chosen.append(sig)
            for name, entry in best_arms.items():
                sig = entry["policy"]
                best_groups[name] = sig
                if sig in chosen:
                    continue
                match = matched_timings(timings, env, sig, entry["sha256"])
                if len(match) != 1:
                    raise ValueError(f"Missing or duplicated timing for selected {name} step {entry['step']}")
                chosen.append(sig)
                stats[report_name(sig, True)] = dict(entry, plan_ms=match[0]["plan_ms"], ten_ms=match[0]["ten_ms"])
        return result
    if selection:
        for result in stats.values():
            timing = next((r for r in selection["dev"].values() if r["policy"] == result["policy"]), None)
            if timing:
                result.update(plan_ms=timing["plan_ms"], ten_ms=timing["ten_ms"])
    if groups:
        tables = {}
        for group, signatures in groups.items():
            arms = {name: report_name(sig, True) for name, sig in signatures.items()}
            primary = group == selection.get("primary_group", "fixed_budget")
            early_leads = {"early12": "tree10", "early24": "tree6"}
            left, pairs = table_comparisons(runs, tasks, arms, primary=primary,
                                            left=early_leads.get(group),
                                            primary_refs=selection.get("primary_references", ("fm10", "flat16")))
            if group == "early24":
                for control in ("fm10", "fm1", "fm10_adapt", "fm1_adapt"):
                    pairs[f"tree10_vs_{control}"] = dict(
                        contrast(runs[arms["tree10"]][1], runs[arms[control]][1], tasks),
                        left="tree10", right=control, role="secondary")
            tables[group] = dict(left=left, role="primary" if primary else "secondary",
                                 comparisons=pairs, results={name: stats[key] for name, key in arms.items()})
        return dict(n=n, results=stats, comparisons={f"{group}/{name}": row for group, table in tables.items()
                                                     for name, row in table["comparisons"].items()},
                    confirm=True, tables=tables, timing_stability=selection.get("timing_stability"))
    left, pairs = table_comparisons(runs, tasks, {name: name for name in runs})
    return dict(n=n, results=stats, left=left, comparisons=pairs, confirm=bool(selection))


def export(args, data):
    from robomimic_measurements import save_csv
    from smolvla_prepare import write

    out = args.artifacts
    out.mkdir(parents=True, exist_ok=False)
    plan = read(args.selection) if args.selection else dict(bank_sha256=sha(args.bank), selection_bank="dev")
    write(out / "plan.json", plan)
    timing_paths = args.timing or []
    timings = [read(path) for path in timing_paths]
    if any(t["status"] != "completed" for t in timings):
        raise ValueError("Use only completed timing reports")
    inventory = []
    lines = ["# SmolVLA LIBERO-Long", "", "| Policy | Updates | Successes | SR | Plan p50 | Plan p95 |",
             "|---|---:|---:|---:|---:|---:|"]
    for label, r in data["results"].items():
        sig = r["policy"]
        step = sig.get("adaptation", {}).get("step", 0)
        matched_time = [row["plan_ms"] for t in timings for row in t["results"]
                        if row["policy"] == sig and row["report"] == r["sha256"]]
        latency = r.get("plan_ms", matched_time[0] if matched_time else {})
        inventory.append(dict(policy=label, step=step, depth=sig["depth"], fm_steps=sig["steps"], seed=sig["seed"],
                              successes=r["successes"], episodes=data["n"], sr_pp=100 * r["sr"],
                              weights_sha256=sig["weights"], report_sha256=r["sha256"],
                              p50_ms=latency.get("p50"), p95_ms=latency.get("p95")))
        lines.append(f"| {label} | {step} | {r['successes']}/{data['n']} | {100 * r['sr']:.2f}% | "
                     f"{latency.get('p50', '—')} | {latency.get('p95', '—')} |")
    for group, table in data.get("tables", {}).items():
        lines.extend(("", f"## {group.replace('_', ' ').title()} ({table['role']})", "",
                      "| Policy | Updates | Successes | SR | Plan p50 | Plan p95 |", "|---|---:|---:|---:|---:|---:|"))
        for label, row in table["results"].items():
            step = row["policy"].get("adaptation", {}).get("step", 0)
            ms = row.get("plan_ms", {})
            lines.append(f"| {label} | {step} | {row['successes']}/{data['n']} | {100 * row['sr']:.2f}% | "
                         f"{ms.get('p50', '—')} | {ms.get('p95', '—')} |")
    if stability := data.get("timing_stability"):
        note = " Review the timings before interpreting latency." if stability["needs_review"] else ""
        lines.extend(("", f"FM-10 median plan latency spread across timing series is {stability['spread_pct']:.2f}%.{note}"))
    (out / "results.md").write_text("\n".join(lines) + "\n")
    save_csv(out / "inventory.csv", inventory)
    save_csv(out / "paired.csv", [dict(contrast=k, **v) for k, v in data["comparisons"].items()])
    with (out / "episodes.jsonl").open("w") as output:
        for path in args.reports:
            result = read(path)
            sig = result["plan"]["policy"]
            for row in result["episodes"]:
                output.write(json.dumps(dict(policy=report_name(sig, args.by_step or bool(plan.get("groups"))),
                                             weights_sha256=sig["weights"], **row)) + "\n")
    if timings:
        write(out / "latency.json", {str(path): t for path, t in zip(timing_paths, timings)})


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--bank", type=Path, required=True)
    p.add_argument("--reports", type=Path, nargs="+", required=True)
    p.add_argument("--timing", type=Path, nargs="+")
    p.add_argument("--budget", type=int, choices=(4000,30000), default=4000)
    p.add_argument("--by-step", action="store_true")
    p.add_argument("--select-best", action="store_true")
    p.add_argument("--best-grid", type=Path, nargs="+")
    p.add_argument("--fast-adapt", action="store_true")
    p.add_argument("--selection", type=Path)
    p.add_argument("--freeze", action="store_true")
    p.add_argument("--early", action="store_true")
    p.add_argument("--early12", type=Path, nargs=2, metavar=("TREE10_DEV", "TREE16_DEV"))
    p.add_argument("--early24", type=Path, nargs=3, metavar=("TREE6_DEV", "TREE10_DEV", "TREE16_DEV"))
    p.add_argument("--artifacts", type=Path)
    p.add_argument("--out", type=Path, required=True)
    args = p.parse_args()
    if args.artifacts and args.freeze:
        p.error("Export dev or confirmation results after the selection has been frozen")
    result = analyze(args)
    immutable(args.out, result)
    if args.artifacts:
        export(args, result)
