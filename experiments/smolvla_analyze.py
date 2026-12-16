"""Freeze LIBERO-Long dev choices and compare paired outcomes."""
import argparse
import math
from pathlib import Path

import numpy as np

from smolvla_eval import compatible_env, identity
from smolvla_prepare import digest, immutable, read, sha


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
    return dict(wins=wins, losses=losses, both=int(sum(a))-wins, neither=len(a)-int(sum(a))-losses,
                delta_pp=float(diff.mean()*100), ci95_pp=np.percentile(boot, [2.5, 97.5]).tolist(), p_exact=p)


def checked(paths, bank, selection):
    split = "confirm" if selection else "dev"
    records = {}
    env = keys = None
    for path in paths:
        report = read(path)
        plan, episodes = report["plan"], report["episodes"]
        sig = plan["policy"]
        name = sig["architecture"] + str(sig["steps"] or sig["depth"])
        if sig["architecture"] == "fm" and sig.get("adaptation"):
            name += "_adapt"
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


def analyze(a):
    bank = read(a.bank)
    selection = read(a.selection) if a.selection else None
    runs, env, keys = checked(a.reports, bank, selection)
    n = len(keys)
    tasks = [k[0] for k in keys]
    stats = {k:dict(sr=sum(v)/n, successes=sum(v), sha256=checksum, policy=sig,
                    task_successes=[sum(x for x,t in zip(v,tasks) if t==i) for i in range(10)])
             for k,(sig,v,checksum) in runs.items()}
    if "tree16" in runs and "flat16" in runs:
        if runs["tree16"][0]["adaptation"] != runs["flat16"][0]["adaptation"]:
            raise ValueError("Different training recipes or window order")
    if a.freeze:
        if selection or not a.timing or n != 100 or {"tree16","flat16","fm10","fm5","fm2","fm1","fm10_adapt"} != runs.keys():
            raise ValueError("Freeze requires seven dev100 arms and timings")
        timing = read(a.timing)
        if timing["status"] != "completed" or not compatible_env(timing["environment"], env):
            raise ValueError("Different timing environment")
        for k, (sig, _, checksum) in runs.items():
            match, = [r for r in timing["results"] if r["policy"] == sig and r["report"] == checksum]
            stats[k].update(plan_ms=match["plan_ms"], ten_ms=match["ten_ms"], p50=match["plan_ms"]["p50"])
            if k in ("tree16", "flat16", "fm10_adapt"):
                recipe = sig["adaptation"]
                parent = runs["tree16"][0]["adaptation"]
                if any(recipe[key] != parent[key] for key in parent if key != "shared_init"):
                    raise ValueError("Different adaptation schedules")
                if recipe["steps"] != 4000 or recipe["step"] != 4000 or recipe["overfit"]:
                    raise ValueError("Primary comparison uses the final 4k snapshots")

        fast = ["fm5","fm2","fm1"]
        eligible = [k for k in fast if stats[k]["successes"] >= stats["fm10"]["successes"]-3]
        best = (min(eligible, key=lambda k:stats[k]["p50"]) if eligible else
                min(fast, key=lambda k:(-stats[k]["successes"], stats[k]["p50"])))
        chosen = [runs[k][0] for k in ("fm10","tree16","flat16","fm10_adapt",best)]
        if a.early:
            chosen.extend(dict(runs["tree16"][0], depth=d) for d in (6,10))
        return dict(policies=chosen, dev=stats, fast=best, within_margin=bool(eligible), timing=sha(a.timing),
                    environment=env, dev_states=[[k[0],k[4]] for k in keys],
                    criterion=dict(noninferiority_lower_gt_pp=-3., draws=20000, seed=42, correction="Holm"))
    if selection:
        for result in stats.values():
            timing = next((r for r in selection["dev"].values() if r["policy"] == result["policy"]), None)
            if timing:
                result.update(plan_ms=timing["plan_ms"], ten_ms=timing["ten_ms"])
    left = "tree16" if "tree16" in runs else "fm10"
    pairs = {k:contrast(runs[left][1], v[1], tasks) for k,v in runs.items() if k != left}
    if "flat16" in pairs and "fm10" in pairs:
        low, high = sorted(("flat16","fm10"), key=lambda k:pairs[k]["p_exact"])
        pairs[low]["holm"] = min(1., 2*pairs[low]["p_exact"])
        pairs[high]["holm"] = max(pairs[low]["holm"], pairs[high]["p_exact"])
        pairs["fm10"]["lower_gt_minus3"] = pairs["fm10"]["ci95_pp"][0] > -3
    return dict(n=n, results=stats, left=left, comparisons=pairs, confirm=bool(selection))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--bank", type=Path, required=True)
    p.add_argument("--reports", type=Path, nargs="+", required=True)
    p.add_argument("--timing", type=Path)
    p.add_argument("--selection", type=Path)
    p.add_argument("--freeze", action="store_true")
    p.add_argument("--early", action="store_true")
    p.add_argument("--out", type=Path, required=True)
    args = p.parse_args()
    immutable(args.out, analyze(args))
