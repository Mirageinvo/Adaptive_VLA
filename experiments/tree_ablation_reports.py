"""Join measured resource costs to the exact policies in a study analysis."""
from collections import defaultdict
from pathlib import Path

from smolvla_prepare import read, sha, write
from tree_ablation_statistics import write_table


def resources(profiles, timings, output):
    costs, raw = [], []
    anchors = defaultdict(list)
    for path in map(Path, profiles):
        row = read(path)
        if row["status"] != "completed":
            raise ValueError(f"Incomplete profile {path}")
        sig = row["policy"]
        costs.append(dict(kind="profile", path=str(path.resolve()), sha256=sha(path), suite=row["suite"],
                          section=row["section"], gpu=row["gpu"], gpu_uuid=row.get("gpu_uuid"),
                          weights=sig.get("weights", row.get("weights_sha256")),
                          depth=sig.get("depth", sig.get("exit_depth")), estimated_flops=row["estimated_flops"],
                          **row["vram_bytes"]))
    for path in map(Path, timings):
        row = read(path)
        if row["status"] != "completed" or not (row.get("samples") or row.get("results")) or row.get("needs_review"):
            raise ValueError(f"Incomplete or disputed timing {path}")
        raw.append(dict(path=str(path.resolve()), sha256=sha(path), report=row))
        if "results" in row:
            anchor = row["results"][0]
            sig = anchor["policy"]
            if sig["architecture"] != "fm" or sig["steps"] != 10 or "adaptation" in sig:
                raise ValueError(f"{path}: the timing series must start with native FM-10")
            key = (row["environment"]["uuid"], row["observation_sha256"], sig["weights"])
            anchors[key].append(anchor["plan_ms"]["p50"])
            for policy in row["results"]:
                sig = policy["policy"]
                costs.append(dict(kind="timing", path=str(path.resolve()), sha256=sha(path), suite="smolvla",
                                  gpu=row["environment"]["gpu"], gpu_uuid=row["environment"]["uuid"],
                                  weights=sig["weights"], depth=sig["depth"], p50_ms=policy["plan_ms"]["p50"],
                                  p95_ms=policy["plan_ms"]["p95"], window_p50_ms=policy["ten_ms"]["p50"]))
        else:
            for label, policy in row["policies"].items():
                stats = row["latency_ms"][label]
                costs.append(dict(kind="timing", path=str(path.resolve()), sha256=sha(path), suite="square",
                                  gpu=row["gpu"], gpu_uuid=row["gpu_uuid"], weights=policy["weights_sha256"],
                                  depth=policy["depth"], p50_ms=stats["plan_ms"]["p50"], p95_ms=stats["plan_ms"]["p95"],
                                  window_p50_ms=stats["eight_calls_ms"]["p50"]))
    write_table(output / "cost.csv", costs)
    if raw:
        stability = [dict(gpu_uuid=key[0], observations=key[1], weights=key[2], anchor_p50_ms=values,
                          spread=max(values) / min(values) - 1) for key, values in anchors.items()]
        write(output / "latency_raw.json", dict(reports=raw, anchor_stability=stability))
        if any(row["spread"] > .05 for row in stability):
            raise ValueError("Native FM-10 median spread exceeds 5% on a common GPU and observation bank")
    return costs


def figures(policies, contrasts, costs, output):
    if not policies:
        return
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    output.mkdir(parents=True, exist_ok=True)
    groups = defaultdict(list)
    for policy in policies:
        groups[policy["suite"], policy["bank"], policy["depth"]].append(policy)
    for (suite, bank, depth), rows in groups.items():
        if depth != (6 if suite == "smolvla" else 24):
            continue
        chart, (left, right) = plt.subplots(1, 2, figsize=(10, 4), layout="constrained")
        arms = ("R", "J4", "T", "F16") if suite == "smolvla" else ("S00", "S10", "S01", "S11", "CL", "CU")
        for seed in (101, 102):
            chosen = [row for row in rows if row["seed"] == seed]
            left.scatter([arms.index(row["arm"]) + (seed - 101.5) * .15 for row in chosen],
                         [100 * row["successes"] / row["n"] for row in chosen], label=f"Seed {seed}")
        left.set(xticks=range(len(arms)), xticklabels=arms, ylabel="Success rate (%)", ylim=(0, 102))
        left.legend(loc="best")
        paired = [row for row in contrasts if (row["suite"], row["bank"], row["depth"]) == (suite, bank, depth)]
        for i, row in enumerate(paired):
            right.hlines(i, row["ci95_low_pp"], row["ci95_high_pp"])
            right.scatter(row["delta_pp"], i)
        right.axvline(0, color="0.75", linestyle="--")
        right.set(yticks=range(len(paired)), yticklabels=[row["contrast"] for row in paired], xlabel="Paired ΔSR (pp, 95% CI)")
        chart.suptitle(f"{suite} · {bank} · L{depth}")
        chart.savefig(output / f"{suite}_{bank}_L{depth}.png", dpi=180)
        plt.close(chart)

    tradeoffs = defaultdict(list)
    for row in policies:
        for cost in costs:
            if (cost["suite"], cost["weights"], cost["depth"]) == (row["suite"], row["weights"], row["depth"]):
                metric = "p50_ms" if cost["kind"] == "timing" else "estimated_flops"
                section = cost.get("section", "plan")
                tradeoffs[row["suite"], row["bank"], cost["gpu_uuid"], cost["gpu"], metric, section].append((row, cost[metric]))
    for (suite, bank, uuid, gpu, metric, section), rows in tradeoffs.items():
        chart, ax = plt.subplots(layout="constrained")
        for row, cost in rows:
            sr = 100 * row["successes"] / row["n"]
            ax.scatter(cost, sr)
            ax.annotate(f'{row["arm"]}/{row["seed"]} L{row["depth"]}', (cost, sr), xytext=(4, 4), textcoords="offset points")
        ax.set(title=f"{suite} · {bank} · {gpu}", ylabel="Success rate (%)",
               xlabel="Median plan latency (ms)" if metric == "p50_ms" else f"Estimated {section} FLOPs per plan")
        chart.savefig(output / f"tradeoff_{suite}_{bank}_{uuid}_{metric}_{section}.png", dpi=180)
        plt.close(chart)
