"""Report two exploratory L6 contrasts from the unchanged confirm300 freeze."""
import argparse
from pathlib import Path

from smolvla_analyze import checked, contrast, matched_timings
from smolvla_prepare import read, sha
from robomimic_can_replay import write_json


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--reports", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    root = args.reports
    frozen = root / "selection_30k.json"
    bank, selection = read(root / "bank.json"), read(frozen)
    confirm = root / "confirm_30k"
    reports = [p for p in sorted(confirm.glob("*.json")) if p.name != "summary.json"]
    records, env, keys = checked(reports, bank, selection, by_step=True)
    if len(keys) != 300:
        raise ValueError("Expected the complete confirm300 bank")
    names = dict(tree="tree6_30000", flat="flat6_30000", long_fm="fm10_adapt_4000", fast_fm="fm1_adapt_30000")
    timing_paths = sorted(p for p in root.glob("timing*.json") if p.name not in {
        "timing_transfer_early24.json"} and not p.name.endswith(".reference.json"))
    timings = {p: read(p) for p in timing_paths}
    arms, outcomes = {}, {}
    for name, prefix in names.items():
        key, = (key for key in records if key.startswith(prefix + "_"))
        policy, outcomes[name], report_sha = records[key]
        candidates = [(p, timing, row) for p, timing in timings.items() for row in timing["results"]
                      if row["policy"] == policy]
        timing_path, timing, match = candidates[0]
        if len(candidates) != 1 or not matched_timings([timing], env, policy, match["report"]):
            raise ValueError(f"Ambiguous or unverified timing for {key}")
        anchor, = (row for row in timing["results"] if row["policy"]["architecture"] == "fm"
                   and row["policy"]["steps"] == 10 and not row["policy"].get("adaptation"))
        arms[name] = dict(policy=key, report_sha256=report_sha, weights_sha256=policy["weights"],
                          successes=sum(outcomes[name]), plan_ms=match["plan_ms"], timing=timing_path.name,
                          timing_sha256=sha(timing_path), fm10_anchor_ms=anchor["plan_ms"],
                          processes=timing["processes"])
    paired = {name: contrast(outcomes["tree"], outcomes[name], [key[0] for key in keys])
              for name in ("long_fm", "fast_fm")}
    previous = 0.0
    for rank, pair in enumerate(sorted(paired.values(), key=lambda p: p["p_exact"])):
        previous = max(previous, min(1., (len(paired) - rank) * pair["p_exact"]))
        pair["p_holm"] = previous
    for name, row in paired.items():
        assert row["wins"] - row["losses"] == arms["tree"]["successes"] - arms[name]["successes"]
        row["p50_speedup"] = arms[name]["plan_ms"]["p50"] / arms["tree"]["plan_ms"]["p50"]
    write_json(args.out, dict(selection_sha256=sha(frozen), role="exploratory_after_confirm", arms=arms,
                              paired=paired, timing_stability=read(confirm / "summary.json")["timing_stability"]))


if __name__ == "__main__":
    main()
