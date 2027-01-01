"""Rebuild the paired development-set comparison from the four recorded audits."""
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parent


def read(path):
    return json.loads(path.read_text())


def summarize(r):
    stable = r["stable"]
    events = stable["by_direction"]
    hold = stable["hold_consistency"]
    early = {name: [dt for dt in changes["close"] if -40 <= dt < -8]
             for name, changes in r["offsets_40"].items()}
    return dict(close=events["close"], release=events["open"],
                early_close={k: v for k, v in early.items() if v},
                hold_correct=hold["consistent_commands"], hold_total=hold["reviewed_commands"],
                premature_open_episodes=stable["premature_release"]["episodes"],
                premature_open_count=sum(len(v["premature_open_indices"]) for v in hold["per_episode"].values()),
                accepted_width={k: v["accepted_tick"] for k, v in r["crossings"].items()},
                release_anticipated=r["crossings"]["open"]["forecast_t_minus8"])


def main():
    base = ROOT.parent / "stack_cans_grip_refit_2027-01-01"
    ref = read(base / "audit.json")
    bank = read(base / "fit.json")
    traces = read(ROOT / "traces.json")
    results = {}
    for variant, folder in (("v1", base), ("v2", ROOT/"v2"), ("v3", ROOT/"v3"), ("v4", ROOT/"v4")):
        audit, fit, smoke = [read(folder / f"{key}.json") for key in ("audit", "fit", "smoke")]
        for key in ("cache", "split", "parent", "labels", "edits", "train_windows", "dev_windows"):
            if fit[key] != bank[key]:
                raise ValueError((variant, key))
        for key in ("limits_sha256", "parent", "budget_ms", "moving_windows", "full_windows", "all_windows"):
            if audit[key] != ref[key]:
                raise ValueError((variant, key))
        if not (fit["parent"] == audit["parent"] and fit["reload_verified"]
                and smoke["checkpoint"] == audit["head"] == fit["best"] and smoke["joints_exact"]
                and smoke["recorded_samples"] == 16 and smoke["commands_published"] == 0):
            raise ValueError(variant)
        result = results[variant] = {}
        for depth, data in audit["depths"].items():
            if data["original"] != ref["depths"][depth]["original"]:
                raise ValueError((variant, depth))
            result[depth] = summarize(data["refit"])
        if len(traces) != 8:
            raise ValueError("Incomplete traces")
        r = audit["depths"]["8"]["refit"]
        for name, trace in traces.items():
            for kind, t in zip(("close", "open"), trace["events"]):
                changes = trace[variant]["changes"]
                observed = [i-t for i, k in changes if k == kind and abs(i-t) <= 40]
                if observed != r["offsets_40"][name][kind]:
                    raise ValueError((variant, name, kind))
    (ROOT/"comparison.json").write_text(json.dumps(results, indent=2) + "\n")


if __name__ == "__main__":
    main()
