"""Pair joint Tree execution audits with the six verified offline dev replays."""
from argparse import ArgumentParser
import json
from pathlib import Path

import numpy as np

from .data import sha256_file, write_new_json
from .piper_control import Limits
from .piper_execution_optimizer import limited_gripper_widths
from .piper_grip_audit import grip_crossing, tree_width_references
from .protocol import EXECUTE, FREQUENCY_HZ


def read(path):
    return json.loads(path.read_text())


def paired_errors(replays, scope):
    """Resample demonstrations jointly, retaining the command-weighted MAE estimand."""
    anchor = "tree_L8"
    keys = sorted(replays[anchor]["per_episode"])
    counts = np.asarray([replays[anchor]["per_episode"][k][scope]["commands"] for k in keys])
    rng = np.random.default_rng(814)
    draws = rng.integers(0, len(keys), (20000, len(keys)))
    denominators = counts[draws].sum(axis=1)
    valid = denominators > 0
    if not valid.any():
        raise ValueError("No commands in the selected subset")
    means = {}
    for arm, report in replays.items():
        episodes = report["per_episode"]
        if sorted(episodes) != keys or [episodes[k][scope]["commands"] for k in keys] != counts.tolist():
            raise ValueError("Different episodes or movement masks in paired dev replays")
        values = np.asarray([episodes[k][scope]["mean_joint_mae_rad"] if n else 0.
                             for k, n in zip(keys, counts, strict=True)], dtype=float)
        if not np.isclose(np.average(values, weights=counts), report["metrics"][scope]["mean_joint_mae_rad"],
                          atol=1e-7):
            raise ValueError("Per-episode errors disagree with full dev")
        means[arm] = values
    contrasts = {}
    for arm, values in means.items():
        if arm == anchor:
            continue
        diff = means[anchor] - values
        estimates = (counts * diff)[draws].sum(axis=1)[valid] / denominators[valid]
        contrasts[arm] = dict(delta_rad=float(np.average(diff, weights=counts)),
                              ci95_rad=np.percentile(estimates, [2.5, 97.5]).tolist(),
                              lower_error_episodes=int(np.sum((counts > 0) & (diff < 0))))
    return dict(commands=int(counts.sum()), eligible_episodes=int(np.count_nonzero(counts)),
                valid_draws=int(valid.sum()), tree_L8_minus=contrasts)


def event_detail(row, trace, limits):
    """Compare the annotated width anchor to the feedback position at plan start."""
    event = next(e for e in trace["events"] if e["action_index"] == row["action_index"]
                 and e["direction"] == row["direction"])
    signal = np.asarray(event["probabilities"])
    start = row["offset"] - event["first_index"]
    initial = row["initial_width_mm"] / 1000
    probabilities = signal[start:start + EXECUTE]
    if start < 0 or len(probabilities) != EXECUTE or row["width_before_mm"] != event["width_before_mm"]:
        raise ValueError("Trace does not cover the reviewed event window")
    requested = tree_width_references(probabilities, initial, limits, FREQUENCY_HZ // 2)
    widths = np.r_[initial, limited_gripper_widths(requested["continued_intent"], initial, limits)]
    if grip_crossing(widths, event) != row["width_only_tick"]:
        raise ValueError("Reconstructed width disagrees with recorded crossing")
    feedback = dict(event, width_before_mm=row["initial_width_mm"])
    offset = event["action_index"] - event["first_index"]
    active = signal >= limits.open_probability if row["direction"] == "open" else signal <= limits.close_probability
    after = np.flatnonzero(active[offset:])
    return dict(row, feedback_anchor_tick=grip_crossing(widths, feedback) if row["plan_status"] == "accepted" else None,
                forecast_width_mm=(1000 * widths[1:]).tolist(), r8_probabilities=probabilities.tolist(),
                first_threshold_at_or_after_annotation=int(after[0]) if len(after) else None)


def build(root, *, audit_prefix="audit"):
    summary_path = root / "verified_summary.json"
    summary = read(summary_path)
    source = {name: root / "full_dev" / f"{name}.json" for name in summary["checkpoints"]}
    replays = {name: read(file) for name, file in source.items()}
    for name, replay in replays.items():
        if (replay["status"] != "completed" or replay["partition"] != "dev"
                or replay["metrics"] != summary["policies"][name]
                or dict(checkpoint_id=replay["checkpoint_id"], **replay["paths_verified"]) != summary["checkpoints"][name]
                or replay["evaluation_bank_sha256"] != summary["evaluation_bank_sha256"]):
            raise ValueError(f"Unverified replay {name}")
    result = dict(task=replays["bar"]["task"], dev_windows=summary["windows"], split_sha256=summary["split_sha256"],
                  observation_bank=summary["evaluation_bank_sha256"], checkpoints=summary["checkpoints"],
                  bootstrap="exploratory, 20000 paired dev episode draws, command-weighted, fixed checkpoints",
                  paired={key: paired_errors(replays, key) for key in ("all", "moving")},
                  metrics={}, execution={}, inputs_sha256={file.name: sha256_file(file) for file in source.values()})
    result["inputs_sha256"][summary_path.name] = sha256_file(summary_path)
    for name, scores in summary["policies"].items():
        row = {k: scores[k]["mean_joint_mae_rad"] for k in ("all", "moving")}
        if "gripper_switch_timing" in scores:
            timing = scores["gripper_switch_timing"]
            row.update(events=timing["by_direction"], premature_release=timing["premature_release"])
        result["metrics"][name] = row
    reference = None
    profile = Path(__file__).with_name("piper_dry_run_limits.json")
    limits = Limits.from_mapping(read(profile))
    for depth in (8, 16, 24):
        name = f"tree_L{depth}"
        path = root / f"{audit_prefix}_L{depth}.json"
        audit = read(path)
        result["inputs_sha256"][path.name] = sha256_file(path)
        contract = [audit[key] for key in ("limits_sha256", "reviewed_events_sha256", "windows", "checkpoints",
                                           "velocity")]
        if reference is None:
            reference = contract
            result.update(limits_sha256=audit["limits_sha256"], reviewed_events_sha256=audit["reviewed_events_sha256"],
                          complete_windows=audit["windows"])
            for control in ("expert", "bar"):
                result["execution"][control] = audit["policies"][control]["500"]["optimized"]
        if (audit["replay_summary_sha256"] != sha256_file(summary_path) or audit["limits_sha256"] != sha256_file(profile)
                or (audit["tree_stage"], audit["tree_depth"]) != ("joint", depth)
                or audit["checkpoints"] != {"tree": replays[name]["checkpoint_id"], "bar": replays["bar"]["checkpoint_id"]}
                or contract != reference or audit["split_sha256"] != summary["split_sha256"]
                or audit["reviewed_events_sha256"] != replays[name]["grip_events_sha256"]
                or any(result["execution"][arm] != audit["policies"][arm]["500"]["optimized"]
                       for arm in ("expert", "bar"))):
            raise ValueError(f"Audit and comparison bank disagree at {name}")
        grip = audit["tree_gripper"]
        rows = [event_detail(row, grip["probability_traces"][row["file"]], limits)
                for row in grip["event_windows_500ms"]]
        optimized = audit["policies"]["tree"]["500"]["optimized"]
        for kind in ("open", "close"):
            events = [r for r in rows if r["direction"] == kind]
            counts = optimized["gripper_events"][kind]["counts"]
            if (len(events) != counts["eligible"] or len(events) != result["metrics"][name]["events"][kind]["reviewed"]
                    or sum(r["accepted_crossing_tick"] is not None for r in events) != counts.get("detected", 0)):
                raise ValueError("Per-event records disagree with aggregate counts")
        premature = grip["premature_width"]["500"]["continued_intent"]
        if "crossing_windows" in premature:
            relative = [r["offset"] + tick - r["stable_hold_start"]
                        for r in premature["crossing_windows"] for tick in r["ticks"]]
            premature["crossings_before_settled"] = sum(k < 0 for k in relative)
            premature["crossings_during_carry"] = sum(k >= 0 for k in relative)
        result["execution"][name] = dict(
            optimized, event_windows=rows, premature_width=premature,
            variants={k: v["gripper_events"] for k, v in grip["variants"]["500"].items()},
            by_budget={ms: item["optimized"]["counts"] for ms, item in audit["policies"]["tree"].items()})
    return result


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("--audit-prefix", choices=("audit", "detail"), default="audit")
    parser.add_argument("--out", required=True, type=Path)
    args = parser.parse_args()
    write_new_json(args.out, build(args.root, audit_prefix=args.audit_prefix))


if __name__ == "__main__":
    main()
