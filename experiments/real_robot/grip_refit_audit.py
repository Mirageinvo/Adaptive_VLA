"""Paired offline audit of original and refitted heads, with the unchanged PiPER profile."""
from argparse import ArgumentParser
import json
from pathlib import Path

import h5py
import numpy as np
import torch

from .data import sha256_file, write_new_json
from .grip_refit import load_bank, restore
from .grip_refit_cache import DEPTHS
from .offline import grip_changes, timing_summary
from .piper_control import Limits, checked_measurement, check_targets
from .piper_execution_audit import Metrics, pad
from .piper_execution_optimizer import optimized_prefix, limited_gripper_widths
from .piper_feasibility import reconstruct_velocities
from .piper_grip_audit import grip_crossing, tree_width_references
from .piper_trajectory import MotionRejected


def audit_prefix(stats, joints, probabilities, measured, velocity, expert, events, t, limits):
    goals = tree_width_references(probabilities[:8], measured[6], limits, 15)["continued_intent"]
    desired = np.column_stack((pad(joints[:8], 15), goals))
    widths = limited_gripper_widths(goals, measured[6], limits)
    reference = desired.copy()
    reference[:, 6] = widths
    reference[8:, 6] = widths[7]
    try:
        check_targets(joints, limits.lower[:6], limits.upper[:6], "H20")
        in_bounds = True
    except MotionRejected:
        in_bounds = False
    try:
        checked_measurement(measured, limits)
        commands = optimized_prefix(desired, measured, velocity, limits)
        reason = "accepted"
    except MotionRejected as error:
        reason, commands = error.reason, None
    selected = [e for e in events if t <= e["action_index"] < t+8]
    stats.add(reason, commands, reference, measured, expert, selected, t, in_bounds)
    return reason, commands, widths


def crossing_details(event, p, start, measured, result, limits):
    reason, commands, widths = result
    hit = p[:8] >= limits.open_probability if event["direction"] == "open" else p[:8] <= limits.close_probability
    cross = grip_crossing(np.r_[measured[6], widths], event)
    return dict(event=event["action_index"], start=start, p_open=p.tolist(), status=reason,
                first_intent=int(np.argmax(hit)) if hit.any() else None, width_tick=cross,
                accepted_tick=cross if commands is not None else None)


def summary(events):
    return {field: sum(e[field] is not None for e in events.values())
            for field in ("first_intent", "width_tick", "accepted_tick", "forecast_t_minus8", "first_after_t")}


@torch.no_grad()
def audit(root, bank, fit, profile, published):
    meta = json.loads((bank / "manifest.json").read_text())
    train = json.loads((fit / "fit.json").read_text())
    if (train["cache"] != sha256_file(bank / "manifest.json") or not train["reload_verified"]
            or train["parent"] != meta["parent"] or train["labels"] != meta["labels"]
            or meta["events"] != published["reviewed_events_sha256"]
            or sha256_file(profile) != published["limits_sha256"] or meta["split"] != published["split_sha256"]):
        raise ValueError("Inconsistent parent, split, annotations, fit or profile")
    limits = Limits.from_mapping(json.loads(profile.read_text()))
    heads = [restore(fit / "best.pt", train["best"], meta["parent"], d, "cpu", task=meta["task"], split=meta["split"]) for d in DEPTHS]
    names = ("original", "refit")
    storage = {(d, arm): dict(metrics=Metrics(), replay={}, open={}, close={}, changes={})
               for d in DEPTHS for arm in names}
    directions = {d: [] for d in DEPTHS}
    references, holds = {}, {}
    complete = total = 0
    for name, info, row in load_bank(bank):
        if info["partition"] != "dev":
            continue
        if sha256_file(root / name) != info["episode_hash"]:
            raise ValueError("Wrong demonstration")
        with h5py.File(root / name) as episode:
            q = episode["observations/qpos"][:, 7:].astype(float)
            v = reconstruct_velocities(q, episode["timestamps"][:, 5])
            target = episode["action"][:, 7:].astype(float)
        refs = references[name] = row["events"]
        holds[name] = row["hold"]
        index = {t: i for i, t in enumerate(row["starts"])}
        starts = list(range(0, len(q), 8))
        total += len(starts)
        complete += len(range(0, len(q)-19, 8))
        for j, d in enumerate(DEPTHS):
            old = row["logits"][:, j]
            new = heads[j](row["x"][:, j], old)
            if not torch.isfinite(new).all():
                raise ValueError("Non-finite intent")
            signals = [x.sigmoid().numpy().astype(float) for x in (old, new)]
            for tag, signal in zip(names, signals):
                block = storage[d, tag]
                block["replay"][name] = [dict(grip=signal[[index[t] for t in starts], :8].ravel()[:len(q)])]
                # Also expose switches outside the +/-8 matching window.
                trace = block["replay"][name][0]["grip"]
                changes = grip_changes(trace, "open_probability")
                block["changes"][name] = {}
                for event in refs:
                    at, kind = event["action_index"], event["direction"]
                    offsets = [i-at for i, direction in changes if direction == kind and abs(i-at) <= 40]
                    block["changes"][name][kind] = offsets
            for t in range(0, len(q)-19, 8):
                i = index[t]
                joints = row["joints"][i, j].numpy().astype(float)
                original = None
                for tag, signal in zip(names, signals):
                    block = storage[d, tag]
                    outcome = audit_prefix(block["metrics"], joints, signal[i], q[t], v[t],
                                           target[t:t+8], refs, t, limits)
                    if tag == "original":
                        original = outcome
                        goal = target[t+7, :6] - q[t, :6]
                        if outcome[1] is not None and np.max(np.abs(goal)) > .01:
                            move = outcome[1][-1, :6] - q[t, :6]
                            if np.max(np.abs(move)) >= .001:
                                close, release = (event["action_index"] for event in refs)
                                phase = ("approach" if t < close else "carry" if t < release else "retract")
                                directions[d].append(dict(file=name, start=t, phase=phase,
                                                          raw_opposite=bool((joints[7, :6] - q[t, :6]) @ goal < 0),
                                                          opposite=bool(move @ goal < 0)))
                    elif outcome[0] != original[0] or (outcome[1] is not None and
                            not np.array_equal(outcome[1][:, :6], original[1][:, :6])):
                        raise ValueError("Changed acceptance or optimized arm commands")
                    for e in refs:
                        at, kind = e["action_index"], e["direction"]
                        if not t <= at < t+8:
                            continue
                        detail = crossing_details(e, signal[i], t, q[t], outcome, limits)
                        earlier = signal[index[at-8]]
                        direct = np.array([signal[index[at+k], 0] for k in range(9)])
                        for field, p in (("forecast_t_minus8", earlier), ("first_after_t", direct)):
                            hit = p >= limits.open_probability if kind == "open" else p <= limits.close_probability
                            detail[field] = int(np.argmax(hit)) if hit.any() else None
                        detail.update(earlier_p_open=earlier.tolist(), successive_p0=direct.tolist())
                        block[kind][name] = detail
        print("audited", name, complete, flush=True)
    if (complete, total) != (published["complete_windows"], published["dev_windows"]):
        raise ValueError("Different evaluation bank")
    out = dict(full_windows=complete, all_windows=total, limits_sha256=sha256_file(profile), budget_ms=500,
               parent=train["parent"], head=train["best"], moving_windows=directions, depths={})
    for (d, tag), data in storage.items():
        sim = data["metrics"].report()
        events = timing_summary(data["replay"], references, hold_intervals=holds)
        if tag == "original":
            key = f"tree_L{d}"
            prior = published["execution"][key]
            if (published["checkpoints"][key]["checkpoint_id"] != meta["parent"]
                    or sim["paired_direction"] != prior["paired_direction"]
                    or events["by_direction"] != published["metrics"][key]["events"]
                    or events["premature_release"] != published["metrics"][key]["premature_release"]):
                raise ValueError(f"Could not reproduce original L{d} replay")
        out["depths"].setdefault(d, {})[tag] = dict(optimized=sim, stable=events, offsets_40=data["changes"],
                crossings={k: summary(data[k]) for k in ("open", "close")},
                episodes={k: data[k] for k in ("open", "close")})
    return out


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    for name in ("root", "bank", "fit", "published", "out"):
        parser.add_argument(name, type=Path)
    args = parser.parse_args()
    path = Path(__file__).with_name("piper_dry_run_limits.json")
    write_new_json(args.out, audit(args.root, args.bank, args.fit, path, json.loads(args.published.read_text())))
