"""Paired, recorded-observation diagnostics for Stack Cans. Never sends commands."""
import argparse
import json
from itertools import product
from pathlib import Path

import numpy as np

from .data import sha256_file, write_new_json
from .offline import timing_summary
from .piper_intent_labels import summarize as summarize_proxies
from .piper_intent_probe import DEPTHS, PATHS, SHIFTS
from .protocol import EXECUTE, HORIZON


DIRECTIONS = ("open", "close")
RATES = (1, 2, 4, EXECUTE)
OFFSETS = range(-8, 13)
PROFILE = Path(__file__).with_name("piper_dry_run_limits.json")
REPORTS = Path(__file__).resolve().parents[2] / "reports"


def read(path):
    return json.loads(path.read_text())


def reference(split, labels, events, cache):
    """Export only numerical inputs. No images, weights or test examples."""
    parts, targets, marks = read(split)["partitions"], read(labels), read(events)
    sources = {str(d): cache / f"tree_L{d}.json" for d in DEPTHS}
    plans = {d: read(path)["episodes"] for d, path in sources.items()}
    result = dict(split_sha256=sha256_file(split), labels_sha256=sha256_file(labels),
                  events_sha256=sha256_file(events), verified_sha256=sha256_file(cache / "verified_summary.json"),
                  cache={d: sha256_file(path) for d, path in sources.items()}, train=[], dev=[])
    for group in ("train", "dev"):
        for entry in parts[group]:
            key, file = entry["sha256"], entry["file"]
            row = dict(file=file, sha256=key, labels=targets[key])
            if len(row["labels"]) != entry["rows"]:
                raise ValueError(f"Missing labels at {file}")
            if group == "dev":
                row.update(events=marks["episodes"][key], hold=marks["hold_intervals"][key],
                           r8={d: [[v[6] for v in plan] for plan in data[file]] for d, data in plans.items()})
            result[group].append(row)
    return result


def validate_reference(ref, review, published):
    entries = ref["train"] + ref["dev"]
    if (len(ref["train"]) != 64 or len(ref["dev"]) != 8 or len({x["sha256"] for x in entries}) != len(entries)
            or ref["split_sha256"] != review["split_sha256"] or ref["split_sha256"] != published["split_sha256"]
            or ref["labels_sha256"] != review["reviewed_labels_sha256"]
            or ref["events_sha256"] != published["reviewed_events_sha256"]
            or ref["verified_sha256"] != published["inputs_sha256"]["verified_summary.json"]
            or sha256_file(PROFILE) != published["limits_sha256"]):
        raise ValueError("Different split, labels, events, profile or verified replay")
    for group in ("train", "dev"):
        for row in ref[group]:
            audit = review["reviewed_episodes"].get(row["file"])
            if not np.isin(row["labels"], [-1, 0, 1]).all():
                raise ValueError("Unknown label value")
            if audit and (audit["partition"], audit["episode_sha256"]) != (group, row["sha256"]):
                raise ValueError("Review of a different episode")
            if group == "dev" and (not audit or row["events"] != audit["accepted_events"]
                                   or [e["direction"] for e in row["events"]] != ["close", "open"]):
                raise ValueError("Incomplete event pair")


def load_payloads(root, row, ref, published):
    arrays, payloads = {}, {}
    length = len(row["labels"])
    for mode in ("baseline", "intervention"):
        base = root / (mode + "_" + Path(row["file"]).stem)
        meta = read(base.with_suffix(".json"))
        path = base.with_suffix(".npz")
        expected = dict(file=row["file"], sha256=row["sha256"], mode=mode, rows=length, partition="dev",
                        task="stack_cans", stage="joint", depths=list(DEPTHS), source_cache_sha256=ref["cache"],
                        payload_sha256=sha256_file(path), limits_sha256=sha256_file(PROFILE),
                        **{k: ref[k] for k in ("split_sha256", "labels_sha256", "events_sha256")})
        if any(meta[k] != v for k, v in expected.items()):
            raise ValueError(f"Invalid provenance for {path}")
        for depth in DEPTHS:
            source = dict(meta["model_manifest"], depth=depth, checkpoint_id=meta["checkpoint"])
            if source != published["checkpoints"][f"tree_L{depth}"] or source["labels_sha256"] != ref["labels_sha256"]:
                raise ValueError("Wrong joint weights")
        with np.load(path, allow_pickle=False) as stream:
            values = dict(stream)
        for key, p in values.items():
            shape = (length, 3, HORIZON) if mode == "baseline" else (() if key.endswith("_measured") else (3, HORIZON))
            if p.shape != shape or not np.all((p >= 0) & (p <= 1)):
                raise ValueError(f"Invalid array {key} in {path}")
        arrays[mode] = values
        payloads[mode] = dict(sha256=meta["payload_sha256"], probe_sha256=meta["code_sha256"],
                              gpu=meta["gpu"], dtype=meta["dtype"])
    plans, ctrl = arrays["baseline"]["plans"], arrays["intervention"]
    for j, depth in enumerate(DEPTHS):
        if not np.array_equal(plans[:length-HORIZON+1:EXECUTE, j], row["r8"][str(depth)]):
            raise ValueError("Different R8 cache")
        old = published["execution"][f"tree_L{depth}"]["event_windows"]
        for evt in row["events"]:
            k, t = evt["direction"], evt["action_index"]
            start = t - t % EXECUTE
            (record,) = [x for x in old if x["file"] == row["file"] and x["action_index"] == t]
            if not np.array_equal(record["r8_probabilities"], plans[start, j, :EXECUTE]):
                raise ValueError("Event probabilities differ from the published audit")
            for name, index in (("mix_000", start), ("mix_111", start+EXECUTE), ("start_zero", start),
                                ("next_zero", start+EXECUTE), ("onset_zero", t)):
                if not np.array_equal(ctrl[f"{k}_{name}"], plans[index]):
                    raise ValueError("Unperturbed control differs from replay")
    return plans, ctrl, payloads


def replay(plans, rate):
    """Use only recorded observations at t=0,R,2R,... and never extend past the demonstration."""
    if rate not in RATES:
        raise ValueError("Unsupported prefix")
    return plans[::rate, :rate].reshape(-1)[:len(plans)]


def threshold(p, kind):
    return np.asarray(p) >= .7 if kind == "open" else np.asarray(p) <= .3


def first(mask):
    hits = np.flatnonzero(mask)
    return int(hits[0]) if len(hits) else None


def aligned(plans, t):
    """Columns index lookahead, not time. All 20 entries target action[t]."""
    if t < HORIZON - 1 or t + HORIZON > len(plans):
        raise ValueError("Event too close to a recording edge")
    h = np.arange(HORIZON)
    return plans[t-h, h]


def labels_summary(rows, reviewed):
    all_values = np.concatenate([r["labels"] for r in rows])
    full = np.concatenate([np.lib.stride_tricks.sliding_window_view(r["labels"], HORIZON) for r in rows])
    result = dict(episodes=len(rows), commands=len(all_values), unknown=int((all_values == 0).sum()),
                  open_commands=int((all_values == 1).sum()), close_commands=int((all_values == -1).sum()),
                  complete_h20=len(full), h20_both_signs=int(((full.min(1) < 0) & (full.max(1) > 0)).sum()))
    for kind in DIRECTIONS:
        sign = 1 if kind == "open" else -1
        segments = []
        for row in rows:
            for event in reviewed.get(row["file"], {}).get("accepted_events", ()):
                if event["direction"] == kind:
                    t = event["action_index"]
                    values = np.asarray(row["labels"])[t-HORIZON+1:t+HORIZON]
                    if len(values) != 2*HORIZON-1:
                        raise ValueError("Incomplete context for label analysis")
                    segments.append(sign * values)
        center = HORIZON - 1
        matrix = np.stack(segments)
        windows = np.lib.stride_tricks.sliding_window_view(matrix, HORIZON, axis=1)[:, :center, :]
        # Each earlier window contains the same onset label. Count possible targets, not independent trials.
        result[kind] = dict(reviewed=len(matrix), pre_onset_h20=windows.shape[0]*center,
                            with_correct_onset=int((matrix[:, center] > 0).sum())*center,
                            with_both_signs=int(((windows.min(2) < 0) & (windows.max(2) > 0)).sum()))
        for name, lo, hi in (("pre8", -8, 0), ("pre4", -4, 0), ("pre1", -1, 0),
                             ("onset", 0, 1), ("from_onset8", 0, 8)):
            v = matrix[:, center+lo:center+hi]
            result[kind][name] = dict(total=v.size, unknown=int((v == 0).sum()), target=int((v > 0).sum()),
                                      opposite=int((v < 0).sum()))
    return result


def event_record(row, evt, plans, ctrl, depth_index, profile):
    kind, t = evt["direction"], evt["action_index"]
    start = t - t % EXECUTE
    p = plans[:, depth_index].astype(float)
    old, new = p[start], p[start + EXECUTE]
    signal = np.r_[old[:EXECUTE], new[:EXECUTE]]
    rec = dict(file=row["file"], event=t, start=start, phase=t-start, anchor_mm=evt["width_before_mm"],
               old=old, next=new, first_h20=first(threshold(old, kind)),
               first_replay16=first(threshold(signal, kind)), same_target_by_lead=aligned(p, t),
               widths_mm={}, unperturbed={}, mix={}, dose={}, sequence={}, single={}, recorded={})
    for code in product("01", repeat=3):
        key = "".join(code)
        rec["mix"][key] = float(ctrl[f"{kind}_mix_{key}"][depth_index, 0])
    for label in ("start", "onset", "next"):
        key = f"{kind}_{label}"
        width = float(ctrl[f"{key}_measured"])
        rec["widths_mm"][label] = width * 1000
        rec["dose"][label] = {}
        rec["unperturbed"][label] = ctrl[f"{key}_zero"][depth_index].astype(float)
        for delta in SHIFTS:
            target = float(np.float32(width + delta / 1000))
            allowed = profile["lower"][6] <= target <= profile["upper"][6]
            for path in PATHS:
                name = f"{key}_{path}_{delta}"
                if (name in ctrl) != allowed:
                    raise ValueError("Missing or out-of-range width perturbation")
                if allowed:
                    rec["dose"][label].setdefault(path, {})[delta] = ctrl[name][depth_index].astype(float)
    for mode in ("natural", "width_fixed", "rgb_only"):
        rec["sequence"][mode] = np.array([p[t+j, 0] if mode == "natural"
                                          else ctrl[f"{kind}_{mode}_{j}"][depth_index, 0] for j in OFFSETS])
    for r in RATES:
        # Single plan issued r steps before the event, without seeing the intervening measurements.
        pred = p[t-r]
        rec["single"][r] = dict(plan=pred, first_tick=first(threshold(pred, kind)),
                                first_from_onset=first(threshold(pred[r:r+EXECUTE+1], kind)))
        trace = replay(p, r)
        # Same episode, every possible alignment of the observation grid. These are repeated measures.
        phases = [first(threshold(replay(p[phase:], r)[t-phase:t-phase+EXECUTE+1], kind))
                  for phase in range(r)]
        rec["recorded"][r] = dict(p_event=trace[t], p_plus8=trace[t+8],
                                  first_from_onset=phases[0], all_phases=phases)
    return rec


def probability_stats(values, kind):
    p = np.asarray(values)
    return dict(n=len(p), mean_p_open=p.mean(axis=0), reached=threshold(p, kind).sum(axis=0))


def aggregate(events, kind):
    old = np.stack([e["old"] for e in events])
    new = np.stack([e["next"] for e in events])
    hits = threshold(old, kind)
    before, after = hits[:, :EXECUTE].any(1), hits[:, EXECUTE:].any(1)
    delta = new[:, 0] - old[:, EXECUTE]
    result = dict(episodes=events, original=probability_stats(old, kind),
                  next_zero=probability_stats(new[:, 0], kind), mean_change_p_open=delta.mean(),
                  median_change_p_open=np.median(delta), prefix_any=before.sum(), tail_any=after.sum(),
                  tail_only=(after & ~before).sum(), h20_any=hits.any(1).sum(),
                  first_at_boundary=sum(e["first_replay16"] == EXECUTE for e in events),
                  same_target_by_lead=probability_stats([e["same_target_by_lead"] for e in events], kind),
                  mix={}, sequences={}, dose={}, single={}, recorded={})
    for key in events[0]["mix"]:
        result["mix"][key] = probability_stats([e["mix"][key] for e in events], kind)
    for mode in events[0]["sequence"]:
        seq = np.stack([e["sequence"][mode] for e in events])
        result["sequences"][mode] = probability_stats(seq, kind)
    for label in ("start", "onset", "next"):
        result["dose"][label] = {}
        for path in PATHS:
            result["dose"][label][path] = doses = {}
            for delta_mm in SHIFTS:
                ids = [i for i, e in enumerate(events) if delta_mm in e["dose"][label].get(path, {})]
                if not ids:
                    doses[delta_mm] = dict(n=0)
                    continue
                changed = np.stack([events[i]["dose"][label][path][delta_mm] for i in ids])
                initial = np.stack([events[i]["unperturbed"][label] for i in ids])
                diff = changed[:, 0] - initial[:, 0]
                doses[delta_mm] = dict(probability_stats(changed[:, 0], kind),
                                       mean_delta_p0=diff.mean(), median_delta_p0=np.median(diff),
                                       mean_abs_delta_p0=np.abs(diff).mean(),
                                       mean_delta_h20=(changed - initial).mean(0))
    for r in RATES:
        pred = np.stack([e["single"][r]["plan"] for e in events])
        result["single"][r] = dict(h20_any=threshold(pred, kind).any(1).sum(),
                                   at_onset=probability_stats(pred[:, r], kind))
        for mode in ("single", "recorded"):
            delays = [e[mode][r]["first_from_onset"] for e in events]
            valid = [v for v in delays if v is not None]
            result[mode].setdefault(r, {}).update(within_0_to_8=len(valid),
                                                  median_commands=np.median(valid) if valid else None)
        phases = [v for e in events for v in e["recorded"][r]["all_phases"]]
        valid = [v for v in phases if v is not None]
        result["recorded"][r]["phase_sweep"] = dict(n=len(phases), within_0_to_8=len(valid),
                                                   median_commands=np.median(valid) if valid else None)
    return result


def analyze(ref, results, review, published):
    validate_reference(ref, review, published)
    profile = read(PROFILE)
    if (profile["open_probability"], profile["close_probability"]) != (.7, .3):
        raise ValueError("Unexpected profile thresholds")
    rows = ref["dev"]
    data = [load_payloads(results, row, ref, published) for row in rows]
    events = {row["file"]: row["events"] for row in rows}
    holds = {row["file"]: row["hold"] for row in rows}
    out = dict(task="stack_cans", stage="joint", partition="dev", frames=sum(len(x[0]) for x in data),
               episodes=len(rows), sequence_offsets=list(OFFSETS), horizon=HORIZON, nominal_hz=30,
               thresholds=dict(open=.7, close=.3), mix_bits=["RGB", "other_13", "right_width"],
               provenance={k: v for k, v in ref.items() if k not in ("train", "dev")},
               labels={}, depths={})
    out["provenance"].update(checkpoint=published["checkpoints"]["tree_L24"]["checkpoint_id"],
                             limits_sha256=sha256_file(PROFILE),
                             width_probe_sha256=sha256_file(Path(__file__).with_name("piper_width_probe.py")),
                             payloads={r["file"]: pair[2] for r, pair in zip(rows, data)})
    for group in ("train", "dev"):
        out["labels"][group] = labels_summary(ref[group], review["reviewed_episodes"])
    for j, depth in enumerate(DEPTHS):
        block = out["depths"][depth] = dict(replay={})
        for rate in RATES:
            by_file = {r["file"]: [{"grip": replay(x[0][:, j], rate)}] for r, x in zip(rows, data)}
            scores = timing_summary(by_file, events, hold_intervals=holds)
            if rate == EXECUTE:
                prior = published["metrics"][f"tree_L{depth}"]
                if scores["by_direction"] != prior["events"] or scores["premature_release"] != prior["premature_release"]:
                    raise ValueError("Could not replicate published R8 event timing")
            block["replay"][rate] = scores
        for kind in DIRECTIONS:
            records = [event_record(r, ev, plans, ctrl, j, profile) for r, (plans, ctrl, _) in zip(rows, data)
                       for ev in r["events"] if ev["direction"] == kind]
            block[kind] = aggregate(records, kind)
    return out


def encode(value):
    if isinstance(value, np.ndarray):
        return value.tolist()
    if isinstance(value, np.generic):
        return value.item()
    raise TypeError(type(value))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    actions = parser.add_subparsers(dest="action", required=True)
    export = actions.add_parser("extract")
    for name in ("split", "labels", "events", "cache", "out"):
        export.add_argument("--" + name, type=Path, required=True)
    report = actions.add_parser("report")
    report.add_argument("reference", type=Path)
    report.add_argument("results", type=Path)
    report.add_argument("--candidates", type=Path, help="Width detector candidates for the supplemental label audit")
    report.add_argument("--review", type=Path, default=REPORTS / "cobot_grip_audit_2026-12-29/audit_manifest.json")
    report.add_argument("--published", type=Path, default=REPORTS / "piper_joint_stack_cans_2027-01-01/stack_cans.json")
    report.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    if args.action == "extract":
        write_new_json(args.out, reference(args.split, args.labels, args.events, args.cache))
        return
    ref, review = read(args.reference), read(args.review)["stack_cans"]
    out = analyze(ref, args.results, review, read(args.published))
    if args.candidates:
        candidates = read(args.candidates)
        for name, unbounded in (("label_proxies", False), ("whole_episode_proxies", True)):
            out[name] = summarize_proxies(ref, review["reviewed_episodes"], candidates, unbounded=unbounded)
        out["provenance"]["candidates_sha256"] = sha256_file(args.candidates)
    out["provenance"].update(review_sha256=sha256_file(args.review), published_sha256=sha256_file(args.published))
    with args.out.open("x") as stream:
        json.dump(out, stream, default=encode, allow_nan=False, separators=(",", ":"))
        stream.write("\n")


if __name__ == "__main__":
    main()
