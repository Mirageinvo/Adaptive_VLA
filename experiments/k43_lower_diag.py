#!/usr/bin/env python3
"""CPU-анализ потерь Full вокруг lower по готовым шардам K-43."""

import csv

import numpy as np

import k36_protocol as pc
import k43_pilot as pilot
import k43_short as short


def event(z, meta, mask, tau):
    indices = np.flatnonzero(mask[tau + 1:])
    if not len(indices):
        return None
    step = int(indices[0]) + tau + 1
    return dict(observation=step, action=step - 1,
                phase=short.phase_at(z, meta, step - 1))


def episode(z, meta, fork, window):
    tau, first, second = (int(fork[k]) for k in ("tau", "first", "second"))
    pots, eef = z["pot_hist"], z["state_hist"][:, 2:5]
    moved = np.linalg.norm(pots[:, first] - pots[tau, first], axis=1)
    off = event(z, meta, ~z["on_hist"][:, first], tau)
    crossings = {str(mm): event(z, meta, moved > mm / 1000, tau)
                 for mm in (2, 5, 10)}
    log = (meta.get("option") or {}).get("log") or []
    lower_entries = [entry for entry in log if entry["phase"] == "lower"]
    row = dict(success=meta["summary"]["success"], fork=tau,
               stop=((meta.get("option") or {}).get("info") or {}).get("stop"),
               lower=None, first_off=off, first_displacement_mm=crossings)
    if lower_entries:
        lower = lower_entries[0]
        start = int(lower["elapsed"])
        last_chunk = int(lower_entries[-1]["elapsed"])
        stop = last_chunk + int(z["c_k"][np.flatnonzero(z["c_tau"] == last_chunk)[0]])
        target = np.asarray(lower["target"])
        row["lower"] = dict(start_action=start, stop_action_exclusive=stop,
                            target_m=target.tolist(),
                            initial_eef_m=eef[start].tolist(),
                            entry_xy_error_mm=1000 * np.linalg.norm(target[:2] - eef[start, :2]),
                            first_pot_at_entry_mm=1000 * moved[start])
    if window is not None:
        start, stop = window
        start, stop = max(start, tau), min(stop, len(z["actions"]))
        if start < stop:
            row["matched_window"] = dict(
                start_action=start, stop_action_exclusive=stop,
                eef_delta_mm=(1000 * (eef[stop] - eef[start])).tolist(),
                second_pot_delta_mm=(1000 * (pots[stop, second] - pots[start, second])).tolist(),
                first_pot_delta_mm=(1000 * (pots[stop, first] - pots[start, first])).tolist())
    return row


def write_trace(writer, case_id, branch, z, meta, fork, window=None):
    tau, first, second = (int(fork[k]) for k in ("tau", "first", "second"))
    pots, eef = z["pot_hist"], z["state_hist"][:, 2:5]
    moved = np.linalg.norm(pots[:, first] - pots[tau, first], axis=1)
    log = (meta.get("option") or {}).get("log") or []
    targets = {int(entry["elapsed"]) + offset: entry["target"]
               for entry in log for offset in range(8)}
    for action in range(tau, len(z["actions"])) if window is None else range(*window):
        s = action + 1
        writer.writerow([case_id, branch, s, action, short.phase_at(z, meta, action),
                         int(z["on_hist"][s, first]), moved[s] * 1000,
                         *eef[s], *pots[s, first], *pots[s, second],
                         *targets.get(action, [None] * 3), *z["actions"][action]])


def main():
    plan, parent = short.load_plan(verify=False)
    rows, problems = pilot.collect_rows(parent)
    if problems:
        raise SystemExit("Full: " + "; ".join(problems[:4]))
    diag = pc.load_json(short.ROOT / "diag_first_pot.json")
    scenes = {s["case_id"]: s for s in parent["pilot"]}
    selected = {r["case_id"]: r for r in diag["rows"]
                if r["t32"] and not r["full"] and r["off_phase"] == "lower"}
    losses, controls, traces = [], [], []
    for row in rows:
        case_id, fork = row["case_id"], row["fork"]
        if fork is None or (case_id not in selected and not row["Transfer"][0]):
            continue
        sc = scenes[case_id]
        zf, mf = pilot.read_shard(pilot.shard_path(pilot.eid_of("Transfer", sc)))
        full = episode(zf, mf, fork, None)
        if case_id not in selected:
            if full["lower"] is not None:
                lower = full["lower"]
                window = (lower["start_action"], lower["stop_action_exclusive"])
                controls.append(dict(case_id=case_id, **episode(zf, mf, fork, window)))
                traces.append((case_id, "Full", zf, mf, fork, window))
            continue
        if (not row["T32"][0] or row["Transfer"][0] or full["first_off"] is None
                or full["first_off"]["phase"] != "lower"
                or full["first_off"]["observation"] != selected[case_id]["off_step"]):
            raise SystemExit(f"{case_id}: диагностика ≠ трассе Full")
        z0, m0 = pilot.read_shard(pilot.shard_path(pilot.eid_of("T32", sc)))
        job = dict(eid=short.eid_short(sc), branch=short.BRANCH, scene=sc)
        zs, ms = pilot.read_shard(short.shard_path(job["eid"]))
        problems = short.short_problems(zs, ms, job, short.plan_s(plan, parent),
                                        z0, m0, zf=zf, mf=mf)
        if ms["plan"] != plan["sha256"] or ms["eid"] != job["eid"] or problems:
            raise SystemExit(f"{case_id}: шард Short не прошёл сверку {problems}")
        window = (full["lower"]["start_action"], full["first_off"]["observation"])
        branches = [("Full", zf, mf), ("T32", z0, m0), ("Short", zs, ms)]
        losses.append(dict(case_id=case_id, branches={
            name: episode(z, meta, fork, window) for name, z, meta in branches}))
        traces.extend((case_id, name, z, meta, fork) for name, z, meta in branches)
    if not losses or len(losses) != len(selected):
        raise SystemExit("не все потери lower из diag найдены в пилоте")
    with (short.ROOT / "diag_lower_trace.csv").open("w", newline="", encoding="utf-8") as fh:
        writer = csv.writer(fh)
        writer.writerow(["case_id", "branch", "observation", "action", "phase", "first_on",
                         "first_displacement_mm",
                         *(f"{name}_{axis}_m" for name in ("eef", "first", "second", "target")
                           for axis in "xyz"), *(f"action_{i}" for i in range(7))])
        for trace in traces:
            write_trace(writer, *trace)
    path = short.ROOT / "diag_lower_cases.json"
    pc.save_json(str(path), dict(plan=plan["sha256"], pilot_plan=parent["sha256"],
                                losses=losses, successful_full_with_lower=controls))
    for loss in losses:
        full = loss["branches"]["Full"]
        crosses = " ".join(
            f"{mm}мм={hit['observation']}({hit['phase']})" if hit else f"{mm}мм=—"
            for mm, hit in full["first_displacement_mm"].items())
        print(f"{loss['case_id']}: lower action {full['lower']['start_action']}, "
              f"ошибка XY на входе {full['lower']['entry_xy_error_mm']:.1f}мм, "
              f"{crosses}, On→false obs {full['first_off']['observation']}")
    print(f"Потери {len(losses)}, успешные Full с lower {len(controls)}. {path}")


if __name__ == "__main__":
    main()
