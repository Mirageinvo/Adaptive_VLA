#!/usr/bin/env python3
"""Сравнение первых действий lower на двух потерях и ближайших успешных Full."""

import csv

import numpy as np

import k36_protocol as pc
import k43_pilot as pilot
import k43_short as short


LOSSES = ("k33s7_t8_c00058", "k33s7_t8_c00063")
N_ACTIONS = 8
POT_NAMES = ("first", "second")


def select_controls(loss, controls):
    xy = loss["lower"]["entry_xy_error_mm"]
    return sorted(controls, key=lambda row: (
        abs(row["lower"]["entry_xy_error_mm"] - xy), row["case_id"]))[:3]


def csv_positions(row):
    return [np.array([float(row[f"{name}_{a}_m"]) for a in "xyz"])
            for name in ("eef", *POT_NAMES)]


def metrics(start, obs, eef, first, second, first_at_entry, first_at_fork, on):
    hand_delta = (eef - first) * 1000
    object_delta = (second - first) * 1000
    return dict(after_lower_actions=obs - start, observation=obs,
                action=None if obs == start else obs - 1, first_on=on,
                eef_z_mm=1000 * eef[2],
                eef_first_xy_mm=np.linalg.norm(hand_delta[:2]),
                second_first_xy_mm=np.linalg.norm(object_delta[:2]),
                eef_minus_first_z_mm=hand_delta[2], second_minus_first_z_mm=object_delta[2],
                first_from_entry_mm=1000 * np.linalg.norm(first - first_at_entry),
                first_from_fork_mm=1000 * np.linalg.norm(first - first_at_fork))


def read_frames(scene, report, trace, plan):
    case = scene["case_id"]
    eid = pilot.eid_of("Transfer", scene)
    z, meta = pilot.read_shard(pilot.shard_path(eid))
    if meta["eid"] != eid or meta["plan"] != plan or meta["summary"]["success"] != report["success"]:
        raise SystemExit(f"{case}: шард Full не соответствует диагностике")
    trigger = meta["trigger"]
    first, second = (int(trigger[key]) for key in POT_NAMES)
    first_at_fork = z["pot_hist"][int(trigger["tau"]), first]
    lower = report["lower"]
    start = int(lower["start_action"])
    first_at_entry = z["pot_hist"][start, first]
    entry_eef = z["state_hist"][start, 2:5]
    if not np.array_equal(entry_eef, lower["initial_eef_m"]):
        raise SystemExit(f"{case}: состояние на входе в lower не соответствует диагностике")
    frames = [metrics(start, start, entry_eef, first_at_entry, z["pot_hist"][start, second],
                      first_at_entry, first_at_fork,
                      bool(z["on_hist"][start, first]))]
    stop = min(start + N_ACTIONS, int(lower["stop_action_exclusive"]))
    for action in range(start, stop):
        row = trace.get((case, action))
        obs = action + 1
        if row is None or row["phase"] != "lower" or int(row["observation"]) != obs:
            raise SystemExit(f"{case}: в CSV нет действия lower {action}")
        pos = csv_positions(row)
        expected = [z["state_hist"][obs, 2:5], z["pot_hist"][obs, first], z["pot_hist"][obs, second]]
        on = bool(int(row["first_on"]))
        if not np.array_equal(pos, expected) or on != bool(z["on_hist"][obs, first]):
            raise SystemExit(f"{case}: CSV и шард расходятся после действия {action}")
        frames.append(metrics(start, obs, *expected, first_at_entry, first_at_fork, on))
    return frames


def report_comparison(case_id, frames, controls, loss):
    off = loss["first_off"]
    first_move = loss["first_displacement_mm"]["2"]
    print(f"Проверка контакта {case_id}: действие {off['action']}, "
          f"On→false в наблюдении {off['observation']}.")
    if first_move is not None:
        print(f"  Первое смещение >2 мм от развилки: действие {first_move['action']}, "
              f"наблюдение {first_move['observation']} ({first_move['phase']}).")
    i = off["observation"] - frames[0]["observation"]
    if not 0 < i < len(frames):
        return
    matched = [f for f in controls if len(f) > i]
    for label, key in (("кисть", "eef_first_xy_mm"), ("вторая кофеварка", "second_first_xy_mm")):
        closing = frames[0][key] - frames[i][key]
        as_large = sum(f[0][key] - f[i][key] >= closing for f in matched)
        print(f"  {label}: уменьшение дистанции XY на {closing:+.2f} мм "
              f"к действию {i}; такое же или больше на {as_large}/{len(matched)} контролях.")


def main():
    diag = pc.load_json(short.ROOT / "diag_lower_cases.json")
    parent = pilot.load_plan(verify=False)
    if parent["sha256"] != diag["pilot_plan"]:
        raise SystemExit("диагностика относится к другому плану Full")
    scenes = {s["case_id"]: s for s in parent["pilot"]}
    losses = {r["case_id"]: r["branches"]["Full"] for r in diag["losses"]}
    if any(case not in losses for case in LOSSES):
        raise SystemExit("в диагностике нет обеих потерь для сравнения")
    controls = diag["successful_full_with_lower"]
    if len(controls) < 3:
        raise SystemExit("в диагностике меньше трёх успешных Full с lower")
    matches = {case: select_controls(losses[case], controls) for case in LOSSES}
    relevant = set(LOSSES) | {c["case_id"] for group in matches.values() for c in group}
    with (short.ROOT / "diag_lower_trace.csv").open(newline="", encoding="utf-8") as fh:
        trace = {(r["case_id"], int(r["action"])): r for r in csv.DictReader(fh)
                 if r["branch"] == "Full" and r["case_id"] in relevant}
    rows = []
    for case in LOSSES:
        loss = losses[case]
        group_frames = []
        group = [(case, loss), *((r["case_id"], r) for r in matches[case])]
        for index, (member, record) in enumerate(group):
            entry_error = record["lower"]["entry_xy_error_mm"]
            frames = read_frames(scenes[member], record, trace, parent["sha256"])
            group_frames.append(frames)
            role = "успех" if index else "потеря"
            print(f"{case} — {role} {member}, XY на входе {entry_error:.1f} мм, "
                  f"действий lower {len(frames) - 1}/{N_ACTIONS}")
            print("  шаг  obs  кисть Z  кисть–1 XY  2–1 XY  сдвиг 1 с входа  On")
            for f in frames:
                print(f"  {f['after_lower_actions']:>3}  {f['observation']:>3}  "
                      f"{f['eef_z_mm']:>7.1f}  {f['eef_first_xy_mm']:>10.1f}  "
                      f"{f['second_first_xy_mm']:>6.1f}  "
                      f"{f['first_from_entry_mm']:>14.1f}  {int(f['first_on'])}")
                rows.append(dict(anchor=case, case_id=member, role=role,
                                 entry_xy_error_mm=entry_error, **f))
        report_comparison(case, group_frames[0], group_frames[1:], loss)
    path = short.ROOT / "diag_lower_matched.csv"
    with path.open("w", newline="", encoding="utf-8") as fh:
        writer = csv.DictWriter(fh, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    print(f"Сохранено {path}. Расстояния по центрам и EEF подходят для сравнения сближения. "
          "Для подтверждения контакта нужны кадры или контакты симулятора.")


if __name__ == "__main__":
    main()
