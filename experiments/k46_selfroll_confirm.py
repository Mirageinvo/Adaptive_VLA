#!/usr/bin/env python3
"""K-46: подтверждение KEEP + спасения против T32 на свежем банке t8."""

import argparse
from pathlib import Path
import socket

import numpy as np
import torch

import k15h_analyze as paired
import k31_collect as col
import k33_bank as bank
import k33_protocol as p33
import k36_harness as kh
import k36_protocol as pc
import k37_confirm as kcf
from k40b_eval_base import Card
import k46_selfroll_eval as pilot
import k46_selfroll_fit as fit
from k48_feedback import bounds
from k48_train import positive, source_ids


PROTOCOL = "k46-selfroll-confirm-v1"
OUT, DATA = fit.OUT / "confirm", fit.DATA / "confirm"
BANK = str(DATA / "bank")
SPACE, N, DEV = 460, 96, 2
POLICIES = ("T32", "KEEP_rescue")
ALPHA = 0.05


def code_shas():
    return pilot.code_shas() | {Path(__file__).name: kcf.sha256(__file__),
                               "k33_protocol.py": kcf.sha256(Path(__file__).with_name("k33_protocol.py"))}


def excluded_banks(excluded):
    seen, seeds, checked, missing = pilot.previous_cases(excluded)
    paths = [Path(bank.task_path(pilot.SPACE, fit.TASK, pilot.BANK)),
             Path(bank.task_path(48, fit.TASK, "data/k48/feedback/v1/pilot/bank"))]
    paths += sorted(Path("data/k49_k50/screen/v1").glob(f"*/bank/s*/t{fit.TASK}.npz"))
    for path in paths:
        if not path.exists():
            missing.append(str(path))
            continue
        with np.load(path, allow_pickle=False) as z:
            seen.update(z["sig"].tolist())
            seeds.update(z["seed"].tolist())
        checked[str(path)] = kcf.sha256(path)
    return seen, seeds, checked, missing


def build_bank(workers, excluded):
    seen, seeds, checked, missing = excluded_banks(excluded)
    official = set(bank.official_joint_sigs(fit.TASK))
    candidates = []
    with p33.pool(workers) as pool:
        for start in range(0, 480, 12):
            batch = pool.map(bank._gen_job, [(SPACE, fit.TASK, i) for i in range(start, start + 12)])
            for candidate in batch:
                if candidate["seed"] in seeds:
                    continue
                seeds.add(candidate["seed"])
                candidates.append(candidate)
            cases, _ = bank.select(candidates, N + DEV, set(seen), official)
            if len(cases) == N + DEV:
                break
        else:
            raise SystemExit(f"допустимых сцен {len(cases)}/{N + DEV}")
        meta = cases[0]["meta"]
        if any(c["meta"] != meta for c in cases):
            raise SystemExit("сцены банка имеют разные модели среды")
        replay = pool.map(bank._replay_job, [(SPACE, fit.TASK, c, meta) for c in cases])
    scenes = []
    for i, (case, repeat) in enumerate(zip(cases, replay)):
        if (not repeat["ok"] or repeat["case_id"] != case["case_id"] or not repeat["finite"]
                or repeat["success"] or repeat["done"]
                or any(case[k] != repeat[k] for k in ("init_hash", "init_hash_full"))):
            raise SystemExit(f"{case['case_id']}: холодный повтор не пройден")
        scenes.append({k: case[k] for k in ("case_id", "init_hash", "init_hash_full", "seed")} |
                      dict(pos=i, dev=i >= N))
    return bank.save_task(SPACE, fit.TASK, cases, meta, BANK), scenes, checked, missing


def load_plan():
    plan = pc.load_json(OUT / "plan.json")
    scenes = plan["scenes"]
    if (plan["sha256"] != kcf.canon_sha({k: v for k, v in plan.items() if k != "sha256"})
            or plan["protocol"] != PROTOCOL or plan["code"] != code_shas() or plan["env"] != col.ENV
            or plan["space"] != SPACE or plan["task"] != fit.TASK or plan["policies"] != list(POLICIES)
            or plan["alpha"] != ALPHA or len(scenes) != N + DEV
            or any(s["pos"] != i or s["dev"] != (i >= N) for i, s in enumerate(scenes))
            or len({s["case_id"] for s in scenes}) != len(scenes)
            or any(kcf.sha256(p) != sha for p, sha in plan["files"].items())):
        raise SystemExit("план подтверждения, банк, код или веса K-46 изменились")
    return plan


def prepare(args):
    lock = kcf.Lock(str(OUT / ".prepare.lock"), "новый банк подтверждения K-46", kcf.Busy)
    try:
        path = OUT / "plan.json"
        if path.exists():
            load_plan()
            print(f"{path}: план уже закреплён")
            return
        previous = pilot.load_plan()
        pilot_result = pilot.OUT / "analysis.json"
        report = pc.load_json(pilot_result)
        pilot_bank = bank.task_path(pilot.SPACE, fit.TASK, pilot.BANK)
        if (report["plan"] != previous["sha256"] or report["scenes"] != previous["n"]
                or not {pilot_bank, str(fit.CHECKPOINT), str(fit.REPORT)} <= previous["files"].keys()):
            raise SystemExit("результат, банк или веса не соответствуют пилоту K-46")
        identity, _ = pilot.projections(pc.load_prepare())
        bank_path, scenes, checked, missing = build_bank(args.workers, identity["excluded_c2"])
        files = {str(f): kcf.sha256(f) for f in (bank_path, pilot_result, pilot.OUT / "plan.json")}
        files.update(previous["files"])
        plan = dict(protocol=PROTOCOL, code=code_shas(), env=col.ENV, space=SPACE, task=fit.TASK,
                    policies=list(POLICIES), scenes=scenes, source=identity["source"], files=files,
                    pilot=previous["sha256"], previous=checked, missing=missing, alpha=ALPHA)
        plan["sha256"] = kcf.canon_sha(plan)
        pc.save_json(str(path), plan)
        print(f"{path}: {N} новых сцен и {DEV} smoke")
        if missing:
            print("На хосте отсутствуют прежние банки или манифесты " + ", ".join(missing))
    finally:
        lock.release()


def resources(card, plan):
    prep = pc.load_prepare()
    identity, weights = pilot.projections(prep)
    if source_ids(prep) != plan["source"]:
        raise SystemExit("источник T32_s0 отличается от плана")
    card.kcf.bind_device(torch, card.idx, card.g)
    source, base = card.source(prep, fit.SEED)
    io = source["io"]
    width = base.dec.readout.mlp[-1].in_features + 1
    weight = weights["KEEP_rescue"]
    if (not np.array_equal(io.inp.max_act_q, plan["source"]["scale_q"])
            or [v.tolist() for v in bounds(base)] != identity["bounds"] or weight.shape != (6, width)):
        raise SystemExit("масштаб, границы или размер проекции K-46 отличаются от обучения")
    sim = card.sim(SPACE, BANK)
    return sim, io, {"T32": base, "KEEP_rescue": fit.LeafArm(base, weight.to(card.device))}


def admission_path(card):
    return OUT / "smoke" / f"{socket.gethostname()}__{card.g['uuid']}.json"


def smoke(args):
    plan = load_plan()
    card = Card(args.device)
    try:
        path = admission_path(card)
        pc.save_json(str(path), dict(plan=plan["sha256"], admitted=False))
        sim, io, agents = resources(card, plan)
        base = agents["T32"]
        candidate = agents["KEEP_rescue"]
        zero = fit.LeafArm(base, torch.zeros_like(candidate.projection))
        rows = []
        for scene in (s for s in plan["scenes"] if s["dev"]):
            ref, _ = pilot.run(sim, io, base, scene)
            null, _ = pilot.run(sim, io, zero, scene)
            if (null["actions"].tobytes() != ref["actions"].tobytes()
                    or any(null[k] != ref[k] for k in kh.SUMMARY)):
                raise SystemExit(f"{scene['case_id']}: нулевая проекция изменила эпизод T32")
            _, stats = pilot.run(sim, io, candidate, scene)
            rows.append(dict(stats, case_id=scene["case_id"]))
        active = any(r["changed_chunks"] for r in rows)
        pc.save_json(str(path), dict(plan=plan["sha256"], admitted=active, rows=rows,
                                    env=card.kcf.env_versions()))
        if not active:
            raise SystemExit(f"{path}: KEEP + спасения воспроизвёл T32 на обеих сценах smoke")
        print(f"Допуск {path}")
    finally:
        card.close()


def result_path(scene, name):
    return DATA / "episodes" / scene["case_id"] / f"{name}.json"


def collect(args):
    plan = load_plan()
    scenes = [s for s in plan["scenes"] if not s["dev"]]
    lock = kcf.Lock(str(DATA / ".collect.lock"), "подтверждение K-46", kcf.Busy)
    try:
        card = Card(args.device)
        try:
            path = admission_path(card)
            permit = pc.load_json(path) if path.is_file() else {}
            if (not permit.get("admitted") or permit["plan"] != plan["sha256"]
                    or permit["env"] != card.kcf.env_versions()):
                raise SystemExit("нужен успешный smoke этого плана на этой карте")
            sim, io, agents = resources(card, plan)
            for i, scene in enumerate(scenes):
                for j, name in enumerate(POLICIES, 1):
                    path = result_path(scene, name)
                    if path.exists():
                        row = pilot.read_result(path, plan, scene, name)
                    else:
                        _, row = pilot.run(sim, io, agents[name], scene)
                        row.update(plan=plan["sha256"], policy=name, case_id=scene["case_id"])
                        pc.save_json(str(path), row)
                    print(f"{2 * i + j}/{2 * len(scenes)} {scene['case_id']} {name}: "
                          f"успех {int(row['summary']['success'])}", flush=True)
        finally:
            card.close()
    finally:
        lock.release()


def analyze(_args):
    plan = load_plan()
    scenes = [s for s in plan["scenes"] if not s["dev"]]
    paths = [result_path(s, name) for s in scenes for name in POLICIES]
    done = sum(p.is_file() for p in paths)
    if done != len(paths):
        raise SystemExit(f"готово {done}/{len(paths)} эпизодов")
    rows = {name: {(fit.TASK, s["case_id"]): pilot.read_result(result_path(s, name), plan, s, name)
                   for s in scenes} for name in POLICIES}
    outcomes = {name: {s: r["summary"]["success"] for s, r in v.items()} for name, v in rows.items()}
    states = sorted(outcomes["T32"])
    result = paired.compare(outcomes["KEEP_rescue"], outcomes["T32"], states, boot_n=10000, boot_seed=46023)
    net = result["gain"] - result["loss"]
    success = net > 0 and result["mcnemar_p"] <= plan["alpha"]
    trained = list(rows["KEEP_rescue"].values())
    scalars = 6 * sum(r["summary"]["steps"] for r in trained)
    result.update(plan=plan["sha256"], scenes=len(states), net=net, confirmed=success,
                  sr={name: paired.equal_weight(outcomes[name], states) for name in POLICIES},
                  executed_shift_rms=(sum(r["squared_shift"] for r in trained) / scalars) ** 0.5)
    path = OUT / "analysis.json"
    pc.save_json(str(path), result)
    lo, hi = (100 * x for x in result["ci95"])
    print(f"KEEP_rescue − T32: W/L/D {result['gain']}/{result['loss']}/{net:+d}, "
          f"ΔSR {100 * result['d_sr_equal_weight']:+.1f} п.п., 95% [{lo:+.1f}; {hi:+.1f}], "
          f"p={result['mcnemar_p']:.4g}. Сохранено {path}")


def main():
    p = argparse.ArgumentParser(description=__doc__)
    sub = p.add_subparsers(dest="command", required=True)
    for name, handler in (("prepare", prepare), ("smoke", smoke), ("collect", collect), ("analyze", analyze)):
        cmd = sub.add_parser(name)
        if name == "prepare":
            cmd.add_argument("--workers", type=positive, default=2)
        if name in {"smoke", "collect"}:
            cmd.add_argument("--device", required=True)
        cmd.set_defaults(handler=handler)
    args = p.parse_args()
    args.handler(args)


if __name__ == "__main__":
    main()
