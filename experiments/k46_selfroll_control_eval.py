#!/usr/bin/env python3
"""K-46: успешные и случайные продолжения на общем свежем банке."""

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
import k46_selfroll_confirm as confirm
import k46_selfroll_control as control
import k46_selfroll_eval as pilot
import k46_selfroll_fit as fit
from k48_feedback import bounds
from k48_train import positive, source_ids


PROTOCOL = "k46-selfroll-random-control-eval-v1"
OUT, DATA = control.OUT / "eval", control.DATA / "eval"
BANK = str(DATA / "bank")
SPACE, N, DEV = 461, 96, 2
POLICIES = ("T32", "KEEP_rescue", control.POLICY)
CONTRASTS = (("KEEP_rescue", control.POLICY), ("KEEP_rescue", "T32"), (control.POLICY, "T32"))
PRIMARY_RULE = dict(contrast=" − ".join(CONTRASTS[0]), min_net=1, alpha=0.05,
                    test="mcnemar_exact_two_sided")


def code_shas():
    return confirm.code_shas() | control.code_shas() | {Path(__file__).name: kcf.sha256(__file__)}


def build_bank(workers, excluded):
    seen, seeds, checked, missing = confirm.excluded_banks(excluded)
    past_path = bank.task_path(confirm.SPACE, fit.TASK, confirm.BANK)
    with np.load(past_path, allow_pickle=False) as z:
        seen.update(z["sig"].tolist())
        seeds.update(z["seed"].tolist())
    checked[past_path] = kcf.sha256(past_path)
    official = set(bank.official_joint_sigs(fit.TASK))
    candidates = []
    with p33.pool(workers) as pool:
        for start in range(0, 480, 12):
            batch = pool.map(bank._gen_job, [(SPACE, fit.TASK, i) for i in range(start, start + 12)])
            for case in batch:
                if case["seed"] not in seeds:
                    seeds.add(case["seed"])
                    candidates.append(case)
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
    path = bank.save_task(SPACE, fit.TASK, cases, meta, BANK)
    return path, scenes, checked, missing


def load_plan():
    plan = pc.load_json(OUT / "plan.json")
    scenes = plan["scenes"]
    if (plan["sha256"] != kcf.canon_sha({k: v for k, v in plan.items() if k != "sha256"})
            or plan["protocol"] != PROTOCOL or plan["code"] != code_shas() or plan["env"] != col.ENV
            or (plan["space"], plan["task"], plan["policies"]) != (SPACE, fit.TASK, list(POLICIES))
            or plan["contrasts"] != [list(pair) for pair in CONTRASTS]
            or plan.get("primary_rule") != PRIMARY_RULE or len(scenes) != N + DEV
            or any(s["pos"] != i or s["dev"] != (i >= N) for i, s in enumerate(scenes))
            or len({s["case_id"] for s in scenes}) != len(scenes)):
        raise SystemExit("план сравнения K-46 изменился")
    control.verify_files(plan["files"])
    return plan


def prepare(args):
    lock = kcf.Lock(str(OUT / ".prepare.lock"), "банк сравнения K-46", kcf.Busy)
    try:
        path = OUT / "plan.json"
        if path.exists():
            load_plan()
            print(f"{path}: план уже закреплён")
            return
        previous = confirm.load_plan()
        previous_report = confirm.OUT / "analysis.json"
        if pc.load_json(previous_report)["plan"] != previous["sha256"]:
            raise SystemExit("отчёт подтверждения K-46 относится к другому плану")
        identity, _ = pilot.projections(pc.load_prepare())
        trained, _ = control.projection(identity["source"])
        if trained["files"][str(fit.CHECKPOINT)] != previous["files"][str(fit.CHECKPOINT)]:
            raise SystemExit("контроль относится к другому чекпойнту KEEP_rescue")
        bank_path, scenes, checked, missing = build_bank(args.workers, identity["excluded_c2"])
        files = control.pin((bank_path, previous_report, confirm.OUT / "plan.json",
                             fit.CHECKPOINT, fit.REPORT, control.CHECKPOINT, control.REPORT))
        plan = dict(protocol=PROTOCOL, code=code_shas(), env=col.ENV, space=SPACE, task=fit.TASK,
                    policies=list(POLICIES), contrasts=[list(pair) for pair in CONTRASTS],
                    primary_rule=PRIMARY_RULE, source=identity["source"], files=files, scenes=scenes, previous=checked,
                    missing=missing, selection=trained["selection"])
        plan["sha256"] = kcf.canon_sha(plan)
        pc.save_json(str(path), plan)
        print(f"{path}: {N} сцен, {DEV} smoke, {N * len(POLICIES)} эпизодов")
        if missing:
            print("На хосте отсутствуют прежние банки или манифесты " + ", ".join(missing))
    finally:
        lock.release()


def resources(card, plan):
    prep = pc.load_prepare()
    identity, weights = pilot.projections(prep)
    trained, random = control.projection(plan["source"])
    if source_ids(prep) != plan["source"] or trained["selection"] != plan["selection"]:
        raise SystemExit("источник T32_s0 или контроль отличаются от плана")
    card.kcf.bind_device(torch, card.idx, card.g)
    source, base = card.source(prep, fit.SEED)
    io = source["io"]
    width = base.dec.readout.mlp[-1].in_features + 1
    rescue = weights["KEEP_rescue"]
    if (not np.array_equal(io.inp.max_act_q, plan["source"]["scale_q"])
            or [v.tolist() for v in bounds(base)] != identity["bounds"]
            or rescue.shape != (6, width) or random.shape != rescue.shape):
        raise SystemExit("масштаб, границы или размер проекции отличаются от обучения")
    sim = card.sim(SPACE, BANK)
    return sim, io, {"T32": base, "KEEP_rescue": fit.LeafArm(base, rescue.to(card.device)),
                     control.POLICY: fit.LeafArm(base, random.to(card.device))}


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
        zero = fit.LeafArm(base, torch.zeros_like(agents["KEEP_rescue"].projection))
        rows = []
        for scene in (s for s in plan["scenes"] if s["dev"]):
            ref, _ = pilot.run(sim, io, base, scene)
            null, _ = pilot.run(sim, io, zero, scene)
            if (null["actions"].tobytes() != ref["actions"].tobytes()
                    or any(null[k] != ref[k] for k in kh.SUMMARY)):
                raise SystemExit(f"{scene['case_id']}: нулевая проекция изменила эпизод T32")
            for name in POLICIES[1:]:
                _, stats = pilot.run(sim, io, agents[name], scene)
                rows.append(dict(stats, case_id=scene["case_id"], policy=name))
                print(f"{scene['case_id']} {name}: изменено {stats['changed_chunks']}/"
                      f"{stats['heavy_calls']} чанков", flush=True)
        pc.save_json(str(path), dict(plan=plan["sha256"], admitted=True, rows=rows,
                                    env=card.kcf.env_versions()))
        print(f"Допуск {path}")
    finally:
        card.close()


def result_path(scene, name):
    return DATA / "episodes" / scene["case_id"] / f"{name}.json"


def collect(args):
    plan = load_plan()
    scenes = [s for s in plan["scenes"] if not s["dev"]]
    lock = kcf.Lock(str(DATA / ".collect.lock"), "сбор сравнения K-46", kcf.Busy)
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
                        row.update(plan=plan["sha256"], policy=name, case_id=scene["case_id"],
                                   gpu_uuid=card.g["uuid"], host=socket.gethostname())
                        pc.save_json(str(path), row)
                    print(f"{len(POLICIES) * i + j}/{len(POLICIES) * len(scenes)} "
                          f"{scene['case_id']} {name}: успех {int(row['summary']['success'])}", flush=True)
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
    outcomes = {name: {s: r["summary"]["success"] for s, r in episodes.items()}
                for name, episodes in rows.items()}
    states = sorted(outcomes["T32"])
    mixed = [s[1] for s in states if len({rows[name][s]["gpu_uuid"] for name in POLICIES}) > 1]
    rule = plan["primary_rule"]
    result = dict(plan=plan["sha256"], selection=plan["selection"], scenes=len(states),
                  primary=rule["contrast"], primary_rule=rule, mixed_gpu_scenes=mixed,
                  sr={name: paired.equal_weight(outcomes[name], states) for name in POLICIES},
                  comparisons={}, executed_shift_rms={})
    for name, episodes in rows.items():
        scalars = 6 * sum(r["summary"]["steps"] for r in episodes.values())
        result["executed_shift_rms"][name] = (sum(r["squared_shift"] for r in episodes.values()) / scalars) ** 0.5
    for left, right in CONTRASTS:
        label = f"{left} − {right}"
        stats = paired.compare(outcomes[left], outcomes[right], states, boot_n=10000, boot_seed=46123)
        stats["net"] = stats["gain"] - stats["loss"]
        result["comparisons"][label] = stats
        lo, hi = (100 * x for x in stats["ci95"])
        print(f"{label}: W/L/D {stats['gain']}/{stats['loss']}/{stats['net']:+d}, "
              f"ΔSR {100 * stats['d_sr_equal_weight']:+.1f} п.п., 95% [{lo:+.1f}; {hi:+.1f}], "
              f"p={stats['mcnemar_p']:.4g}")
    primary = result["comparisons"][rule["contrast"]]
    result["primary_confirmed"] = primary["net"] >= rule["min_net"] and primary["mcnemar_p"] <= rule["alpha"]
    path = OUT / "analysis.json"
    pc.save_json(str(path), result)
    print(f"Критерий эффекта отбора: {'пройден' if result['primary_confirmed'] else 'не пройден'}")
    print(f"Сохранено {path}")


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
