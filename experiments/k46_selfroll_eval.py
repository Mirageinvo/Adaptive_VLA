#!/usr/bin/env python3
"""K-46: T32, KEEP-only и KEEP плюс спасения на общих новых стартах."""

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
import k46_selfroll_fit as fit
from k48_eval import previous_cases, read_result, rollout
from k48_feedback import bounds
from k48_train import positive, source_ids


OUT, DATA = fit.OUT / "pilot", fit.DATA / "pilot"
BANK = str(DATA / "bank")
SPACE, DEV = 49, 2
POLICIES = ("T32", *fit.POLICIES)


def code_shas():
    files = ("k46_selfroll_eval.py", "k48_eval.py", "k33_bank.py",
             "k36_bank.py", "k36_harness.py", "k40b_eval_base.py", "k15h_analyze.py")
    return fit.code_shas() | {f: kcf.sha256(Path(__file__).with_name(f)) for f in files}


def projections(prep):
    report = pc.load_json(fit.REPORT)
    if report["checkpoint_sha256"] != kcf.sha256(fit.CHECKPOINT):
        raise SystemExit("чекпойнт K-46 изменился после обучения")
    saved = torch.load(fit.CHECKPOINT, map_location="cpu", weights_only=True)
    identity, weights = saved["input"], saved["projections"]
    if (identity != report["input"] or identity["protocol"] != fit.PROTOCOL
            or identity["source"] != source_ids(prep) or identity["code"] != fit.code_shas()
            or set(weights) != set(fit.POLICIES)
            or any(v.ndim != 2 or v.shape[0] != 6 or not torch.isfinite(v).all() for v in weights.values())):
        raise SystemExit("чекпойнт K-46 не соответствует источнику T32 или отчёту")
    return identity, weights


def build_bank(n, workers, excluded):
    seen, seeds, checked, missing = previous_cases(excluded)
    k48_bank = Path(bank.task_path(48, fit.TASK, "data/k48/feedback/v1/pilot/bank"))
    if k48_bank.exists():
        with np.load(k48_bank, allow_pickle=False) as z:
            seen.update(z["sig"].tolist())
            seeds.update(z["seed"].tolist())
        checked[str(k48_bank)] = kcf.sha256(k48_bank)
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
            cases, _ = bank.select(candidates, n + DEV, set(seen), official)
            if len(cases) == n + DEV:
                break
        else:
            raise SystemExit(f"допустимых сцен {len(cases)}/{n + DEV}")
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
                      dict(pos=i, dev=i >= n))
    path = bank.save_task(SPACE, fit.TASK, cases, meta, BANK)
    return path, scenes, checked, missing


def load_plan():
    plan = pc.load_json(OUT / "plan.json")
    pinned = {k: v for k, v in plan.items() if k != "sha256"}
    if (plan["sha256"] != kcf.canon_sha(pinned) or plan["protocol"] != fit.PROTOCOL
            or plan["code"] != code_shas() or plan["env"] != col.ENV or plan["space"] != SPACE
            or plan["policies"] != list(POLICIES)
            or any(kcf.sha256(p) != sha for p, sha in plan["files"].items())):
        raise SystemExit("план, банк, код или веса K-46 изменились")
    return plan


def prepare(args):
    lock = kcf.Lock(str(OUT / ".prepare.lock"), "банк оценки K-46", kcf.Busy)
    try:
        path = OUT / "plan.json"
        if path.exists():
            plan = load_plan()
            if plan["n"] != args.scenes:
                raise SystemExit("банк K-46 уже закреплён на другом числе сцен")
        else:
            identity, _ = projections(pc.load_prepare())
            bank_path, scenes, checked, missing = build_bank(args.scenes, args.workers, identity["excluded_c2"])
            files = {str(f): kcf.sha256(f) for f in (bank_path, fit.CHECKPOINT, fit.REPORT)}
            plan = dict(protocol=fit.PROTOCOL, code=code_shas(), env=col.ENV, space=SPACE,
                        policies=list(POLICIES), n=args.scenes, scenes=scenes, files=files,
                        source=identity["source"], previous=checked, missing=missing)
            plan["sha256"] = kcf.canon_sha(plan)
            pc.save_json(str(path), plan)
        print(f"{path}: {plan['n']} сцен и {DEV} smoke")
    finally:
        lock.release()


def resources(card, plan):
    prep = pc.load_prepare()
    identity, weights = projections(prep)
    if identity["source"] != plan["source"]:
        raise SystemExit("источник T32_s0 отличается от плана")
    card.kcf.bind_device(torch, card.idx, card.g)
    source, base = card.source(prep, fit.SEED)
    io = source["io"]
    width = base.dec.readout.mlp[-1].in_features + 1
    if (not np.array_equal(io.inp.max_act_q, plan["source"]["scale_q"])
            or [v.tolist() for v in bounds(base)] != identity["bounds"]
            or any(v.shape != (6, width) for v in weights.values())):
        raise SystemExit("масштаб, границы или размер проекции K-46 отличаются от обучения")
    sim = card.sim(SPACE, BANK)
    agents = {"T32": base}
    for name in fit.POLICIES:
        agents[name] = fit.LeafArm(base, weights[name].to(card.device))
    return sim, io, agents, fit.LeafArm(base, torch.zeros((6, width), device=card.device))


def run(sim, io, agent, scene):
    episode, stats = rollout(sim, io, agent, scene)
    if isinstance(agent, fit.LeafArm):
        calls = episode["calls"]
        keep = io.scale(np.stack([c["rec"]["keep"] for c in calls]))
        for baseline, call in zip(keep, calls):
            t, k = call["tau"], call["k"]
            delta = episode["actions"][t:t + k, :6] - baseline[:k, :6]
            stats["changed_chunks"] += int(np.any(delta != 0))
            stats["squared_shift"] += float(np.square(delta, dtype=np.float64).sum())
    return episode, stats


def admission_path(card):
    return OUT / "smoke" / f"{socket.gethostname()}__{card.g['uuid']}.json"


def smoke(args):
    plan = load_plan()
    card = Card(args.device)
    try:
        path = admission_path(card)
        pc.save_json(str(path), dict(plan=plan["sha256"], admitted=False))
        sim, io, agents, zero = resources(card, plan)
        rows = []
        for scene in (s for s in plan["scenes"] if s["dev"]):
            base, _ = run(sim, io, agents["T32"], scene)
            null, _ = run(sim, io, zero, scene)
            if (null["actions"].tobytes() != base["actions"].tobytes()
                    or any(null[k] != base[k] for k in kh.SUMMARY)):
                raise SystemExit(f"{scene['case_id']}: нулевая проекция изменила эпизод T32")
            for name in fit.POLICIES:
                _, stats = run(sim, io, agents[name], scene)
                rows.append(dict(stats, policy=name, case_id=scene["case_id"]))
                print(f"{scene['case_id']} {name}: изменено {stats['changed_chunks']}/"
                      f"{stats['heavy_calls']} чанков", flush=True)
        active = any(r["changed_chunks"] for r in rows if r["policy"] == "KEEP_rescue")
        pc.save_json(str(path), dict(plan=plan["sha256"], admitted=active, rows=rows,
                                    env=card.kcf.env_versions()))
        if not active:
            raise SystemExit(f"{path}: KEEP + спасения воспроизвёл T32 на сценах smoke")
        print(f"Допуск {path}")
    finally:
        card.close()


def result_path(scene, name):
    return DATA / "episodes" / scene["case_id"] / f"{name}.json"


def collect(args):
    plan = load_plan()
    scenes = [s for s in plan["scenes"] if not s["dev"]]
    lock = kcf.Lock(str(DATA / ".collect.lock"), "оценка K-46", kcf.Busy)
    try:
        card = Card(args.device)
        try:
            permit_path = admission_path(card)
            permit = pc.load_json(permit_path) if permit_path.is_file() else {}
            if (not permit.get("admitted") or permit["plan"] != plan["sha256"]
                    or permit["env"] != card.kcf.env_versions()):
                raise SystemExit("нужен успешный smoke этого плана на этой карте")
            sim, io, agents, _ = resources(card, plan)
            for i, scene in enumerate(scenes):
                for j, name in enumerate(POLICIES, 1):
                    path = result_path(scene, name)
                    if path.exists():
                        row = read_result(path, plan, scene, name)
                    else:
                        _, row = run(sim, io, agents[name], scene)
                        row.update(plan=plan["sha256"], policy=name, case_id=scene["case_id"])
                        pc.save_json(str(path), row)
                    print(f"{i * len(POLICIES) + j}/{len(scenes) * len(POLICIES)} "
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
    rows = {name: {(fit.TASK, s["case_id"]): read_result(result_path(s, name), plan, s, name)
                   for s in scenes} for name in POLICIES}
    outcomes = {name: {s: r["summary"]["success"] for s, r in v.items()} for name, v in rows.items()}
    states = sorted(outcomes["T32"])
    result = dict(plan=plan["sha256"], scenes=len(states),
                  sr={v: paired.equal_weight(outcomes[v], states) for v in POLICIES},
                  comparisons={}, metrics={})
    for left, right in (("KEEP_rescue", "T32"), ("KEEP_rescue", "KEEP_only"), ("KEEP_only", "T32")):
        stats = paired.compare(outcomes[left], outcomes[right], states, boot_n=10000, boot_seed=46013)
        stats["net"] = stats["gain"] - stats["loss"]
        result["comparisons"][f"{left} − {right}"] = stats
        print(f"{left} − {right}, W/L/D {stats['gain']}/{stats['loss']}/{stats['net']:+d}, "
              f"ΔSR {100 * stats['d_sr_equal_weight']:+.1f} п.п.")
    for name, episodes in rows.items():
        n = 6 * sum(r["summary"]["steps"] for r in episodes.values())
        result["metrics"][name] = dict(executed_shift_rms=(sum(r["squared_shift"] for r in episodes.values()) / n) ** 0.5,
                                       heavy_calls=sum(r["heavy_calls"] for r in episodes.values()))
    path = OUT / "analysis.json"
    pc.save_json(str(path), result)
    print(f"Сохранено {path}")


def main():
    p = argparse.ArgumentParser(description=__doc__)
    sub = p.add_subparsers(dest="command", required=True)
    cmd = sub.add_parser("prepare")
    cmd.add_argument("--scenes", type=positive, default=32)
    cmd.add_argument("--workers", type=positive, default=2)
    cmd.set_defaults(handler=prepare)
    for name, handler in (("smoke", smoke), ("collect", collect)):
        cmd = sub.add_parser(name)
        cmd.add_argument("--device", required=True)
        cmd.set_defaults(handler=handler)
    sub.add_parser("analyze").set_defaults(handler=analyze)
    args = p.parse_args()
    args.handler(args)


if __name__ == "__main__":
    main()
