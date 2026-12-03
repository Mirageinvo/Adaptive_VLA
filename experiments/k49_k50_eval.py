#!/usr/bin/env python3
"""Парный Screen K-49 и K-50 на 96 новых физических сценах t8."""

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
import k37_bank as c2
import k37_confirm as kcf
from k40b_eval_base import Card, file_hash_ok
import k46_selfroll_eval as screen46
from k48_eval import previous_cases, read_result, rollout
from k48_train import checked_json as bundle_json, BUNDLE, positive, source_ids
import k49_actor_fit as fit49
import k49_k50_actor as common
import k50_actor_fork as fit50


PROTOCOL = "k49-k50-screen-v1"
OUT = Path("reports/k49_k50/screen/v1")
DATA = Path("data/k49_k50/screen/v1")
RUNS = {"k49": (490, ("K49",)), "k50": (500, ("K50",)), "joint": (495, ("K49", "K50"))}
N, DEV, NET_GATE = 96, 2, 5


def code_shas():
    files = ("k49_k50_eval.py", "k15h_analyze.py", "k33_bank.py", "k36_bank.py",
             "k37_bank.py", "k46_selfroll_eval.py", "k48_eval.py")
    return common.code_shas() | {f: kcf.sha256(Path(__file__).with_name(f)) for f in files}


def frozen_actor(method, prep, base=None):
    module, validation = ((fit49, fit49.OUT / "validate.json") if method == "K49"
                          else (fit50, fit50.OUT / "dev.json"))
    report = pc.load_json(module.FIT_REPORT)
    if report["checkpoint_sha256"] != kcf.sha256(module.CHECKPOINT):
        raise SystemExit(f"{method}: веса отличаются от отчёта обучения")
    saved, actor = common.load_checkpoint(module.CHECKPOINT, method, prep, base=base)
    valid = pc.load_json(validation)
    expected_plan = report["input"]["plan"] if method == "K49" else report["input"]["plans"][0]
    if (saved["report"] != report["input"] or report["input"]["code"] != module.code_shas()
            or valid["plan"] != expected_plan
            or valid["actor_hash"] != saved["actor_hash"]):
        raise SystemExit(f"{method}: проверка на отложенных наблюдениях относится к другим весам")
    if method == "K50":
        fit50.check_dev_admission(valid, saved["report"])
    files = {str(f): kcf.sha256(f) for f in (module.FIT_REPORT, module.CHECKPOINT, validation)}
    return actor, files


def excluded_archive():
    path = bank.task_path(c2.SPACE, common.TASK, c2.BANK_DIR)
    if Path(path).exists():
        pinned = pc.load_json(c2.MANIFEST)["files"][path]
        if not file_hash_ok(path, pinned):
            raise SystemExit("банк c2 отличается от манифеста")
        with np.load(path, allow_pickle=False) as z:
            return dict(sig=z["sig"].tolist(), seed=z["seed"].tolist())
    return bundle_json(BUNDLE / "manifest.json")["excluded_c2"]


def bank_root(run):
    return str(DATA / run / "bank")


def build_bank(run, workers):
    space, _ = RUNS[run]
    seen, seeds, checked, missing = previous_cases(excluded_archive())
    banks = [(48, "data/k48/feedback/v1/pilot/bank"), (screen46.SPACE, screen46.BANK)]
    banks += [(v[0], bank_root(k)) for k, v in RUNS.items() if k != run]
    for past_space, directory in banks:
        path = bank.task_path(past_space, common.TASK, directory)
        if Path(path).exists():
            with np.load(path, allow_pickle=False) as z:
                seen.update(z["sig"].tolist())
                seeds.update(z["seed"].tolist())
            checked[path] = kcf.sha256(path)
    official = set(bank.official_joint_sigs(common.TASK))
    candidates = []
    with p33.pool(workers) as pool:
        for start in range(0, 480, 12):
            batch = pool.map(bank._gen_job, [(space, common.TASK, i) for i in range(start, start + 12)])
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
        replay = pool.map(bank._replay_job, [(space, common.TASK, c, meta) for c in cases])
    scenes = []
    for i, (case, repeat) in enumerate(zip(cases, replay)):
        if (not repeat["ok"] or repeat["case_id"] != case["case_id"] or not repeat["finite"]
                or repeat["success"] or repeat["done"]
                or any(case[k] != repeat[k] for k in ("init_hash", "init_hash_full"))):
            raise SystemExit(f"{case['case_id']}: холодный повтор не пройден")
        scenes.append({k: case[k] for k in ("case_id", "init_hash", "init_hash_full", "seed")} |
                      dict(pos=i, dev=i >= N))
    return bank.save_task(space, common.TASK, cases, meta, bank_root(run)), scenes, checked, missing


def plan_path(run):
    return OUT / run / "plan.json"


def load_plan(run):
    path = plan_path(run)
    plan = pc.load_json(path)
    space, methods = RUNS[run]
    if (plan["sha256"] != kcf.canon_sha({k: v for k, v in plan.items() if k != "sha256"})
            or plan["protocol"] != PROTOCOL or plan["code"] != code_shas() or plan["space"] != space
            or plan["policies"] != ["T32", *methods] or plan["environment"] != col.ENV
            or plan["run"] != run or plan["decision_net"] != NET_GATE or len(plan["scenes"]) != N + DEV
            or any(kcf.sha256(p) != sha for p, sha in plan["files"].items())):
        raise SystemExit(f"{path}: план, банк или замороженные артефакты изменились")
    return plan


def prepare(args):
    path = plan_path(args.run)
    lock = kcf.Lock(str(OUT / ".prepare.lock"), "новый банк Screen", kcf.Busy)
    try:
        if path.exists():
            load_plan(args.run)
            print(f"{path}: банк и веса уже закреплены")
            return
        space, methods = RUNS[args.run]
        prep = pc.load_prepare()
        files = {}
        for method in methods:
            _, pinned = frozen_actor(method, prep)
            files.update(pinned)
        bank_path, scenes, previous, missing = build_bank(args.run, args.workers)
        files[bank_path] = kcf.sha256(bank_path)
        plan = dict(protocol=PROTOCOL, code=code_shas(), run=args.run, space=space, task=common.TASK,
                    environment=col.ENV, policies=["T32", *methods], source=source_ids(prep),
                    decision_net=NET_GATE, files=files, scenes=scenes, previous=previous, missing=missing)
        plan["sha256"] = kcf.canon_sha(plan)
        pc.save_json(str(path), plan)
        print(f"{path}: {N} сцен, {DEV} smoke, политик {len(plan['policies'])}")
        if missing:
            print("На хосте отсутствуют манифесты " + ", ".join(missing))
    finally:
        lock.release()


class CompareArm(common.ObservationArm):
    """Исполнение кандидата с журналированием исходной команды на том же входе."""

    def __init__(self, base, candidate, name):
        super().__init__(base)
        self.candidate, self.name = candidate, name

    def decide(self, batch, po, state8, elapsed):
        keep, rec = super().decide(batch, po, state8, elapsed)
        cmd, route, _ = common.changed_command(self, self.candidate, keep, rec,
                                               fixed_route=self.name == "K50")
        updated = dict(rec, keep=keep, a_codec=cmd, route_changed=route != rec["r"])
        self.last = dict(rec=updated)
        return cmd, updated


def resources(card, plan):
    prep = pc.load_prepare()
    if source_ids(prep) != plan["source"]:
        raise SystemExit("источник T32_s0 отличается от плана")
    card.kcf.bind_device(torch, card.idx, card.g)
    source, base = card.source(prep, common.SEED)
    io = source["io"]
    if not np.array_equal(io.inp.max_act_q, plan["source"]["scale_q"]):
        raise SystemExit("масштабирование T32 отличается от плана")
    sim = card.sim(plan["space"], bank_root(plan["run"]))
    candidates = {name: frozen_actor(name, prep, base)[0] for name in plan["policies"][1:]}
    agents = {"T32": base} | {name: CompareArm(base, actor, name) for name, actor in candidates.items()}
    return sim, io, agents, {name: kh.make_arm(torch, prep, "T32_s0", source, actor=actor)
                             for name, actor in candidates.items()}


def run_episode(sim, io, agent, scene):
    ep, stats = rollout(sim, io, agent, scene)
    stats["changed_routes"] = 0
    if isinstance(agent, CompareArm):
        calls = ep["calls"]
        baseline = io.scale(np.stack([c["rec"]["keep"] for c in calls]))
        for keep, call in zip(baseline, calls):
            t, k = call["tau"], call["k"]
            delta = ep["actions"][t:t + k, :6] - keep[:k, :6]
            stats["changed_routes"] += int(call["rec"]["route_changed"])
            stats["changed_chunks"] += int(np.any(delta != 0))
            stats["squared_shift"] += float(np.square(delta, dtype=np.float64).sum())
    return ep, stats


def admission_path(plan, card):
    return OUT / plan["run"] / "smoke" / f"{socket.gethostname()}__{card.g['uuid']}.json"


def smoke(args):
    plan = load_plan(args.run)
    card = Card(args.device)
    try:
        path = admission_path(plan, card)
        pc.save_json(str(path), dict(plan=plan["sha256"], admitted=False))
        sim, io, agents, reference = resources(card, plan)
        rows = []
        for scene in (s for s in plan["scenes"] if s["dev"]):
            for name in reference:
                ep, row = run_episode(sim, io, agents[name], scene)
                expected, _ = rollout(sim, io, reference[name], scene)
                if (ep["actions"].tobytes() != expected["actions"].tobytes()
                        or any(ep[k] != expected[k] for k in kh.SUMMARY)):
                    raise col.Mismatch(f"{scene['case_id']} {name}: измерение сдвига изменило исполнение актора")
                rows.append(dict(row, policy=name, case_id=scene["case_id"]))
                print(f"{scene['case_id']} {name}: изменено {row['changed_chunks']}/{row['heavy_calls']} чанков")
        pc.save_json(str(path), dict(plan=plan["sha256"], admitted=True, rows=rows,
                                    env=card.kcf.env_versions()))
        print(f"Допуск {path}")
    finally:
        card.close()


def path_for(plan, scene, name):
    return DATA / plan["run"] / "episodes" / scene["case_id"] / f"{name}.json"


def collect(args):
    plan = load_plan(args.run)
    scenes = [s for s in plan["scenes"] if not s["dev"]]
    lock = kcf.Lock(str(DATA / args.run / ".collect.lock"), "Screen по исходам", kcf.Busy)
    try:
        card = Card(args.device)
        try:
            path = admission_path(plan, card)
            permit = pc.load_json(path) if path.exists() else {}
            if (not permit.get("admitted") or permit["plan"] != plan["sha256"]
                    or permit["env"] != card.kcf.env_versions()):
                raise SystemExit("нужен успешный smoke этого плана на этой карте")
            sim, io, agents, _ = resources(card, plan)
            n = len(agents)
            for i, scene in enumerate(scenes):
                for j, (name, agent) in enumerate(agents.items(), 1):
                    path = path_for(plan, scene, name)
                    if path.exists():
                        row = read_result(path, plan, scene, name)
                    else:
                        _, row = run_episode(sim, io, agent, scene)
                        row.update(plan=plan["sha256"], policy=name, case_id=scene["case_id"])
                        pc.save_json(str(path), row)
                    print(f"{i * n + j}/{N * n} {scene['case_id']} {name}: успех "
                          f"{int(row['summary']['success'])}", flush=True)
        finally:
            card.close()
    finally:
        lock.release()


def analyze(args):
    plan = load_plan(args.run)
    scenes = [s for s in plan["scenes"] if not s["dev"]]
    paths = [path_for(plan, s, name) for name in plan["policies"] for s in scenes]
    done = sum(p.is_file() for p in paths)
    if done != len(paths):
        raise SystemExit(f"готово {done}/{len(paths)} эпизодов")
    rows = {name: {(common.TASK, s["case_id"]): read_result(path_for(plan, s, name), plan, s, name)
                   for s in scenes} for name in plan["policies"]}
    y = {name: {s: r["summary"]["success"] for s, r in v.items()} for name, v in rows.items()}
    states = sorted(y["T32"])
    result = dict(plan=plan["sha256"], scenes=len(states),
                  sr={name: paired.equal_weight(v, states) for name, v in y.items()}, comparisons={})
    for name in plan["policies"][1:]:
        r = paired.compare(y[name], y["T32"], states, boot_n=10000, boot_seed=49017)
        samples = list(rows[name].values())
        n = 6 * sum(row["summary"]["steps"] for row in samples)
        calls = sum(row["heavy_calls"] for row in samples)
        net = r["gain"] - r["loss"]
        r.update(net=net, pass_screen=net >= NET_GATE,
                 changed_chunk_fraction=sum(row["changed_chunks"] for row in samples) / calls,
                 changed_route_fraction=sum(row["changed_routes"] for row in samples) / calls,
                 executed_rms=(sum(row["squared_shift"] for row in samples) / n) ** 0.5)
        result["comparisons"][f"{name} − T32"] = r
        lo, hi = (100 * x for x in r["ci95"])
        print(f"{name} − T32: W/L/D {r['gain']}/{r['loss']}/{net:+d}, "
              f"ΔSR {100 * r['d_sr_equal_weight']:+.1f} п.п., 95% [{lo:+.1f}; {hi:+.1f}]")
    path = OUT / args.run / "analysis.json"
    pc.save_json(str(path), result)
    print(f"Сохранено {path}")


def main():
    p = argparse.ArgumentParser(description=__doc__)
    sub = p.add_subparsers(dest="command", required=True)
    for name, handler in (("prepare", prepare), ("smoke", smoke), ("collect", collect), ("analyze", analyze)):
        cmd = sub.add_parser(name)
        cmd.add_argument("--run", choices=tuple(RUNS), required=True)
        if name == "prepare":
            cmd.add_argument("--workers", type=positive, default=2)
        if name in {"smoke", "collect"}:
            cmd.add_argument("--device", required=True)
        cmd.set_defaults(handler=handler)
    args = p.parse_args()
    args.handler(args)


if __name__ == "__main__":
    main()
