#!/usr/bin/env python3
"""K-47: парный пилот T32_s0 и фиксированной DCT-головы на 60 новых сценах."""

import argparse
from copy import deepcopy
from pathlib import Path
import socket
import time

import numpy as np
import torch

import k15h_analyze as paired
import k31_collect as col
import k33_bank as bank
import k33_protocol as p33
import k36_harness as kh
import k36_protocol as pc
import k37_confirm as kcf
from k37_bank import k33_seen
from k40b_eval_base import Card, PREV, MANIFEST, file_hash_ok
from k40b_train import compose_np
from k47_train import CHECKPOINT, REPORT, FixedDCTHead, PROTOCOL as HEAD_PROTOCOL


PROTOCOL = "k47-dct-fixed4-pilot-v1"
TASKS, DEV, SPACE = tuple(range(10)), (6, 8), 47
PER_TASK, N_CODES, BOOT = 6, 4, dict(boot_n=10000, boot_seed=47013)
POLICIES = ("T32", "DCT")
OUT = Path("reports/k47/haar/v1/pilot")
DATA = Path("data/k47/haar/v1/pilot")
CODE = ("k47_eval.py", "k47_train.py", "k47_tokenizer.py", "k40b_train.py",
        "k31_collect.py", "k33_bank.py", "k36_bank.py", "k32_policy.py",
        "k40b_eval_base.py", "k15h_analyze.py")
PREVIOUS_MANIFESTS = (*PREV[1:], MANIFEST, "reports/k42/recovery/v1/bank_manifest.json",
                      "reports/k43/handoff/v1/pilot/bank_manifest.json")


def code_shas():
    return {f: kcf.sha256(Path(__file__).with_name(f)) for f in CODE}


def head_inputs(checkpoint, report_path, prep):
    report = pc.load_json(report_path)
    if pc.sha(checkpoint) != report["checkpoint_sha1"]:
        raise SystemExit("чекпойнт DCT не соответствует отчёту обучения")
    saved = torch.load(checkpoint, map_location="cpu", weights_only=True)
    meta = saved["meta"]
    if (meta != report["meta"] or meta["protocol"] != HEAD_PROTOCOL
            or meta["best_epoch"] != report["best"]["epoch"]
            or meta["coefficients"] != list(range(N_CODES)) or meta["bits"] != 144):
        raise SystemExit("неверный чекпойнт фиксированной DCT-головы")
    if not report["best"]["macro_rmse"]["command"] < report["baseline"]["macro_rmse"]["command"]:
        raise SystemExit("RMSE обученной головы не улучшился на val")
    seed = prep["k32"]["seeds"]["0"]
    cache = meta["cache_meta"]
    if cache.get("k36_prepare_sha1") != prep["sha1"]:
        raise SystemExit("SHA подготовки K-36 отличается от обучающего кэша DCT")
    if (cache["policy"] != "T32_s0" or cache["actor_hash"] != seed["T"]["actor_hash"]
            or cache["source_weights_hash"] != seed["source"]["weights_hash"]):
        raise SystemExit("T32_s0 отличается от источника обучающего кэша DCT")
    head = FixedDCTHead(meta["s_dim"])
    inverse = head.inverse.clone()
    head.load_state_dict(saved["weights"])
    if (not all(torch.isfinite(v).all() for v in head.state_dict().values())
            or not torch.equal(head.inverse, inverse)
            or not torch.all(head.std > 0) or not torch.all(head.quant_step >= 0)
            or not torch.all(head.action_half > 0) or not torch.all(head.upper > head.lower)):
        raise SystemExit("некорректные веса или шкалы DCT")
    return head.eval(), meta


def previous_cases():
    seen, seeds = k33_seen()
    checked = {}
    for path in PREVIOUS_MANIFESTS:
        if not Path(path).exists():
            continue
        manifest = pc.load_json(path)
        if manifest.get("space") == SPACE:
            raise SystemExit(f"пространство {SPACE} уже занято в {path}")
        for f, sha in manifest["files"].items():
            if not Path(f).is_file() or not file_hash_ok(f, sha):
                raise SystemExit(f"файл прежнего банка отсутствует или изменён {f}")
            with np.load(f, allow_pickle=False) as data:
                seen.update(str(sig) for sig in data["sig"])
                seeds.update(int(seed) for seed in data["seed"])
        checked[path] = kcf.sha256(path)
    return seen, seeds, checked


def build_bank(workers):
    seen, seeds, previous = previous_cases()
    missing = [p for p in PREVIOUS_MANIFESTS if p not in previous]
    print("Подписи и seed банка K-33 учтены.", flush=True)
    if previous:
        print("Сверены дополнительные банки " + ", ".join(previous), flush=True)
    if missing:
        print("На хосте отсутствуют манифесты " + ", ".join(missing), flush=True)
    files, scenes, jobs = {}, [], []
    with p33.pool(workers) as pool:
        for task in TASKS:
            official = set(bank.official_joint_sigs(task))
            want = PER_TASK + int(task in DEV)
            candidates = []
            for start in range(0, 480, 12):
                batch = pool.map(bank._gen_job, [(SPACE, task, i) for i in range(start, start + 12)])
                candidates.extend(r for r in batch if r["seed"] not in seeds)
                cases, _ = bank.select(candidates, want, set(seen), official)
                if len({c["seed"] for c in cases}) != len(cases):
                    raise SystemExit(f"t{task}: кандидаты имеют одинаковый seed")
                if len(cases) == want:
                    break
            else:
                raise SystemExit(f"t{task}: допустимых сцен {len(cases)}/{want}")
            meta = cases[0]["meta"]
            if any(c["meta"] != meta for c in cases):
                raise SystemExit(f"t{task}: модели среды в сценах различаются")
            seen.update(c["sig"] for c in cases)
            seeds.update(c["seed"] for c in cases)
            path = bank.save_task(SPACE, task, cases, meta, str(DATA / "bank"))
            files[path] = kcf.sha256(path)
            for pos, c in enumerate(cases):
                scenes.append(dict(task=task, pos=pos, case_id=c["case_id"], seed=c["seed"],
                                   init_hash=c["init_hash"], init_hash_full=c["init_hash_full"],
                                   dev=pos == PER_TASK))
                jobs.append((SPACE, task, c, meta))
            print(f"t{task}: {PER_TASK} сцен" + (" и smoke" if task in DEV else ""), flush=True)
        checks = pool.map(bank._replay_job, jobs)
    for scene, run in zip(scenes, checks):
        if (not run["ok"] or run["case_id"] != scene["case_id"] or not run["finite"]
                or run["success"] or run["done"]
                or any(run[k] != scene[k] for k in ("init_hash", "init_hash_full"))):
            raise SystemExit(f"{scene['case_id']}: холодный повтор сцены не пройден")
    return files, scenes, previous, missing


def load_plan():
    plan = pc.load_json(OUT / "plan.json")
    if (plan.get("protocol") != PROTOCOL or plan["code"] != code_shas()
            or plan["env"] != col.ENV or plan["space"] != SPACE
            or plan["sha256"] != kcf.canon_sha({k: v for k, v in plan.items() if k != "sha256"})):
        raise SystemExit("план K-47 или закреплённый код изменился")
    if any(kcf.sha256(p) != sha for p, sha in plan["files"].items()):
        raise SystemExit("закреплённый банк или чекпойнт K-47 изменился")
    return plan


def prepare(args):
    lock = kcf.Lock(str(OUT / ".prepare.lock"), "подготовка K-47", kcf.Busy)
    try:
        path = OUT / "plan.json"
        if path.exists():
            plan = load_plan()
            if (plan["checkpoint"], plan["train_report"]) != (str(args.checkpoint), str(args.train_report)):
                raise SystemExit("план K-47 уже закреплён для другого чекпойнта или отчёта")
            print(f"{path} SHA {plan['sha256']}")
            return
        prep = pc.load_prepare()
        _, meta = head_inputs(args.checkpoint, args.train_report, prep)
        files, scenes, previous, missing = build_bank(args.workers)
        files.update({str(p): kcf.sha256(p) for p in (args.checkpoint, args.train_report)})
        plan = dict(protocol=PROTOCOL, code=code_shas(), space=SPACE, env=col.ENV,
                    files=files, scenes=scenes, previous_manifests=previous,
                    missing_previous_manifests=missing,
                    checkpoint=str(args.checkpoint), train_report=str(args.train_report),
                    best_epoch=meta["best_epoch"], k36_prepare_sha1=prep["sha1"])
        plan["sha256"] = kcf.canon_sha(plan)
        pc.save_json(str(path), plan)
        print(f"{path} SHA {plan['sha256']}. Эпоха {plan['best_epoch']}, "
              f"{len(scenes) - len(DEV)} сцен пилота, {len(DEV)} smoke. Холодный повтор пройден.")
    finally:
        lock.release()


class DCTArm:
    def __init__(self, base, head, check_numpy=False):
        self.base, self.head, self.check_numpy = base, head, check_numpy
        self.cpu_seconds = 0.0
        self.half = head.action_half.numpy()
        self.lo, self.hi = head.lower.numpy(), head.upper.numpy()

    def begin(self, task, init):
        self.base.begin(task, init)
        self.cpu_seconds = 0.0

    def decide(self, batch, po, state8, elapsed):
        self.base.call = self.call
        keep, rec = self.base.decide(batch, po, state8, elapsed)
        start = time.perf_counter()
        with torch.no_grad():
            command, delta = self.head(torch.from_numpy(rec["S"][None]),
                                       torch.from_numpy(keep[None]))
        self.cpu_seconds += time.perf_counter() - start
        cmd, d = command.numpy()[0], delta.numpy()[0]
        if not np.isfinite(cmd).all() or cmd[:, 6].tobytes() != keep[:, 6].tobytes():
            raise SystemExit("голова DCT изменила схват или дала нечисловое действие")
        if self.check_numpy:
            expected = compose_np(keep, d, self.half, self.lo, self.hi)
            if not np.allclose(cmd, expected, rtol=0, atol=1e-6):
                raise SystemExit("сборка команды DCT различается в Torch и NumPy")
        rec = dict(rec, keep=keep, proposed=keep[..., :6] + d * self.half, a_codec=cmd)
        return cmd, rec

    def executed(self, k):
        self.base.executed(k)


def rollout(sim, io, agent, scene):
    ep = col.run_episode(sim, io, agent, scene["task"], scene["pos"])
    if any(ep[k] != scene[k] for k in ("init_hash", "init_hash_full")):
        raise col.Mismatch(f"{scene['case_id']}: начальное наблюдение отличается от банка")
    stats = dict(heavy_calls=len(ep["calls"]), seconds=ep["seconds"])
    if isinstance(agent, DCTArm):
        calls = ep["calls"]
        baselines = io.scale(np.stack([c["rec"]["keep"] for c in calls]))
        squared = clipped = changed = 0
        for base, c in zip(baselines, calls):
            tau, k = c["tau"], c["k"]
            diff = ep["actions"][tau:tau + k, :6] - base[:k, :6]
            squared += float(np.square(diff, dtype=np.float64).sum())
            clipped += int(np.count_nonzero(c["a_codec"][:k, :6] != c["rec"]["proposed"][:k]))
            changed += int(np.any(diff != 0))
        stats.update(squared_shift=squared, clipped=clipped, changed_chunks=changed,
                     head_seconds=agent.cpu_seconds)
    return ep, dict(stats, summary={k: ep[k] for k in kh.SUMMARY})


def resources(card, plan):
    prep = pc.load_prepare()
    if prep["sha1"] != plan["k36_prepare_sha1"]:
        raise SystemExit("подготовка T32 изменилась после плана K-47")
    head, _ = head_inputs(plan["checkpoint"], plan["train_report"], prep)
    card.kcf.bind_device(card.torch, card.idx, card.g)
    sim = card.sim(SPACE, str(DATA / "bank"))
    src, base = card.source(prep, 0)
    io = src["io"]
    if (not np.array_equal(io.inp.max_act_q, prep["k32_plan"]["scale_q"])
            or any(not np.array_equal(a.numpy(), np.asarray(b, np.float32)) for a, b in
                   ((head.action_half, base.half), (head.lower, base.L), (head.upper, base.U)))):
        raise SystemExit("границы или масштаб команд T32 не соответствуют DCT")
    return sim, io, base, head


def admission_path(card):
    return OUT / "smoke" / f"{socket.gethostname()}__{card.g['uuid']}.json"


def smoke(args):
    plan = load_plan()
    card = Card(args.device)
    try:
        path = admission_path(card)
        pc.save_json(str(path), dict(plan=plan["sha256"], admitted=False))
        sim, io, base, head = resources(card, plan)
        zero = deepcopy(head)
        with torch.no_grad():
            zero.net[-1].weight.zero_()
            zero.net[-1].bias.zero_()
        rows = []
        for scene in (s for s in plan["scenes"] if s["dev"]):
            ref, _ = rollout(sim, io, base, scene)
            test, zero_stats = rollout(sim, io, DCTArm(base, zero, check_numpy=True), scene)
            if (test["actions"].tobytes() != ref["actions"].tobytes()
                    or any(test[k] != ref[k] for k in kh.SUMMARY)
                    or zero_stats["heavy_calls"] != len(ref["calls"])):
                raise SystemExit(f"{scene['case_id']}: нулевая голова не воспроизвела T32")
            _, result = rollout(sim, io, DCTArm(base, head, check_numpy=True), scene)
            rows.append(dict(case_id=scene["case_id"], **result))
            print(f"{scene['case_id']}: нулевая голова совпала побитово, "
                  f"DCT изменила {result['changed_chunks']}/{result['heavy_calls']} чанков",
                  flush=True)
        if not any(r["changed_chunks"] for r in rows):
            raise SystemExit("обученная DCT не изменила исполненные команды в smoke")
        pc.save_json(str(path), dict(plan=plan["sha256"], admitted=True, rows=rows,
                                    env=card.kcf.env_versions()))
        print(f"Допуск {path}")
    finally:
        card.close()


def result_path(scene, name):
    return DATA / "episodes" / scene["case_id"] / f"{name}.json"


def read_result(path, plan, scene, name):
    row = pc.load_json(path)
    s = row["summary"]
    if (row["plan"] != plan["sha256"] or row["policy"] != name or row["case_id"] != scene["case_id"]
            or kh.summary_problems({"phys": s["physical"]}, s, s["steps"])
            or any(s[k] != scene[k] for k in ("init_hash", "init_hash_full"))
            or row["heavy_calls"] != (s["steps"] + col.N8 - 1) // col.N8):
        raise SystemExit(f"{path}: результат не соответствует плану")
    return row


def collect(args):
    plan = load_plan()
    lock = kcf.Lock(str(DATA / ".collect.lock"), "пилот K-47", kcf.Busy)
    try:
        card = Card(args.device)
        try:
            admission = admission_path(card)
            if not admission.is_file():
                raise SystemExit(f"нет допуска {admission}, сначала smoke на {args.device}")
            permit = pc.load_json(admission)
            if (not permit["admitted"] or permit["plan"] != plan["sha256"]
                    or permit["env"] != card.kcf.env_versions()):
                raise SystemExit("нужен успешный smoke этого плана на этой карте")
            sim, io, base, head = resources(card, plan)
            dct = DCTArm(base, head)
            n = 0
            for scene in (s for s in plan["scenes"] if not s["dev"]):
                for name, agent in zip(POLICIES, (base, dct)):
                    path = result_path(scene, name)
                    n += 1
                    if path.exists():
                        read_result(path, plan, scene, name)
                        print(f"{n}/120 {scene['case_id']} {name} уже сохранён", flush=True)
                        continue
                    _, row = rollout(sim, io, agent, scene)
                    pc.save_json(str(path), dict(row, plan=plan["sha256"], policy=name,
                                                 case_id=scene["case_id"]))
                    print(f"{n}/120 {scene['case_id']} {name}: "
                          f"успех {int(row['summary']['success'])}", flush=True)
        finally:
            card.close()
    finally:
        lock.release()


def analyze(args):
    plan = load_plan()
    pilot = [s for s in plan["scenes"] if not s["dev"]]
    paths = {result_path(s, name) for s in pilot for name in POLICIES}
    done = {p for p in paths if p.is_file()}
    if len(done) != 120 or len(paths) != 120:
        raise SystemExit(f"сохранено {len(done)}/120 эпизодов")
    rows = {name: {(s["task"], s["case_id"]): read_result(result_path(s, name), plan, s, name)
                   for s in pilot} for name in POLICIES}
    outcomes = {name: {k: v["summary"]["success"] for k, v in by_case.items()}
                for name, by_case in rows.items()}
    states = sorted(outcomes["T32"])
    result = paired.compare(outcomes["DCT"], outcomes["T32"], states, **BOOT)
    result["sr"] = {name: paired.equal_weight(y, states) for name, y in outcomes.items()}
    result["by_task"] = {
        str(t): {name: sum(y[k] for k in states if k[0] == t) for name, y in outcomes.items()}
        for t in TASKS}
    dct = list(rows["DCT"].values())
    scalars = 6 * sum(r["summary"]["steps"] for r in dct)
    calls = sum(r["heavy_calls"] for r in dct)
    result.update(plan=plan["sha256"], checkpoint_epoch=plan["best_epoch"],
                  executed_shift_rms=np.sqrt(sum(r["squared_shift"] for r in dct) / scalars),
                  clipped_fraction=sum(r["clipped"] for r in dct) / scalars,
                  heavy_calls={n: sum(r["heavy_calls"] for r in vals.values())
                               for n, vals in rows.items()},
                  head_ms_per_chunk=1000 * sum(r["head_seconds"] for r in dct) / calls)
    path = OUT / "analysis.json"
    pc.save_json(str(path), result)
    w, l = result["gain"], result["loss"]
    lo, hi = (100 * p for p in result["ci95"])
    print(f"DCT − T32: SR {100 * result['sr']['DCT']:.1f}% / {100 * result['sr']['T32']:.1f}%; "
          f"W {w} L {l} D {w-l:+d}; Δ {100 * result['d_sr_equal_weight']:+.1f} п.п. "
          f"95% [{lo:+.1f}; {hi:+.1f}]")
    print(f"Задачи {result['by_task']}. Сохранено {path}")


def main():
    p = argparse.ArgumentParser(description=__doc__)
    sub = p.add_subparsers(dest="command", required=True)
    b = sub.add_parser("prepare")
    b.add_argument("--workers", type=int, default=4)
    b.add_argument("--checkpoint", type=Path, default=CHECKPOINT)
    b.add_argument("--train-report", type=Path, default=REPORT)
    b.set_defaults(handler=prepare)
    for name, handler in (("smoke", smoke), ("collect", collect)):
        parser = sub.add_parser(name)
        parser.add_argument("--device", required=True)
        parser.set_defaults(handler=handler)
    sub.add_parser("analyze").set_defaults(handler=analyze)
    args = p.parse_args()
    args.handler(args)


if __name__ == "__main__":
    main()
