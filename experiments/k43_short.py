#!/usr/bin/env python3
"""K-43, диагностика после пилота: короткая ветвь и момент сдвига первой.

1. Short — на тех же развилках пилота (87 сцен с целью) исполнить первые
   два чанка той же опции (max_option_chunks = 2, остальная конфигурация —
   как в плане пилота) и вернуть управление T32. Исходы T32 и полной опции
   берутся из проверенных шардов пилота; Short — одна новая ветвь на сцену
   (свежий сброс, префикс T32, сверка хеша развилки). Сравнения на всех 96
   сценах (без развилки Short = T32): Short−T32, Full−T32, Full−Short.
2. diag (CPU, по шардам пилота) — для каждой ветви Full: на какой фазе
   опции первая кофеварка впервые вышла из On и впервые сдвинулась от
   позы на развилке больше чем на 10 мм (позы sim).

Команды:
  python3 experiments/k43_short.py --selftest
  python3 experiments/k43_short.py prepare
  python3 experiments/k43_short.py collect --part K --device cuda:K
  python3 experiments/k43_short.py status | analyze | diag
"""
import argparse
from collections import Counter
import json
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
if HERE not in sys.path:
    sys.path.insert(0, HERE)

import k43_pilot as kp  # noqa: E402

ROOT = kp.ROOT / "short"
SHARDS = kp.DATA / "short_shards"
N_CHUNKS = 2
MOVE_M = 0.010
BRANCH = "Short"
OK, TECH = 0, 3


def eid_short(sc):
    return f"k43|{BRANCH}|s{kp.SEED}|t{sc['task']}|{sc['case_id']}"


def shard_path(eid):
    return SHARDS / (eid.replace("|", "__") + ".npz")


def plan_path():
    return ROOT / "plan.json"


def prepare(a):
    import k36_protocol as pc
    import k37_confirm as kcf
    pilot = kp.load_plan()
    rows, prob = kp.collect_rows(pilot)
    if prob:
        raise SystemExit("пилот не полон/не проверен: " + "; ".join(prob[:3]))
    forks = sorted(r["case_id"] for r in rows if r["fork"] is not None)
    plan = dict(kind="k43_short_plan", pilot_plan=pilot["sha256"], n_chunks=N_CHUNKS,
                config=dict(pilot["config"], max_option_chunks=N_CHUNKS),
                forks=forks, code=dict(pilot["code"], **{
                    "k43_short.py": kp.sha256(os.path.join(HERE, "k43_short.py"))}),
                parts={str(k): dict(n=sum(1 for s in pilot["pilot"]
                                          if s["part"] == k and s["case_id"] in forks),
                                    cap=(sum(1 for s in pilot["pilot"] if s["part"] == k
                                             and s["case_id"] in forks) + 2) * kp.EP)
                       for k in range(kp.N_PARTS)})
    sh = kcf.canon_sha(plan)
    p = plan_path()
    if p.exists():
        old = pc.load_json(str(p))
        if kcf.canon_sha({k: v for k, v in old.items() if k != "sha256"}) != sh:
            raise SystemExit("план Short закреплён иначе")
        print(f"  план Short закреплён: {sh[:16]}")
        return OK
    plan["sha256"] = sh
    pc.save_json(str(p), plan)
    print(f"  план Short {p}: SHA {sh[:16]}; развилок {len(forks)} "
          f"(части {[v['n'] for v in plan['parts'].values()]}), чанков опции {N_CHUNKS}")
    return OK


def load_plan(verify=True):
    import k36_protocol as pc
    import k37_confirm as kcf
    plan = pc.load_json(str(plan_path()))
    if kcf.canon_sha({k: v for k, v in plan.items() if k != "sha256"}) != plan["sha256"]:
        raise SystemExit("план Short изменён")
    pilot = kp.load_plan(verify=verify)
    if pilot["sha256"] != plan["pilot_plan"]:
        raise SystemExit("план пилота ≠ плану Short")
    if verify and kp.sha256(os.path.join(HERE, "k43_short.py")) != plan["code"]["k43_short.py"]:
        raise SystemExit("k43_short.py ≠ плану")
    return plan, pilot


def first_chunks_problems(zz, zf, mf, n_chunks=N_CHUNKS):
    """Первые min(n_chunks, чанков опции Full) чанков Short = Full: границы,
    хеши наблюдений, флаги опции и исполненные действия побитово."""
    nf = int(((mf.get("option") or {}).get("chunks")) or 0)
    n = min(n_chunks, nf)
    i0 = int(np.flatnonzero(zf["c_opt"])[0]) if zf["c_opt"].any() else None
    if n == 0 or i0 is None:
        return [] if n == 0 else ["у Full нет чанков опции"]
    p = []
    sl = slice(i0, i0 + n)
    for k in ("c_tau", "c_k", "c_opt", "c_hash"):
        if not np.array_equal(zz[k][sl], zf[k][sl]):
            p.append(f"первые чанки опции ≠ Full ({k})")
    a, b = int(zf["c_tau"][i0]), int(zf["c_tau"][i0 + n - 1] + zf["c_k"][i0 + n - 1])
    if not np.array_equal(zz["actions"][a:b], zf["actions"][a:b]):
        p.append("действия первых чанков опции ≠ Full")
    return p


def short_problems(zz, meta, j, plan_s, z0, m0, n_chunks=N_CHUNKS, zf=None, mf=None):
    """plan_s — план пилота с sha256 плана Short (шарды привязаны к нему)."""
    p = kp.transfer_problems(zz, meta, j, plan_s, z0, m0)
    if zf is not None:
        p += first_chunks_problems(zz, zf, mf, n_chunks)
    o = meta.get("option") or {}
    n = int(o.get("chunks") or 0)
    if n > n_chunks:
        p.append(f"чанков опции {n} > {n_chunks}")
    if int(zz["c_opt"].sum()) != n:
        p.append("чанков опции в журнале ≠ записи опции")
    stop = (o.get("info") or {}).get("stop")
    ended = meta["summary"]["done_step"] >= 0 and meta.get("ended_in_option")
    if stop is None and not ended:
        p.append("опция не остановлена и эпизод не закончился в ней")
    return p


def plan_s(plan, pilot):
    return dict(pilot, sha256=plan["sha256"])


def check(j, plan, pilot, z0, m0):
    p = shard_path(j["eid"])
    if not p.exists():
        return None, ["нет шарда"]
    zz, m = kp.read_shard(p)
    zf, mf = kp.read_shard(kp.shard_path(kp.eid_of("Transfer", j["scene"])))
    return m, short_problems(zz, m, j, plan_s(plan, pilot), z0, m0, zf=zf, mf=mf)


def part_dir(k):
    return ROOT / f"part-{int(k)}"


def run_part(L, plan, pilot, k, runner, log=print):
    scs = sorted((s for s in pilot["pilot"] if s["part"] == k and
                  s["case_id"] in plan["forks"]), key=lambda s: s["rank"])
    for sc in scs:
        j = dict(eid=eid_short(sc), branch=BRANCH, scene=sc)
        z0, m0 = kp.read_shard(kp.shard_path(kp.eid_of("T32", sc)))
        if kp.fork_of(m0) is None:
            raise SystemExit(f"{sc['case_id']}: в пилоте нет развилки")
        if shard_path(j["eid"]).exists():
            m, pr = check(j, plan, pilot, z0, m0)
            if pr:
                raise SystemExit(f"{j['eid']}: {pr[:3]}")
            if not L.is_done(j["eid"]):
                L.settle(j["eid"], m["summary"]["physical"])
            continue
        if L.is_done(j["eid"]):
            raise SystemExit(f"{j['eid']}: учтён, шарда нет")
        f0 = kp.fork_of(m0)
        L.reserve("base", j["eid"], amount=kp.EP)
        ep = runner(sc, z0["actions"][:f0["tau"]], dict(tau=f0["tau"], hash=m0["fork_hash"]))
        meta = kp.save_ep(shard_path(j["eid"]), j, ep, plan["sha256"])
        m, pr = check(j, plan, pilot, z0, m0)
        if pr:
            raise SystemExit(f"{j['eid']}: ПРОБЛЕМЫ {pr[:3]} — резерв открыт")
        L.commit(j["eid"], meta["summary"]["physical"])
        log(f"  {j['eid']}: успех {meta['summary']['success']} (T32 "
            f"{m0['summary']['success']}), чанков опции "
            f"{(meta['option'] or {}).get('chunks')}; учтено {len(L.d['done'])}")
    return OK


def collect(a):
    import k31_collect as kcol
    import k36_harness as kh
    import k36_protocol as pc
    import k40b_eval_base as kb40
    import k43_transfer as kt
    plan, pilot = load_plan()
    k36 = pc.load_prepare()
    if k36["sha1"] != pilot["k36_prepare_sha1"]:
        raise SystemExit("K-36 prepare ≠ плану пилота")
    C = kh.consts(k36)
    tpl = pc.load_json(str(kt.TEMPLATES))
    cfg = plan["config"]
    k = int(a.part)
    card = kb40.Card(a.device)
    pd = part_dir(k)
    pd.mkdir(parents=True, exist_ok=True)
    plock = card.kcf.Lock(str(pd / ".lock"), f"short part {k}", card.kcf.Busy)
    try:
        ok, why = kp.admission_ok(card, pilot)
        if not ok:
            raise SystemExit(f"карта не допущена: {why}")
        L = kcol.Ledger(str(pd / "ledger.json"), dict(base=plan["parts"][str(k)]["cap"]))
        card.start()
        sim = kt.probe_sim(kp.SPACE, kp.BANK_DIR)
        card.sims.append(sim)
        src = {}

        def runner(sc, prefix, expect):
            if not src:
                src["v"], src["arm"] = card.source(k36, kp.SEED)
            card.kcf.check_disk(str(ROOT))
            return kt.run_branch(sim, src["v"]["io"], src["arm"], C, cfg, tpl,
                                 pilot["open_min"], "Transfer", sc["task"], sc["pos"],
                                 kp.eid_of("T32", sc), prefix=prefix, expect=expect,
                                 budget=pilot["budget"])
        try:
            run_part(L, plan, pilot, k, runner, log=lambda s: print(s, flush=True))
        except kcol.Mismatch as e:
            print(f"  расхождение воспроизведения: {e} — резерв открыт", flush=True)
            return TECH
        src.clear()
        kh.free(card.torch)
    finally:
        plock.release()
        card.close()
    print(f"  short part {k}: готова", flush=True)
    return OK


def status(a):
    plan, _p = load_plan(verify=False)
    for k, v in plan["parts"].items():
        lp = part_dir(k) / "ledger.json"
        if not lp.exists():
            print(f"  short part {k}: не начата (0/{v['n']})")
            continue
        d = json.load(open(lp))
        print(f"  short part {k}: {len(d['done'])}/{v['n']}; резерв "
              f"{(d['pending'] or {}).get('id', '—')}; аварий {len(d['crashes'])}")
    return OK


def short_rows(plan, pilot):
    import k40b_eval_base as kb40
    rows, prob = kp.collect_rows(pilot)
    for k in range(kp.N_PARTS):
        lp = part_dir(k) / "ledger.json"
        if not lp.exists():
            prob.append(f"short part {k}: нет журнала")
            continue
        d = json.load(open(lp))
        want = [dict(eid=eid_short(s)) for s in pilot["pilot"]
                if s["part"] == k and s["case_id"] in plan["forks"]]
        pseudo = dict(pilot, parts={str(k): dict(cap=plan["parts"][str(k)]["cap"])})
        prob += [f"short part {k}: {x}" for x in
                 kb40.ledger_problems(d, pseudo, k, want, True)]
        tot = 0
        for w_ in want:
            p_ = shard_path(w_["eid"])
            if p_.exists() and w_["eid"] in d["done"]:
                phys = kp.read_shard(p_)[1]["summary"]["physical"]
                tot += phys
                if int(d["done"][w_["eid"]]["actual"]) != int(phys):
                    prob.append(f"{w_['eid']}: расход в журнале ≠ шарду")
        if d["spent"] != dict(base=tot + kp.EP * len(d["crashes"])):
            prob.append(f"short part {k}: расход ≠ сумме эпизодов и аварий")
    sc_by = {s["case_id"]: s for s in pilot["pilot"]}
    for r in rows:
        if r["fork"] is None:
            r["Short"] = (r["T32"][0], None)
            continue
        sc = sc_by[r["case_id"]]
        z0, m0 = kp.read_shard(kp.shard_path(kp.eid_of("T32", sc)))
        j = dict(eid=eid_short(sc), branch=BRANCH, scene=sc)
        m, pr = check(j, plan, pilot, z0, m0)
        prob += [f"{j['eid']}: {x}" for x in pr]
        if m is not None and not pr:
            zz, _m = kp.read_shard(shard_path(j["eid"]))
            m = dict(m, ctrl_at_success=kp.controller_at(zz, m["summary"]["success_step"]))
            r["Short"] = (bool(m["summary"]["success"]), m)
    if set(plan["forks"]) != {r["case_id"] for r in rows if r["fork"] is not None}:
        prob.append("развилки пилота ≠ плану Short")
    return rows, prob


def summarize(rows, n_boot=kp.BOOT["n"]):
    Y = {b: [int(r[b][0]) for r in rows] for b in ("T32", "Transfer", "Short")}
    res = dict(n=len(rows), sr={b: float(np.mean(v)) for b, v in Y.items()},
               short_t32=kp.paired(Y["Short"], Y["T32"], n_boot=n_boot),
               full_t32=kp.paired(Y["Transfer"], Y["T32"], n_boot=n_boot),
               full_short=kp.paired(Y["Transfer"], Y["Short"], n_boot=n_boot))
    saves = [r for r in rows if r["Short"][0] and not r["T32"][0]]
    losses = [r for r in rows if r["T32"][0] and not r["Short"][0]]
    res["short_saves"] = [dict(case_id=r["case_id"],
                               controller=r["Short"][1].get("ctrl_at_success"),
                               full_also=bool(r["Transfer"][0])) for r in saves]
    res["short_losses"] = [dict(case_id=r["case_id"], full_also_lost=not r["Transfer"][0])
                           for r in losses]
    cross = Counter((int(r["T32"][0]), int(r["Transfer"][0]), int(r["Short"][0]))
                    for r in rows if r["fork"] is not None)
    res["patterns_T32_Full_Short"] = {f"{a}{b}{c}": n for (a, b, c), n in sorted(cross.items())}
    return res


def analyze(a):
    import k36_protocol as pc
    plan, pilot = load_plan()
    rows, prob = short_rows(plan, pilot)
    if prob:
        raise SystemExit("анализ Short: " + "; ".join(prob[:4]))
    res = summarize(rows)
    res.update(plan=plan["sha256"], pilot_plan=pilot["sha256"])
    pc.save_json(str(ROOT / "analysis.json"), kp.jsonable(res))
    sr = res["sr"]
    print(f"  96 сцен t8: SR T32 {100 * sr['T32']:.1f}%, Full {100 * sr['Transfer']:.1f}%, "
          f"Short ({N_CHUNKS} чанка) {100 * sr['Short']:.1f}%")
    for k, nm in (("short_t32", "Short − T32"), ("full_t32", "Full − T32"),
                  ("full_short", "Full − Short")):
        c = res[k]
        print(f"  {nm}: W {c['W']} L {c['L']} D {c['D']:+d}; Δ {c['delta_pp']:+.1f} п.п. "
              f"95% [{c['lo']:+.1f}; {c['hi']:+.1f}]")
    print(f"  исходы на развилках (T32 Full Short): {res['patterns_T32_Full_Short']}")
    print(f"  спасения Short: {res['short_saves']}")
    print(f"  потери Short: {res['short_losses']}")
    return OK


# --- момент сдвига первой ------------------------------------------------------------------
def phase_at(zz, meta, step):
    """Фаза опции, в чанке которой исполнено действие step (иначе t32/prefix)."""
    if step is None:
        return None
    log = (meta.get("option") or {}).get("log") or []
    k_opt = 0
    for t, k, o in zip(zz["c_tau"], zz["c_k"], zz["c_opt"]):
        if int(t) <= step < int(t) + int(k):
            return log[k_opt]["phase"] if o and k_opt < len(log) else ("option" if o else "t32")
        k_opt += int(bool(o))
    if len(zz["c_tau"]) and step < int(zz["c_tau"][0]):
        return "prefix"
    return None


def first_events(zz, meta, move_m=MOVE_M):
    """-> (шаг первого выхода первой из On, шаг первого сдвига > move_m) после tau.
    Индекс наблюдения s = после s действий; действие, приведшее к нему, — s − 1."""
    t = meta["trigger"]
    if t is None or meta.get("option") is None:
        return None, None
    tau, k = int(t["tau"]), int(t["first"])
    on = zz["on_hist"][:, k]
    pos = zz["pot_hist"][:, k]
    off = next((s for s in range(tau + 1, len(on)) if not on[s]), None)
    mv = next((s for s in range(tau + 1, len(pos))
               if np.linalg.norm(pos[s] - pos[tau]) > move_m), None)
    return off, mv


def diag(a):
    import k36_protocol as pc
    pilot = kp.load_plan(verify=False)
    rows, prob = kp.collect_rows(pilot)
    if prob:
        raise SystemExit("пилот: " + "; ".join(prob[:3]))
    sc_by = {s["case_id"]: s for s in pilot["pilot"]}
    out = []
    for r in rows:
        if r["fork"] is None:
            continue
        sc = sc_by[r["case_id"]]
        zz, m = kp.read_shard(kp.shard_path(kp.eid_of("Transfer", sc)))
        off, mv = first_events(zz, m)
        out.append(dict(case_id=r["case_id"], t32=r["T32"][0], full=r["Transfer"][0],
                        stop=(m["option"]["info"] or {}).get("stop"),
                        off_step=off, off_phase=phase_at(zz, m, None if off is None else off - 1),
                        move_step=mv, move_phase=phase_at(zz, m, None if mv is None else mv - 1)))
    grp = dict(loss=[x for x in out if x["t32"] and not x["full"]],
               save=[x for x in out if not x["t32"] and x["full"]],
               other=[x for x in out if x["t32"] == x["full"]])
    res = {g: dict(n=len(v), off=dict(Counter(str(x["off_phase"]) for x in v)),
                   move=dict(Counter(str(x["move_phase"]) for x in v))) for g, v in grp.items()}
    pc.save_json(str(ROOT / "diag_first_pot.json"), kp.jsonable(dict(summary=res, rows=out)))
    print(f"  первая кофеварка после развилки (ветвь Full), сдвиг > {MOVE_M * 1e3:.0f} мм:")
    for g, nm in (("loss", "потери"), ("save", "спасения"), ("other", "исход как у T32")):
        d = res[g]
        print(f"    {nm} ({d['n']}): первый выход из On по фазам {d['off']}; первый "
              f"сдвиг по фазам {d['move']}")
    print(f"  записано {ROOT / 'diag_first_pot.json'}")
    return OK


# --- самопроверка --------------------------------------------------------------------------
def selftest():
    zz = dict(c_tau=np.array([0, 8, 16, 24]), c_k=np.array([8, 8, 8, 8]),
              c_opt=np.array([False, True, True, False]))
    meta = dict(option=dict(log=[dict(phase="up"), dict(phase="over")]),
                trigger=dict(tau=8, first=0))
    assert [phase_at(zz, meta, s) for s in (3, 8, 15, 16, 23, 24, 40, None)] == \
        ["t32", "up", "up", "over", "over", "t32", None, None]
    assert phase_at(dict(zz, c_tau=zz["c_tau"] + 8), meta, 2) == "prefix"
    n = 40
    on = np.ones((n + 1, 2), bool)
    on[19:22, 0] = False
    pos = np.zeros((n + 1, 2, 3))
    pos[17:, 0, 0] = 0.02
    off, mv = first_events(dict(zz, on_hist=on, pot_hist=pos), meta)
    assert (off, mv) == (19, 17)
    assert phase_at(zz, meta, off - 1) == "over" and phase_at(zz, meta, mv - 1) == "over"
    assert first_events(dict(zz, on_hist=on, pot_hist=pos), dict(meta, option=None)) == \
        (None, None)
    # проверка ветви Short: лишние чанки опции ловятся
    m = dict(option=dict(chunks=3, info=dict(stop="прерывание: лимит чанков опции")),
             summary=dict(done_step=-1), ended_in_option=False)
    import k43_pilot as kp_
    orig = kp_.transfer_problems
    kp_.transfer_problems = lambda *x: []
    try:
        z = dict(c_opt=np.array([True, True, True]))
        assert any("чанков опции 3 > 2" in x for x in short_problems(z, m, {}, {}, {}, {}))
        z2 = dict(c_opt=np.array([True, True]))
        m2 = dict(m, option=dict(chunks=2, info=dict(stop="прерывание: лимит чанков опции")))
        assert short_problems(z2, m2, {}, {}, {}, {}) == []
    finally:
        kp_.transfer_problems = orig
    # первые чанки Short = Full
    zf = dict(c_tau=np.array([16, 24, 32, 40]), c_k=np.array([8, 8, 8, 8]),
              c_opt=np.array([True, True, True, False]), c_hash=np.array(["a", "b", "c", "d"]),
              actions=np.arange(48 * 7, dtype=np.float32).reshape(48, 7))
    zs = dict(c_tau=np.array([16, 24, 32]), c_k=np.array([8, 8, 8]),
              c_opt=np.array([True, True, False]), c_hash=np.array(["a", "b", "x"]),
              actions=zf["actions"].copy())
    zs["actions"][40:] += 1
    mf = dict(option=dict(chunks=3))
    assert first_chunks_problems(zs, zf, mf) == []
    bad = dict(zs, actions=zs["actions"].copy())
    bad["actions"][17, 0] += 1e-3
    assert first_chunks_problems(bad, zf, mf)
    assert first_chunks_problems(dict(zs, c_hash=np.array(["a", "q", "x"])), zf, mf)
    assert first_chunks_problems(zs, zf, dict(option=dict(chunks=1))) == []
    print("k43_short selftest ok")
    return 0


def main():
    if "--selftest" in sys.argv:
        return selftest()
    ap = argparse.ArgumentParser(description="K-43: короткая ветвь и сдвиг первой")
    sub = ap.add_subparsers(dest="cmd", required=True)
    sub.add_parser("prepare")
    p = sub.add_parser("collect")
    p.add_argument("--part", required=True)
    p.add_argument("--device", required=True)
    for c in ("status", "analyze", "diag"):
        sub.add_parser(c)
    a = ap.parse_args()
    return dict(prepare=prepare, collect=collect, status=status, analyze=analyze,
                diag=diag)[a.cmd](a)


if __name__ == "__main__":
    sys.exit(main())
