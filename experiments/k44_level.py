#!/usr/bin/env python3
"""K-44: дообучение выбора уровня (корень / узел / лист) в T32 по исходам.

Пилот на архиве c2: 96 физических сцен (по 32 на задачи 0, 6, 8), один
чекпойнт T32_s0. На каждой сцене одна развилка tau = 8·j (j — по
фиксированному хешу в диапазоне 0…J75, J75 — 75-й процентиль номера
последнего чанка эпизодов T32_s0 той же задачи вне 96). На tau штатный
T32 даёт три логита, μ[3, 6] и маршрут r0 = argmax. KEEP = (r0, μ[r0]) —
побитово архивная команда на tau, исход KEEP — из архива. Две альтернативы
— те же признаки и декодер, уровень r ≠ r0 со своим μ[r], схват KEEP;
каждая — свежий сброс, префикс A[:tau], fork одного чанка, дальше штатный
T32. Эпизод закончился до tau — все три исхода = архив.

Дообучение (CPU): logit_r = (w0 + δ)·h_r + b0, h_r — выход второго
скрытого слоя актора для узла r; оптимизируется только δ (32 числа),
full-batch Adam, цель mean[Σ_r p(r)(Y_r − Y_KEEP) − λ KL(p ‖ p0)]. Четыре
фолда по case_id (по 8 сцен задачи в фолде); оценка на отложенных —
argmax после установки строки в актор (исход выбранного маршрута — из
шарда, без раскаток). Контроли: штатный T32 (r0), фиксированный уровень на
задачу по обучающей части фолда, лучший из трёх задним числом.

Команды:
  python3 experiments/k44_level.py --selftest
  python3 experiments/k44_level.py prepare
  python3 experiments/k44_level.py smoke --device cuda:0
  python3 experiments/k44_level.py collect --part K --device cuda:0
  python3 experiments/k44_level.py status | analyze
"""
import argparse
from collections import Counter
import hashlib
import json
import os
from pathlib import Path
import socket
import sys
import time

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
if HERE not in sys.path:
    sys.path.insert(0, HERE)

EXP = "k44-level-v1"
TASKS = (0, 6, 8)
PER_TASK = 32
N_FOLDS = 4
N_PARTS = 2
SEED = 0
H8 = 8
EP = 610
CASE_RESERVE = 3 * EP                  # повтор префикса + 2 альтернативы
ARCHIVE = Path("reports/k37c/runs/c2")
OUT = Path("reports/k44/level/v1")
FIT = dict(lr=0.03, steps=300, lam=0.1)
Q_HI = 75
CODE = ("k44_level.py", "k31_collect.py", "k32_policy.py", "k32_operator.py",
        "k32_model.py", "k32_dist.py", "k36_harness.py", "k39_cache.py",
        "k39_failure_probe.py", "k37_confirm.py", "k40b_eval_base.py",
        "k29_policy.py")
OK, TECH = 0, 3


def h256(s):
    return hashlib.sha256(s.encode()).hexdigest()


def sha256(p):
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def jsonable(x):
    return json.loads(json.dumps(x, default=lambda o: o.tolist()
                                 if hasattr(o, "tolist") else str(o)))


# --- архив и план ------------------------------------------------------------------------------
def archive_eps(archive):
    """Все T32_s0 (T1) задач TASKS в c2 со сверкой merged/журналов ->
    (список dict(want, part, success, steps, calls, npz_sha1, physical),
    план c2, k36)."""
    import k36_harness as kh
    import k36_protocol as pc
    import k37_confirm as kcf
    from k39_failure_probe import reference
    plan, k36 = kcf.load_plan(str(archive))
    C = kh.consts(k36)
    merged = pc.load_json(archive / "merged.json")
    if merged.get("ok") is not True or merged.get("plan_sha256") != plan["sha256"]:
        raise SystemExit("merged.json не подтверждает архивный план")
    idx = {r["eid"]: r for r in merged["rows"]
           if r["policy"] == "T1" and r["task"] in TASKS and r["seed"] == SEED}
    out = []
    for part in range(kcf.N_PARTS):
        ledger = pc.load_json(Path(kcf.part_dir(str(archive), part)) / "ledger.json")
        if ledger["pending"] is not None or ledger["caps"] != kcf.CAP_PART:
            raise SystemExit(f"часть {part}: открытый резерв или неверные лимиты")
        for w in kcf.part_wants(plan, k36, part):
            if w["task"] not in TASKS or w["kind"] != "T" or w["seed"] != SEED:
                continue
            r = idx.pop(w["eid"], None)
            rec, z = reference(archive, part, w)
            pr = kh.episode_problems(rec, z, w, C)
            if r is None or pr or r["success"] is not rec["summary"]["success"] or \
                    ledger["done"].get(w["eid"]) != {"scope": "confirm",
                                                    "actual": rec["phys"]}:
                raise SystemExit(f"{w['eid']}: архив не прошёл сверку ({pr})")
            out.append(dict(want=w, part=part, success=bool(rec["summary"]["success"]),
                            steps=int(rec["summary"]["steps"]),
                            calls=[int(x) for x in z["j_elapsed"]],
                            npz_sha1=rec["npz_sha1"], physical=int(rec["phys"])))
    if idx:
        raise SystemExit("в merged.json остались записи T1 s0 вне плана")
    return out, plan, k36


def select(eps):
    """-> (пилот [dict], смоук [dict], границы {task: J75})."""
    pilot, smoke_, bounds = [], [], {}
    for t in TASKS:
        et = sorted((e for e in eps if e["want"]["task"] == t),
                    key=lambda e: h256(f"{EXP}|{t}|{e['want']['case_id']}"))
        if len(et) < PER_TASK + 8:
            raise SystemExit(f"t{t}: эпизодов {len(et)} < {PER_TASK + 8}")
        pil, rest = et[:PER_TASK], et[PER_TASK:]
        J = int(np.floor(np.percentile([len(e["calls"]) - 1 for e in rest], Q_HI)))
        bounds[str(t)] = J

        def point(e):
            j = int(h256(f"{EXP}|tau|{t}|{e['want']['case_id']}"), 16) % (J + 1)
            tau = H8 * j
            return j, tau, tau in e["calls"]
        for rk, e in enumerate(pil):
            j, tau, act = point(e)
            pilot.append(dict(eid=e["want"]["eid"], task=t, case_id=e["want"]["case_id"],
                              reset_id=e["want"]["reset_id"], part_c2=e["part"],
                              rank=rk, fold=rk % N_FOLDS, part=(rk // N_FOLDS) % N_PARTS,
                              j=j, tau=tau, active=bool(act), t32_success=e["success"],
                              steps=e["steps"], npz_sha1=e["npz_sha1"],
                              physical=e["physical"]))
        for e in rest:
            j, tau, act = point(e)
            if act:
                smoke_.append(dict(eid=e["want"]["eid"], task=t,
                                   case_id=e["want"]["case_id"],
                                   reset_id=e["want"]["reset_id"], part_c2=e["part"],
                                   j=j, tau=tau, t32_success=e["success"],
                                   npz_sha1=e["npz_sha1"]))
                break
    return pilot, smoke_, bounds


def plan_path():
    return OUT / "plan.json"


def prepare(a):
    import k36_protocol as pc
    import k37_confirm as kcf
    eps, c2, k36 = archive_eps(Path(a.archive))
    pilot, smk, bounds = select(eps)
    if len(pilot) != PER_TASK * len(TASKS) or len(smk) != len(TASKS):
        raise SystemExit(f"сцен {len(pilot)}, smoke {len(smk)}")
    for t in TASKS:
        for f in range(N_FOLDS):
            n = sum(1 for s in pilot if s["task"] == t and s["fold"] == f)
            if n != PER_TASK // N_FOLDS:
                raise SystemExit(f"t{t} фолд {f}: {n}")
    plan = dict(kind="k44_level_plan", protocol=EXP, archive=str(a.archive),
                archive_plan=c2["sha256"], k36_prepare_sha1=k36["sha1"],
                t32=dict(seed=SEED, actor=k36["k32"]["seeds"][str(SEED)]["T"]["actor_hash"]),
                pilot=pilot, smoke=smk, bounds=bounds, q_hi=Q_HI, fit=FIT,
                rule="go_fresh: D(tuned−T32) > 0 и D(tuned−fixed) > 0; иначе generator "
                     "(D(oracle−T32) ≤ 1 или D(tuned−T32) ≤ 0) или fixed_suffices",
                code={f: sha256(os.path.join(HERE, f)) for f in CODE},
                parts={str(k): dict(n=sum(1 for s in pilot if s["part"] == k),
                                    cap=(sum(1 for s in pilot if s["part"] == k) + 1) *
                                    CASE_RESERVE) for k in range(N_PARTS)})
    sh = kcf.canon_sha(plan)
    p = plan_path()
    if p.exists():
        old = pc.load_json(str(p))
        if kcf.canon_sha({k: v for k, v in old.items() if k != "sha256"}) != sh:
            raise SystemExit("план закреплён иначе — новый каталог")
        print(f"  план закреплён: {sh[:16]}")
        return OK
    plan["sha256"] = sh
    pc.save_json(str(p), plan)
    act = Counter((s["task"], s["active"]) for s in pilot)
    print(f"  план {p}: SHA {sh[:16]}; сцен {len(pilot)}; границы J75 {bounds}")
    for t in TASKS:
        ps = [s for s in pilot if s["task"] == t]
        print(f"    t{t}: активных развилок {act[(t, True)]}/{len(ps)}, T32 успехов "
              f"{sum(s['t32_success'] for s in ps)}, tau {sorted(s['tau'] for s in ps)}")
    print(f"  smoke: {[(s['task'], s['case_id'], s['tau']) for s in smk]}")
    return OK


def load_plan(verify=True):
    import k36_protocol as pc
    import k37_confirm as kcf
    plan = pc.load_json(str(plan_path()))
    if kcf.canon_sha({k: v for k, v in plan.items() if k != "sha256"}) != plan["sha256"]:
        raise SystemExit("plan.json изменён")
    if verify:
        bad = [f for f, s in plan["code"].items() if sha256(os.path.join(HERE, f)) != s]
        if bad:
            raise SystemExit(f"код ≠ плану: {bad}")
    return plan


# --- три команды на развилке ----------------------------------------------------------------
def hidden(torch, actor, X):
    """Выход второго скрытого слоя актора [3, 32] для входов X [3, 4H+67]."""
    import k32_model as km32
    with torch.no_grad(), torch.autocast("cpu", enabled=False):
        x = torch.as_tensor(X, dtype=torch.float32)
        z = torch.clamp((x - actor.mean) / actor.std, -km32.CLIP, km32.CLIP)
        g_ = torch.nn.functional.gelu
        return g_(actor.l2(g_(actor.l1(z))))


def three_commands(arm, io, task, reset_id, ep_no, obs, elapsed):
    """Штатный decide T32 на наблюдении (KEEP) и команды двух других уровней
    тем же оператором на тех же признаках -> dict."""
    import k32_model as km32
    import k32_operator as ko
    from k39_cache import teacher
    torch = arm.torch
    cap = {}
    orig = ko.command

    def capture(torch_, kind, r, eta, rc, pi, edited=None):
        cap.update(kind=kind, r=int(r), rc=rc, pi=pi, edited=edited)
        return orig(torch_, kind, r, eta, rc, pi, edited)
    ko.command = capture
    try:
        a, _sec = teacher(torch, arm, io, io.task_desc(task), task, reset_id, ep_no,
                          int(elapsed) // H8, obs, int(elapsed))
    finally:
        ko.command = orig
    rec = arm.last["rec"]
    if "logits" not in rec or cap.get("r") != rec["r"]:
        raise SystemExit("decide без актора или маршрут ≠ захваченному")
    r0, mu, lg = int(rec["r"]), np.asarray(rec["mu"], np.float32), \
        np.asarray(rec["logits"], np.float32)
    cmds = np.zeros((3, H8, 7), np.float32)
    zero = np.zeros(3, bool)
    for r in range(3):
        if r == r0:
            cmds[r] = a
            zero[r] = bool(rec["zero"])
            continue
        arm6, oj = orig(torch, cap["kind"], r, mu[r], cap["rc"], cap["pi"], cap["edited"])
        c = torch.cat([arm6, torch.as_tensor(a[:, 6:7])], -1).numpy().astype(np.float32)
        if not np.isfinite(c).all() or \
                ((c[:, :6] < arm.L - 1e-4) | (c[:, :6] > arm.U + 1e-4)).any():
            raise SystemExit(f"команда уровня {r} вне пределов")
        cmds[r] = c
        zero[r] = bool(oj["zero"])
    X = km32.actor_inputs_np(np.asarray(rec["S"])[None], arm.H)[0].astype(np.float32)
    h = hidden(torch, arm.actor, X).numpy()
    return dict(keep=np.asarray(a, np.float32), cmds=cmds, r0=r0, mu=mu, logits=lg,
                X=X, h=h, zero=zero, H=int(arm.H), half=np.asarray(arm.half))


# --- сцена ---------------------------------------------------------------------------------------
def scene_paths(sc):
    base = OUT / "shards" / f"t{sc['task']}_{sc['case_id']}"
    return base.with_suffix(".json"), base.with_suffix(".npz")


def run_scene(sim, io, arm, sc, rec, z, smoke=False):
    """Развилка сцены: повтор префикса, три команды, раскатки различных
    альтернатив (smoke — также полная раскатка KEEP)."""
    import k31_collect as kcol
    from k36_harness import episode_number
    from k39_cache import Replay
    tau, eid = int(sc["tau"]), sc["eid"]
    A = np.asarray(z["actions"], np.float32)
    q = rec["summary"]
    rp = Replay(sim, io, sc["task"], sc["reset_id"])
    hashes = [q["init_hash"], q["init_hash_full"]]
    if [rp.ih[0][0], rp.ih[1][0]] != hashes:
        raise SystemExit(f"{eid}: начальные хеши ≠ архиву")
    for s in range(tau):
        rp.step(A[s])
    if rp.done_step >= 0:
        raise SystemExit(f"{eid}: эпизод завершился до tau")
    o_tau = kcol.obs_hash(rp.obs)
    ep_no = episode_number(eid)
    tc = three_commands(arm, io, sc["task"], sc["reset_id"], ep_no, rp.obs, tau)
    ix = np.flatnonzero(np.asarray(z["j_elapsed"]) == tau)
    if len(ix) != 1 or not np.array_equal(tc["keep"], z["j_a_codec"][ix[0]]):
        raise SystemExit(f"{eid}: KEEP на tau ≠ архивной команде")
    scaled = np.stack([io.scale(c[None])[0] for c in tc["cmds"]]).astype(np.float32)
    tc["scaled"] = scaled
    r0 = tc["r0"]
    Y = [None] * 3
    Y[r0] = bool(q["success"])
    eps, same_as = {}, [None] * 3
    runs = []
    for r in range(3):
        if r == r0 and not smoke:
            continue
        twin = next((k for k in range(3) if k != r and (k == r0 or k in eps) and
                     np.array_equal(scaled[k], scaled[r])), None)
        if twin is not None and not (smoke and r == r0):
            same_as[r] = twin
            continue
        arm.episode = ep_no
        ep = kcol.run_episode(sim, io, arm, sc["task"], sc["reset_id"], prefix=A[:tau],
                              fork=dict(tau=tau, hash=o_tau, a_codec=tc["cmds"][r]))
        pr = []
        if [ep["init_hash"], ep["init_hash_full"]] != hashes:
            pr.append("начальные хеши")
        if not np.array_equal(ep["actions"][:tau], A[:tau]):
            pr.append("префикс ≠ архиву")
        k = min(H8, len(ep["actions"]) - tau)
        if not np.array_equal(ep["actions"][tau:tau + k], scaled[r][:k]):
            pr.append("чанк развилки ≠ команде")
        if not np.array_equal(ep["actions"][tau:tau + k, 6], scaled[r0][:k, 6]):
            pr.append("схват ≠ KEEP")
        if pr:
            raise SystemExit(f"{eid} r{r}: {pr}")
        eps[r] = ep
        runs.append(dict(r=r, success=bool(ep["success"]),
                         success_step=int(ep["success_step"]), steps=int(ep["steps"]),
                         physical=int(ep["physical"]), seconds=float(ep["seconds"]),
                         actions_sha1=ep["actions_sha1"]))
        if r != r0:
            Y[r] = bool(ep["success"])
    for r in range(3):
        if Y[r] is None:
            Y[r] = Y[same_as[r]]
    keep_full = None
    if smoke:
        e = eps[r0]
        keep_full = dict(same_actions=bool(np.array_equal(e["actions"], A)),
                         same_summary=all(e[k] == q[k] for k in
                                          ("success", "steps", "done_step",
                                           "success_step")))
    half = tc["half"]
    rms = [float(np.sqrt(np.mean(((tc["cmds"][r][:, :6] - tc["keep"][:, :6]) / half)
                                 ** 2))) for r in range(3)]
    return dict(o_tau=o_tau, Y=Y, r0=r0, same_as=same_as,
                n_distinct=len({scaled[r].tobytes() for r in range(3)}),
                rms_vs_keep=rms, runs=runs, keep_full=keep_full,
                logits=tc["logits"].tolist(), zero=tc["zero"].tolist()), tc


def save_scene(sc, res, tc, plan_sha):
    import k36_protocol as pc
    jp, npz = scene_paths(sc)
    jp.parent.mkdir(parents=True, exist_ok=True)
    if tc is not None:
        tmp = npz.with_suffix(".tmp.npz")
        with open(tmp, "wb") as fh:
            np.savez(fh, X=tc["X"], h=tc["h"], logits=tc["logits"], mu=tc["mu"],
                     cmds=tc["cmds"], keep=tc["keep"], scaled=tc["scaled"])
        tmp.replace(npz)
    row = dict(plan=plan_sha, eid=sc["eid"], task=sc["task"], case_id=sc["case_id"],
               tau=sc["tau"], active=sc["active"], H=None if tc is None else tc["H"],
               npz_sha256=None if tc is None else sha256(npz), **jsonable(res))
    pc.save_json(str(jp), row)
    return row


def scene_problems(row, sc, plan):
    p = []
    if row.get("plan") != plan["sha256"] or row.get("eid") != sc["eid"] or \
            row.get("tau") != sc["tau"] or row.get("active") != sc["active"]:
        return ["шард другой сцены/плана"]
    Y = row.get("Y")
    if not (isinstance(Y, list) and len(Y) == 3 and all(isinstance(y, bool) for y in Y)):
        return ["исходы"]
    if not sc["active"]:
        if Y != [sc["t32_success"]] * 3:
            p.append("неактивная сцена: исходы ≠ архиву")
        return p
    if Y[row["r0"]] != sc["t32_success"]:
        p.append("исход KEEP ≠ архиву")
    if int(np.argmax(row["logits"])) != row["r0"]:
        p.append("r0 ≠ argmax логитов")
    _jp, npz = scene_paths(sc)
    if not npz.exists() or sha256(npz) != row.get("npz_sha256"):
        p.append("npz изменён")
    else:
        z = np.load(npz)
        if z["h"].shape != (3, 32) or z["cmds"].shape != (3, H8, 7) or \
                z["scaled"].shape != (3, H8, 7) or \
                not np.array_equal(z["cmds"][row["r0"]], z["keep"]):
            p.append("формы/KEEP в npz")
        else:
            for r in range(3):
                sa = row["same_as"][r]
                if sa is not None and (sa == r or not np.array_equal(
                        z["scaled"][r], z["scaled"][sa])):
                    p.append(f"same_as уровня {r} ведёт на другую команду")
                ran = {x["r"] for x in row["runs"]}
                if sa is not None and sa != row["r0"] and sa not in ran:
                    p.append(f"same_as уровня {r} ведёт на нераскатанную ветвь")
            if row["n_distinct"] != len({z["scaled"][r].tobytes() for r in range(3)}):
                p.append("n_distinct ≠ командам")
    for r in range(3):
        sa = row["same_as"][r]
        if r != row["r0"] and sa is None and not any(x["r"] == r for x in row["runs"]):
            p.append(f"нет раскатки уровня {r}")
        if sa is not None and Y[r] != Y[sa]:
            p.append("совпадающие команды — разные исходы")
    for x in row["runs"]:
        if x["r"] != row["r0"] and Y[x["r"]] != x["success"]:
            p.append("исход ≠ раскатке")
    return p


# --- сбор -----------------------------------------------------------------------------------------
def collect(a, smoke=False):
    import k31_collect as kcol
    import k36_bank as kb36
    import k36_harness as kh
    import k36_protocol as pc
    import k37_bank as kbk
    import k40b_eval_base as kb40
    from k39_failure_probe import reference
    plan = load_plan()
    k36 = pc.load_prepare()
    if k36["sha1"] != plan["k36_prepare_sha1"]:
        raise SystemExit("K-36 prepare ≠ плану")
    arch = Path(plan["archive"])
    import k37_confirm as kcf
    c2, _k = kcf.load_plan(str(arch))
    if c2["sha256"] != plan["archive_plan"]:
        raise SystemExit("архив c2 ≠ плану")
    wants = {}
    for part in range(kcf.N_PARTS):
        for w in kcf.part_wants(c2, k36, part):
            wants[w["eid"]] = (part, w)
    card = kb40.Card(a.device)
    plock = None
    if smoke:
        scenes = plan["smoke"]
    else:
        k = int(a.part)
        scenes = sorted((s for s in plan["pilot"] if s["part"] == k),
                        key=lambda s: (s["task"], s["rank"]))
        ok, why = admission_ok(card, plan)
        if not ok:
            card.close()
            raise SystemExit(f"карта не допущена: {why}")
        (OUT / f"part-{k}").mkdir(parents=True, exist_ok=True)
        plock = card.kcf.Lock(str(OUT / f"part-{k}" / ".lock"), f"part {k}",
                              card.kcf.Busy)
        L = kcol.Ledger(str(OUT / f"ledger_part{k}.json"),
                        dict(base=plan["parts"][str(k)]["cap"]))
    rep, prob = dict(scenes=[]), []
    try:
        card.start()
        sim = kb36.BankSim("bank", kbk.SPACE, bank_dir=kbk.BANK_DIR)
        card.sims.append(sim)
        src = {}
        for sc in scenes:
            if not smoke:
                jp, _n = scene_paths(sc)
                if jp.exists():
                    row = pc.load_json(str(jp))
                    pr = scene_problems(row, sc, plan)
                    if pr:
                        raise SystemExit(f"{sc['eid']}: {pr}")
                    if not L.is_done(sc["eid"]):
                        L.settle(sc["eid"], int(row.get("spent", 0)))
                    continue
                if not sc["active"]:
                    L.reserve("base", sc["eid"], amount=CASE_RESERVE)
                    row = save_scene(sc, dict(Y=[sc["t32_success"]] * 3, r0=None,
                                              runs=[], spent=0), None, plan["sha256"])
                    L.commit(sc["eid"], 0)
                    continue
            part, w = wants[sc["eid"]]
            rec, z = reference(arch, part, w)
            if rec["npz_sha1"] != sc["npz_sha1"]:
                raise SystemExit(f"{sc['eid']}: архив изменился")
            if not src:
                src["v"], src["arm"] = card.source(k36, SEED)
            card.kcf.check_disk(str(OUT))
            if not smoke:
                L.reserve("base", sc["eid"], amount=CASE_RESERVE)
            res, tc = run_scene(sim, src["v"]["io"], src["arm"], sc, rec, z, smoke=smoke)
            spent = kcol.ENV["waiting_steps"] + sc["tau"] + sum(x["physical"]
                                                                for x in res["runs"])
            res["spent"] = int(spent)
            print(f"  t{sc['task']} {sc['case_id']} tau {sc['tau']}: r0 {res['r0']}, "
                  f"исходы {[int(y) for y in res['Y']]}, различных команд "
                  f"{res['n_distinct']}, RMS к KEEP {np.round(res['rms_vs_keep'], 4).tolist()}"
                  + (f", KEEP полностью = архиву {res['keep_full']}" if smoke else ""),
                  flush=True)
            if smoke:
                kf = res["keep_full"]
                if not (kf["same_actions"] and kf["same_summary"]):
                    prob.append(f"{sc['eid']}: KEEP ≠ архиву")
                rep["scenes"].append(dict(sc, **jsonable(res)))
                continue
            row = save_scene(sc, res, tc, plan["sha256"])
            pr = scene_problems(row, sc, plan)
            if pr:
                raise SystemExit(f"{sc['eid']}: ПРОБЛЕМЫ {pr} — резерв открыт")
            L.commit(sc["eid"], int(spent))
        src.clear()
        kh.free(card.torch)
        if smoke:
            rep.update(admitted=not prob, problems=prob, plan=plan["sha256"],
                       uuid=card.g["uuid"], host=socket.gethostname(), time=time.time())
            pc.save_json(str(smoke_path(card)), rep)
    except kcol.Mismatch as e:
        print(f"  техническое расхождение: {e}", flush=True)
        return TECH
    finally:
        if plock is not None:
            plock.release()
        card.close()
    if smoke:
        print("  smoke: " + ("ДОПУЩЕН" if not prob else "НЕ допущен: " + "; ".join(prob)))
        return OK if not prob else TECH
    print(f"  part {a.part}: готова")
    return OK


def smoke_path(card):
    return OUT / "smoke" / f"{socket.gethostname()}__{card.g['uuid']}.json"


def admission_ok(card, plan):
    import k36_protocol as pc
    sp = smoke_path(card)
    if not sp.exists():
        return False, f"нет smoke этой карты {sp}"
    r = pc.load_json(str(sp))
    if not r.get("admitted") or r.get("plan") != plan["sha256"] or \
            r.get("uuid") != card.g["uuid"]:
        return False, "smoke не допущен или для другого плана/карты"
    return True, ""


def ledgers_problems(plan):
    """Журналы частей закрыты: нет открытого резерва, учтены ровно сцены
    части, расход = сумме."""
    import k36_protocol as pc
    p = []
    for k in range(N_PARTS):
        lp = OUT / f"ledger_part{k}.json"
        if not lp.exists():
            p.append(f"part {k}: нет журнала")
            continue
        d = pc.load_json(str(lp))
        want = {s["eid"] for s in plan["pilot"] if s["part"] == k}
        if d.get("pending") is not None:
            p.append(f"part {k}: открытый резерв")
        if set(d["done"]) != want:
            p.append(f"part {k}: учтено {len(d['done'])} из {len(want)}")
        tot = sum(int(v["actual"]) for v in d["done"].values())
        if d["spent"].get("base", 0) != tot + CASE_RESERVE * len(d["crashes"]):
            p.append(f"part {k}: расход ≠ сумме")
    return p


def status(a):
    plan = load_plan(verify=False)
    for k in range(N_PARTS):
        sc = [s for s in plan["pilot"] if s["part"] == k]
        done = sum(scene_paths(s)[0].exists() for s in sc)
        print(f"  part {k}: {done}/{len(sc)} сцен")
    return OK


# --- дообучение и анализ ------------------------------------------------------------------------
def fit_delta(h, lg0, Y, cfg=FIT):
    """h [N,3,32], lg0 [N,3], Y [N,3] (0/1), KEEP = argmax lg0 -> δ [32]."""
    import torch
    h = torch.as_tensor(h, dtype=torch.float64)
    lg0 = torch.as_tensor(lg0, dtype=torch.float64)
    Y = torch.as_tensor(Y, dtype=torch.float64)
    r0 = lg0.argmax(1)
    adv = Y - Y.gather(1, r0[:, None])
    if not bool(adv.abs().gt(0).any()):     # награда без градиента: оптимум δ = 0
        return np.zeros(h.shape[-1])
    lp0 = torch.log_softmax(lg0, 1)
    d = torch.zeros(h.shape[-1], dtype=torch.float64, requires_grad=True)
    opt = torch.optim.Adam([d], lr=cfg["lr"])
    for _ in range(cfg["steps"]):
        opt.zero_grad()
        lg = lg0 + h @ d
        lp = torch.log_softmax(lg, 1)
        p = lp.exp()
        kl = (p * (lp - lp0)).sum(1)
        obj = ((p * adv).sum(1) - cfg["lam"] * kl).mean()
        (-obj).backward()
        opt.step()
    return d.detach().numpy()


def paired(ya, yb):
    d = np.asarray(ya, int) - np.asarray(yb, int)
    return dict(W=int((d == 1).sum()), L=int((d == -1).sum()), D=int(d.sum()),
                N=len(d), delta_pp=100 * float(d.mean()) if len(d) else 0.0)


def installed(actor, d):
    """Копия актора со строкой out.weight[0] + δ."""
    import copy
    import torch
    a2 = copy.deepcopy(actor)
    with torch.no_grad():
        a2.out.weight[0] += torch.as_tensor(d, dtype=a2.out.weight.dtype)
    return a2


def route(actor, X):
    """Штатный выбор уровня актором по одному наблюдению (argmax, первый
    максимум, как k32_dist.deterministic)."""
    import torch
    import k32_dist as kd
    with torch.no_grad(), torch.autocast("cpu", enabled=False):
        lg, _raw = actor(torch.as_tensor(np.asarray(X)[None], dtype=torch.float32))
    return kd.deterministic(lg[0].numpy(), np.zeros((3, 6), np.float32))[0]


def evaluate(rows, actor, fit=FIT):
    """rows: dict(task, fold, active, Y[3], h[3,32]|None, logits[3]|None,
    X|None) -> исходы по вариантам и сводка. Маршрут дообученного —
    штатным актором с установленной строкой (по одному наблюдению)."""
    out = dict(T32=[], tuned=[], fixed=[], oracle=[])
    meta = dict(changed=0, checks=[])
    deltas = {}
    for f in range(N_FOLDS):
        tr = [r for r in rows if r["fold"] != f and r["active"]]
        te = [r for r in rows if r["fold"] == f]
        if tr:
            d = fit_delta(np.stack([r["h"] for r in tr]), np.stack([r["logits"] for r in tr]),
                          np.array([r["Y"] for r in tr], float), fit)
        else:
            d = np.zeros(32)
        deltas[f] = d
        fixed = {}
        for t in TASKS:
            tt = [r for r in tr if r["task"] == t]
            sr = [np.mean([r["Y"][lv] for r in tt]) if tt else 0.0 for lv in range(3)]
            fixed[t] = int(np.argmax(sr))
        a2 = installed(actor, d)
        act_te = [r for r in te if r["active"]]
        if act_te:
            chk = install_check(actor, a2, d, act_te)
            meta["checks"].append(chk)
            if not (chk["mu_same"] and chk["recorded_logits_ok"] and
                    chk["n_params_changed"] <= 32):
                raise SystemExit(f"фолд {f}: установка строки не прошла проверку {chk}")
        for r in te:
            if not r["active"]:
                y = r["Y"][0]
                for k in out:
                    out[k].append((r, y))
                continue
            r0 = route(actor, r["X"])
            if r0 != int(np.argmax(r["logits"])):
                raise SystemExit(f"{r['case_id']}: маршрут актора ≠ записанному r0")
            rt = route(a2, r["X"])
            meta["changed"] += int(rt != r0)
            out["T32"].append((r, r["Y"][r0]))
            out["tuned"].append((r, r["Y"][rt]))
            out["fixed"].append((r, r["Y"][fixed[r["task"]]]))
            out["oracle"].append((r, max(r["Y"])))
    key = {k: sorted(v, key=lambda x: (x[0]["task"], x[0]["case_id"])) for k, v in out.items()}
    Yv = {k: [int(y) for _r, y in v] for k, v in key.items()}
    tasks = [r["task"] for r, _y in key["T32"]]
    res = dict(n=len(rows), sr={k: float(np.mean(v)) for k, v in Yv.items()},
               tuned_t32=paired(Yv["tuned"], Yv["T32"]),
               tuned_fixed=paired(Yv["tuned"], Yv["fixed"]),
               oracle_t32=paired(Yv["oracle"], Yv["T32"]),
               by_task={str(t): dict(
                   tuned_t32=paired([y for y, tk in zip(Yv["tuned"], tasks) if tk == t],
                                    [y for y, tk in zip(Yv["T32"], tasks) if tk == t]),
                   tuned_fixed=paired([y for y, tk in zip(Yv["tuned"], tasks) if tk == t],
                                      [y for y, tk in zip(Yv["fixed"], tasks) if tk == t]),
                   oracle_t32=paired([y for y, tk in zip(Yv["oracle"], tasks) if tk == t],
                                     [y for y, tk in zip(Yv["T32"], tasks) if tk == t]))
                   for t in TASKS},
               active=sum(r["active"] for r in rows),
               route_changed=meta["changed"],
               outcome_differs=sum(1 for r in rows if r["active"] and len(set(r["Y"])) > 1),
               install_checks=meta["checks"],
               delta_norm={str(f): float(np.linalg.norm(d)) for f, d in deltas.items()})
    a, b = res["tuned_t32"]["D"], res["tuned_fixed"]["D"]
    # go_fresh — выигрыш у обоих контролей; generator — нет резерва у трёх
    # команд или выигрыш только задним числом; fixed_suffices — дообученный
    # лучше T32, но не лучше фиксированного уровня
    res["decision"] = "go_fresh" if a > 0 and b > 0 else (
        "generator" if res["oracle_t32"]["D"] <= 1 or a <= 0 else "fixed_suffices")
    return res


def install_check(actor, a2, d, rows):
    """mu побитово прежние, записанные логиты = исходному актору, logits
    установленного ≈ logits + h·δ, изменено ≤ 32 весов."""
    import torch
    import k32_dist as kd
    X = torch.as_tensor(np.stack([r["X"] for r in rows]), dtype=torch.float32)
    with torch.no_grad(), torch.autocast("cpu", enabled=False):
        lg1, raw1 = actor(X)
        lg2, raw2 = a2(X)
    mu_same = bool(torch.equal(kd.mu_of(torch, raw1), kd.mu_of(torch, raw2)))
    pred = np.stack([np.asarray(r["logits"], np.float64) + np.asarray(r["h"], np.float64) @ d
                     for r in rows])
    lg_ok = bool(np.allclose(lg2.numpy(), pred, atol=1e-4))
    rec_ok = bool(np.allclose(lg1.numpy(), np.stack([r["logits"] for r in rows]), atol=1e-5))
    n_changed = int(sum((p1 != p2).sum() for p1, p2 in
                        zip(actor.parameters(), a2.parameters())))
    return dict(mu_same=mu_same, logits_ok=lg_ok, recorded_logits_ok=rec_ok,
                n_params_changed=n_changed)


def analyze(a):
    import torch
    import k36_harness as kh
    import k36_protocol as pc
    plan = load_plan()
    k36 = pc.load_prepare()
    if k36["sha1"] != plan["k36_prepare_sha1"]:
        raise SystemExit("K-36 prepare ≠ плану")
    rows, prob = [], ledgers_problems(plan)
    for sc in plan["pilot"]:
        jp, npz = scene_paths(sc)
        if not jp.exists():
            prob.append(f"{sc['eid']}: нет шарда")
            continue
        row = pc.load_json(str(jp))
        pr = scene_problems(row, sc, plan)
        if pr:
            prob.append(f"{sc['eid']}: {pr}")
            continue
        r = dict(task=sc["task"], fold=sc["fold"], case_id=sc["case_id"],
                 active=sc["active"], Y=row["Y"])
        if sc["active"]:
            z = np.load(npz)
            r.update(h=z["h"], logits=z["logits"], X=z["X"], H=row["H"])
        rows.append(r)
    if prob or len(rows) != len(plan["pilot"]):
        raise SystemExit("анализ: " + "; ".join(prob[:4]))
    H = next(r["H"] for r in rows if r["active"])
    actor, _c = kh.load_actor(torch, k36, "T", SEED, H)
    res = evaluate(rows, actor, plan["fit"])
    res["plan"] = plan["sha256"]
    pc.save_json(str(OUT / "analysis.json"), jsonable(res))
    sr = res["sr"]
    print(f"  {res['n']} сцен (активных развилок {res['active']}); SR: T32 "
          f"{100 * sr['T32']:.1f}%, дообученный {100 * sr['tuned']:.1f}%, фиксированный "
          f"уровень {100 * sr['fixed']:.1f}%, лучший из трёх {100 * sr['oracle']:.1f}%")
    for k, nm in (("tuned_t32", "дообученный − T32"), ("tuned_fixed",
                                                       "дообученный − фиксированный"),
                  ("oracle_t32", "лучший из трёх − T32")):
        c = res[k]
        print(f"  {nm}: W {c['W']} L {c['L']} D {c['D']:+d}, Δ {c['delta_pp']:+.1f} п.п.; "
              "по задачам " + ", ".join(f"t{t} {res['by_task'][str(t)][k]['D']:+d}"
                                        for t in TASKS))
    print(f"  смена маршрута на отложенных {res['route_changed']}/{res['active']}; сцен с "
          f"разными исходами вариантов {res['outcome_differs']}; |δ| по фолдам "
          f"{res['delta_norm']}")
    print(f"  установка строки: {res['install_checks']}")
    print(f"  решение: {res['decision']}")
    return OK


# --- самопроверка ---------------------------------------------------------------------------------
def selftest():
    import torch
    import k31_collect as kcol
    # 1. выбор сцен, границы, фолды
    rng = np.random.default_rng(0)
    eps = []
    for t in TASKS:
        for i in range(60):
            n = int(rng.integers(20, 76))
            eps.append(dict(want=dict(eid=f"e{t}_{i}", task=t, case_id=f"c{i:03d}",
                                      reset_id=i), part=i % 12, success=bool(i % 3),
                            steps=8 * n - 3, calls=[8 * k for k in range(n)],
                            npz_sha1="x", physical=600))
    pil, smk, b = select(eps)
    pil2, _s, _b = select(list(reversed(eps)))
    assert [p["eid"] for p in pil] == [p["eid"] for p in pil2]
    assert len(pil) == 96 and len(smk) == 3
    for t in TASKS:
        assert {p["eid"] for p in pil if p["task"] == t}.isdisjoint(
            {s["eid"] for s in smk if s["task"] == t})
        for f in range(N_FOLDS):
            assert sum(p["task"] == t and p["fold"] == f for p in pil) == 8
        assert sum(p["task"] == t and p["part"] == 0 for p in pil) == 16
        assert all(0 <= p["j"] <= b[str(t)] for p in pil if p["task"] == t)
    for p in pil:
        e = next(e for e in eps if e["want"]["eid"] == p["eid"])
        assert p["active"] == (p["tau"] in e["calls"])
    # 2. дообучение: только δ; одинаковые исходы -> δ ≡ 0
    N = 72
    h = rng.normal(size=(N, 3, 32))
    lg0 = rng.normal(size=(N, 3)) * 0.3
    Y = np.ones((N, 3))
    assert np.array_equal(fit_delta(h, lg0, Y), np.zeros(32))
    Y = np.zeros((N, 3))
    Y[:, 2] = 1.0
    h[:, 2, 0] += 1.0
    d = fit_delta(h, lg0, Y)
    lg1 = lg0 + h @ d
    assert (lg1.argmax(1) == 2).mean() > (lg0.argmax(1) == 2).mean()
    # 3. оценка на синтетике и установка строки в настоящий Actor
    import k32_model as km32
    H = 4
    norm = dict(actor_mean=np.zeros(4 * H + 67), actor_std=np.ones(4 * H + 67),
                critic_mean=np.zeros(6 * H + 72), critic_std=np.ones(6 * H + 72))
    act, _c = km32.build(torch, H, 6, 0, norm)
    with torch.no_grad():
        g = torch.Generator().manual_seed(1)
        for p_ in act.out.parameters():
            p_.add_(torch.randn(p_.shape, generator=g) * 0.3)
    rows = []
    for i in range(96):
        t = TASKS[i % 3]
        X = rng.normal(size=(3, 4 * H + 67)).astype(np.float32)
        hh = hidden(torch, act, X).numpy()
        with torch.no_grad():
            lg, _raw = act(torch.as_tensor(X[None]))
        lgn = lg[0].numpy()
        y = [False, False, bool(hh[2, 0] > 0)]
        y[int(np.argmax(lgn))] = bool(i % 2)
        act_ = i % 10 != 0
        rows.append(dict(task=t, fold=(i // 3) % 4, case_id=f"c{i}", active=act_,
                         Y=y if act_ else [bool(i % 2)] * 3, h=hh, logits=lgn, X=X))
    res = evaluate(rows, act, dict(FIT, steps=50))
    assert res["n"] == 96 and res["active"] == sum(r["active"] for r in rows)
    for c in res["install_checks"]:
        assert c["mu_same"] and c["logits_ok"] and \
            c["recorded_logits_ok"] and c["n_params_changed"] <= 32, c
    # маршрут дообученного — именно установленным актором
    dd = rng.normal(size=32)
    a2 = installed(act, dd)
    for r in rows[:10]:
        with torch.no_grad():
            lg2, _ = a2(torch.as_tensor(r["X"][None]))
        assert route(a2, r["X"]) == int(np.argmax(lg2[0].numpy()))
    assert res["sr"]["oracle"] >= max(res["sr"]["T32"], res["sr"]["tuned"])
    # 4. неверный хеш развилки -> Mismatch
    try:
        kcol.run_episode(kcol.FakeSim(), kcol.FakeIO(), kcol.FakeAgent(), 0, 0,
                         prefix=np.zeros((8, 7), np.float32),
                         fork=dict(tau=8, hash="x", a_codec=np.zeros((8, 7), np.float32)))
        raise AssertionError("чужой хеш принят")
    except kcol.Mismatch:
        pass
    # 5. проверка шарда: неактивная сцена, совпадающие команды
    plan = dict(sha256="P")
    sc = dict(eid="e", tau=16, active=False, t32_success=True)
    assert scene_problems(dict(plan="P", eid="e", tau=16, active=False, Y=[True] * 3),
                          sc, plan) == []
    assert scene_problems(dict(plan="P", eid="e", tau=16, active=False,
                               Y=[True, False, True]), sc, plan)
    # ошибочная дедупликация: same_as на несовпадающую команду
    import tempfile
    g_ = globals()
    keep_out = g_["OUT"]
    with tempfile.TemporaryDirectory() as td:
        g_["OUT"] = Path(td)
        try:
            sca = dict(eid="e2", task=0, case_id="c", tau=16, active=True, t32_success=True)
            cm = rng.normal(size=(3, H8, 7)).astype(np.float32)
            tcx = dict(X=np.zeros((3, 10), np.float32), h=np.zeros((3, 32), np.float32),
                       logits=np.array([1.0, 0, 0], np.float32), mu=np.zeros((3, 6)),
                       cmds=cm, keep=cm[0], scaled=cm, H=4)
            bad = dict(Y=[True, True, True], r0=0, same_as=[None, 0, 0], runs=[],
                       n_distinct=3, logits=[1.0, 0, 0])
            rw = save_scene(sca, bad, tcx, "P")
            assert any("same_as" in x for x in scene_problems(rw, sca, plan)), \
                scene_problems(rw, sca, plan)
            cm2 = cm.copy()
            cm2[1] = cm2[0]
            cm2[2] = cm2[0]
            cm3 = cm.copy()
            cm3[2] = cm3[1]
            loop = dict(bad, same_as=[None, 2, 1], n_distinct=2)
            rw = save_scene(sca, loop, dict(tcx, cmds=cm3, keep=cm3[0], scaled=cm3), "P")
            assert any("нераскатанную" in x for x in scene_problems(rw, sca, plan))
            good = dict(bad, n_distinct=1)
            rw = save_scene(sca, good, dict(tcx, cmds=cm2, keep=cm2[0], scaled=cm2), "P")
            assert scene_problems(rw, sca, plan) == [], scene_problems(rw, sca, plan)
        finally:
            g_["OUT"] = keep_out
    # 6. три команды на игрушечном T32 (k32_policy, fake BAR)
    _toy_three(torch)
    print("k44_level selftest ok")
    return 0


def _toy_three(torch):
    import k21_model as km
    import k25_model as k25m
    import k29_model as k29m
    import k32_model as km32
    import k32_policy as kpol
    k29m.no_tf32(torch)
    M = k29m.build(torch)
    L = np.array([-1.1, -2.0, -1.5, -0.5, -3.0, -1.0])
    U = np.array([4.0, 1.0, 2.5, 0.7, 3.0, 2.0])
    mod = k25m.build(torch)["K25"](km.fake_bar(torch), L, U, seed=0).eval()
    with torch.no_grad():
        g = torch.Generator().manual_seed(3)
        for p in list(mod.cond.parameters()) + list(mod.readout.parameters()):
            p.add_(torch.randn(p.shape, generator=g) * 0.05)
    for p in mod.parameters():
        p.requires_grad_(False)
    dec = M["Decoder"](mod).freeze()
    H = mod.H
    norm = dict(actor_mean=np.zeros(4 * H + 67), actor_std=np.ones(4 * H + 67),
                critic_mean=np.zeros(6 * H + 72), critic_std=np.ones(6 * H + 72))
    act, _c = km32.build(torch, H, 6, 0, norm)
    with torch.no_grad():
        g = torch.Generator().manual_seed(5)
        for p in act.out.parameters():
            p.add_(torch.randn(p.shape, generator=g) * 0.5)
    arm = kpol.Arm(torch, mod, dec, M, kind="T", seed=0, actor=act)
    bt = km.fake_batch(torch, B=1, seed=2)

    class IO:
        def task_desc(self, t):
            return "toy"

        def prep(self, obs, desc, task):
            return bt, 1, np.zeros((1, 8))
    tc = three_commands(arm, IO(), 8, 3, 7, None, 16)
    arm2 = kpol.Arm(torch, mod, dec, M, kind="T", seed=0, actor=act)
    arm2.begin(8, 3, 7)
    arm2.call = 2
    a_ref, rec = arm2.decide(bt, 1, np.zeros((1, 8)), 16)
    assert np.array_equal(tc["keep"], a_ref) and tc["r0"] == rec["r"]
    assert np.array_equal(tc["cmds"][tc["r0"]], a_ref)
    for r in range(3):
        assert np.array_equal(tc["cmds"][r][:, 6], a_ref[:, 6])
    others = [r for r in range(3) if r != tc["r0"]]
    assert any(not np.array_equal(tc["cmds"][r], a_ref) for r in others)
    with torch.no_grad():
        lg, _raw = act(torch.as_tensor(tc["X"][None]))
    assert np.allclose(lg[0].numpy(), tc["logits"], atol=1e-6)
    w0, b0 = act.out.weight[0].detach().numpy(), float(act.out.bias[0].detach())
    assert np.allclose(tc["h"] @ w0 + b0, tc["logits"], atol=1e-5)


def main():
    if "--selftest" in sys.argv:
        return selftest()
    ap = argparse.ArgumentParser(description="K-44: выбор уровня в T32")
    sub = ap.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("prepare")
    p.add_argument("--archive", default=str(ARCHIVE))
    p = sub.add_parser("smoke")
    p.add_argument("--device", required=True)
    p = sub.add_parser("collect")
    p.add_argument("--part", required=True)
    p.add_argument("--device", required=True)
    sub.add_parser("status")
    sub.add_parser("analyze")
    a = ap.parse_args()
    if a.cmd == "prepare":
        return prepare(a)
    if a.cmd == "smoke":
        return collect(a, smoke=True)
    if a.cmd == "collect":
        return collect(a)
    return dict(status=status, analyze=analyze)[a.cmd](a)


if __name__ == "__main__":
    sys.exit(main())
