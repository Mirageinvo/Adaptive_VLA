#!/usr/bin/env python3
"""K-50: одна поправка на фиксированном уровне и итог полного эпизода."""

import argparse
from collections import Counter
import hashlib
import json
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

import k31_collect as col
import k32_dist as dist
import k36_harness as kh
import k36_protocol as pc
import k37_confirm as kcf
from k39_cache import Replay
from k42_audit import archive_jobs
from k40b_eval_base import Card
import k46_selfroll as pilot
import k46_selfroll_data as data46
from k48_train import context_digest, positive, save_context, source_ids
import k49_k50_actor as common


PROTOCOL = "k50-fixed-route-v1"
OUT = Path("reports/k50/fork/v1")
DATA = Path("data/k50/fork/v1")
CHECKPOINT = DATA / "actor.pt"
FIT_REPORT = OUT / "train.json"
PER_GROUP, DEV_PER_GROUP = 8, 4
DEV_MIN_NET = 1
BRANCHES = ("KEEP", "PLUS", "MINUS")
STEPS, LR, ANCHOR = 200, 3e-4, 1.0
KEYS = ("hidden", "raw", "codec", "executed")


def code_shas():
    files = ("k50_actor_fork.py", "k39_cache.py", "k39_failure_probe.py", "k42_audit.py",
             "k46_selfroll.py", "k46_selfroll_data.py")
    return common.code_shas() | {f: kcf.sha256(Path(__file__).with_name(f)) for f in files}


def stable_key(kind, case):
    return hashlib.sha256(f"{PROTOCOL}|{kind}|{case}".encode()).digest()


def choose_cases(groups, number):
    train, dev = [], []
    for keep in (False, True):
        rank = sorted(groups[keep], key=lambda s: stable_key("dev", s["case_id"]))
        dev.extend(rank[:DEV_PER_GROUP])
        pool = sorted(rank[DEV_PER_GROUP:], key=lambda s: stable_key("collect", s["case_id"]))
        start = (number - 1) * PER_GROUP
        selected = pool[start:start + PER_GROUP]
        if len(selected) != PER_GROUP:
            raise SystemExit(f"раунд {number}, KEEP={int(keep)}: доступно {len(selected)}/{PER_GROUP} новых сцен")
        train.extend(selected)
    return train, dev


def bank_candidates(parent, plan46):
    archive = Path(parent["archive"])
    audit = pc.load_json(parent["audit"])
    jobs = {j["want"]["eid"]: j for j in archive_jobs(archive)}
    by_id = {r["eid"]: r for r in audit["rows"]}
    if (audit.get("partial") is not False or audit["cfg"]["budget"] != pilot.BUDGET
            or len(by_id) != len(audit["rows"]) or jobs.keys() != by_id.keys()):
        raise SystemExit("нужен полный аудит архива c2 с развилками K-46")
    excluded = {r["case_id"] for r in (*plan46["rescue"], *plan46["keep"]) if r["split"] == "val"}
    excluded.update(r["case_id"] for r in parent["smoke"])
    groups = {False: [], True: []}
    for eid, row in by_id.items():
        tau = row["handoff"]["tau"]
        job, w = jobs[eid], jobs[eid]["want"]
        case = w["case_id"]
        if (row["case_id"], row["seed"], row["success"]) != (case, w["seed"], job["success"]):
            raise SystemExit(f"{eid}: аудит и архив расходятся")
        if w["seed"] != common.SEED or tau is None or case in excluded:
            continue
        if (w["task"] != common.TASK or not isinstance(tau, int) or not 0 < tau < row["steps"]
                or tau % col.N8 or col.ENV["max_steps"] - tau < pilot.BUDGET):
            raise SystemExit(f"{eid}: некорректная развилка tau={tau}")
        groups[row["success"]].append(dict(eid=eid, case_id=case, reset_id=w["reset_id"], tau=tau,
                                          task=w["task"], keep=row["success"], keep_steps=row["steps"],
                                          npz_sha1=job["npz_sha1"], archive_part=job["part"], want=w))
    return groups


def pin_scene(archive, scene):
    summary, z = archive_read(archive, scene)
    i = int(np.flatnonzero(z["j_elapsed"] == scene["tau"])[0])
    r0 = int(z["j_r"][i])
    mean = z["j_mu"][i, r0] if "j_mu" in z else z["j_eta"][i]
    if not np.array_equal(mean, z["j_eta"][i]):
        raise SystemExit(f"{scene['eid']}: архивный KEEP не детерминирован")
    key = int.from_bytes(stable_key("delta", scene["case_id"])[:8], "big")
    delta = dist.SIGMA * np.random.default_rng(key).standard_normal(len(mean))
    return dict(scene, keep_actions_sha1=summary["actions_sha1"], r0=r0, mu0=mean.tolist(),
                rng_key=key, delta=delta.tolist())


def archive_read(archive, scene):
    rec, z = pilot.reference(Path(archive), scene["archive_part"], scene["want"])
    s = rec["summary"]
    if (rec["npz_sha1"] != scene["npz_sha1"] or s["success"] != scene["keep"]
            or s["steps"] != scene["keep_steps"] or np.count_nonzero(z["j_elapsed"] == scene["tau"]) != 1
            or scene.get("keep_actions_sha1", s["actions_sha1"]) != s["actions_sha1"]):
        raise SystemExit(f"{scene['eid']}: архивный KEEP отличается от плана")
    return s, z


def round_dir(number):
    return OUT / f"round-{number:02d}"


def prepare(args):
    plan46, parent = data46.load_plan()
    prep = pilot.load_inputs(parent)
    train, dev = choose_cases(bank_candidates(parent, plan46), args.round)
    archive = parent["archive"]
    path = round_dir(args.round) / "plan.json"
    plan = dict(protocol=PROTOCOL, code=code_shas(), source=source_ids(prep), archive=archive,
                archive_sha256=parent["archive_sha256"], audit=parent["audit"],
                audit_sha256=parent["audit_sha256"], parent46=parent["sha256"],
                split46=plan46["sha256"], round=args.round, sigma=dist.SIGMA, environment=col.ENV,
                dev_min_net=DEV_MIN_NET,
                scenes=[pin_scene(archive, s) for s in train], dev=[pin_scene(archive, s) for s in dev])
    plan["sha256"] = kcf.canon_sha(plan)
    lock = kcf.Lock(str(OUT / ".prepare.lock"), "план развилок K-50", kcf.Busy)
    try:
        if path.exists() and pc.load_json(path) != plan:
            raise SystemExit("раунд K-50 уже закреплён на другом наборе")
        if not path.exists():
            pc.save_json(str(path), plan)
    finally:
        lock.release()
    print(f"{path}: {len(train)} развилок, {len(dev)} отдельных dev-сцен")


def load_plan(number):
    plan = pc.load_json(round_dir(number) / "plan.json")
    cases = [s["case_id"] for s in (*plan["scenes"], *plan["dev"])]
    if (plan["sha256"] != kcf.canon_sha({k: v for k, v in plan.items() if k != "sha256"})
            or plan["protocol"] != PROTOCOL or plan["code"] != code_shas() or plan["round"] != number
            or plan["environment"] != col.ENV or plan["sigma"] != dist.SIGMA or plan["dev_min_net"] != DEV_MIN_NET
            or len(plan["scenes"]) != 2 * PER_GROUP or len(plan["dev"]) != 2 * DEV_PER_GROUP
            or len(set(cases)) != len(cases) or kcf.sha256(plan["audit"]) != plan["audit_sha256"]):
        raise SystemExit("план K-50 или закреплённые входы изменились")
    return plan


def observe(sim, io, arm, scene, summary, archive):
    tau = scene["tau"]
    replay = Replay(sim, io, common.TASK, scene["reset_id"])
    if (replay.ih[0][0], replay.ih[1][0]) != (summary["init_hash"], summary["init_hash_full"]):
        raise col.Mismatch("начальное наблюдение отличается от архива")
    for action in archive["actions"][:tau]:
        replay.step(action)
    if replay.done_step >= 0:
        raise col.Mismatch("эпизод завершился до точки вмешательства")
    arm.begin(common.TASK, scene["reset_id"], kh.episode_number(scene["eid"]))
    arm.call = tau // col.N8
    cmd, rec = arm.decide(*io.prep(replay.obs, io.task_desc(common.TASK), common.TASK), tau)
    i = int(np.flatnonzero(archive["j_elapsed"] == tau)[0])
    k = int(archive["j_k"][i])
    if (rec["r"] != scene["r0"] or not np.array_equal(rec["eta"], np.asarray(scene["mu0"], np.float32))
            or cmd.tobytes() != archive["j_a_codec"][i].tobytes()
            or io.scale(cmd[None])[0, :k].tobytes() != archive["actions"][tau:tau + k].tobytes()):
        raise col.Mismatch(f"{scene['eid']}: команда T32 на развилке отличается от архивного KEEP")
    return col.obs_hash(replay.obs), cmd, rec


def rollout(sim, io, base, scene, summary, archive, fork_hash, command):
    tau = scene["tau"]
    prefix = archive["actions"][:tau]
    ep = col.run_episode(pilot.CheckedStart(sim, summary), io, base, common.TASK,
                         scene["reset_id"], prefix=prefix,
                         fork=dict(tau=tau, hash=fork_hash, a_codec=command))
    first, *rest = ep["calls"]
    k = first["k"]
    if (first["tau"] != tau or first["hash"] != fork_hash or not first["forced"]
            or any(c["forced"] for c in rest) or ep["actions"][:tau].tobytes() != prefix.tobytes()
            or ep["actions"][tau:tau + k].tobytes() != io.scale(command[None])[0, :k].tobytes()):
        raise col.Mismatch(f"{scene['eid']}: префикс или единственная подмена не воспроизводятся")
    return ep


def verify_keep(ep, summary, archive):
    if (ep["actions"].tobytes() != archive["actions"].tobytes()
            or any(ep[k] != summary[k] for k in kh.SUMMARY)):
        raise col.Mismatch("контрольный эпизод KEEP отличается от архива")


def paired_candidates(arm, scene, command):
    mean = np.asarray(scene["mu0"], dtype=np.float64)
    delta = np.asarray(scene["delta"], dtype=np.float64)
    return np.stack((command, *(arm.command(scene["r0"], (mean + sign * delta).astype(np.float32),
                                             command[:, 6]) for sign in (1, -1))))


def run_scene(sim, io, base, arm, scene, plan):
    summary, archive = archive_read(plan["archive"], scene)
    fork_hash, keep, _ = observe(sim, io, arm, scene, summary, archive)
    codec = paired_candidates(arm, scene, keep)
    executed = io.scale(codec)
    diff = executed[..., :6].astype(np.float64) - executed[0, :, :6]
    rms = dict(zip(BRANCHES, np.sqrt(np.mean(diff ** 2, axis=(1, 2))).tolist()))
    results, seen, rms_executed = {}, {}, {}
    for i, name in enumerate(BRANCHES):
        key = executed[i].tobytes()
        if key in seen:
            results[name] = dict(success=results[seen[key]]["success"], same_as=seen[key])
            rms_executed[name] = rms_executed[seen[key]]
            continue
        ep = rollout(sim, io, base, scene, summary, archive, fork_hash, codec[i])
        if i == 0:
            verify_keep(ep, summary, archive)
        seen[key] = name
        k = ep["calls"][0]["k"]
        rms_executed[name] = float(np.sqrt(np.mean(diff[i, :k] ** 2)))
        results[name] = dict(success=ep["success"], same_as=None,
                             summary={k: ep[k] for k in kh.SUMMARY}, seconds=ep["seconds"],
                             executed_steps=k)
    meta = dict(plan=plan["sha256"], case_id=scene["case_id"], tau=scene["tau"], fork_hash=fork_hash,
                r0=scene["r0"], mu0=scene["mu0"], rng_key=scene["rng_key"], delta=scene["delta"],
                results=results, rms_vs_keep=rms, rms_executed_vs_keep=rms_executed, width=arm.H)
    arrays = dict(codec=codec, executed=executed, hidden=arm.hidden.numpy().copy(), raw=arm.raw.numpy().copy())
    return meta, arrays


def scene_path(plan, scene):
    return DATA / f"round-{plan['round']:02d}" / f"{scene['case_id']}.npz"


def read_result(plan, scene):
    path = scene_path(plan, scene)
    with np.load(path, allow_pickle=False) as z:
        meta = json.loads(str(z["meta"]))
        arrays = {k: z[k] for k in KEYS}
    identity = {k: scene[k] for k in ("case_id", "tau", "r0", "mu0", "rng_key", "delta")}
    results = meta["results"]
    if (meta.pop("payload_sha256", None) != context_digest(meta, arrays)
            or meta["plan"] != plan["sha256"] or any(meta[k] != v for k, v in identity.items())
            or arrays["codec"].shape != (3, col.N8, 7) or arrays["executed"].shape != (3, col.N8, 7)
            or set(results) != set(BRANCHES) or results["KEEP"]["success"] != scene["keep"]):
        raise SystemExit(f"{path}: результат развилки повреждён или относится к другому плану")
    seen = {}
    for name, command in zip(BRANCHES, arrays["executed"]):
        row = results[name]
        key = command.tobytes()
        twin = seen.get(key)
        if (type(row["success"]) is not bool or row["same_as"] != twin
                or (twin is not None and row["success"] != results[twin]["success"])):
            raise SystemExit(f"{path}: дедупликация или исход {name} расходятся с исполненной командой")
        if twin is None:
            summary = row.get("summary")
            if not isinstance(summary, dict) or summary.get("success") is not row["success"]:
                raise SystemExit(f"{path}: исход {name} расходится с summary.success")
            seen[key] = name
    return meta, arrays


def resources(card, plan):
    prep = pc.load_prepare()
    archived, _ = kcf.load_plan(plan["archive"])
    if plan["source"] != source_ids(prep) or plan["archive_sha256"] != archived["sha256"]:
        raise SystemExit("источник T32_s0 или архив c2 отличается от плана")
    sim, io, base = pilot.open_sim(card, prep)
    return sim, io, base, common.ObservationArm(base), prep


def collect(args):
    plan = load_plan(args.round)
    lock = kcf.Lock(str(DATA / f".collect-{args.round}.lock"), "развилки K-50", kcf.Busy)
    try:
        card = Card(args.device)
        try:
            sim, io, base, arm, _ = resources(card, plan)
            for i, scene in enumerate(plan["scenes"], 1):
                path = scene_path(plan, scene)
                if path.exists():
                    meta, _ = read_result(plan, scene)
                else:
                    meta, arrays = run_scene(sim, io, base, arm, scene, plan)
                    save_context(path, meta, arrays)
                y = "/".join(str(int(meta["results"][k]["success"])) for k in BRANCHES)
                print(f"{i}/{len(plan['scenes'])} {scene['case_id']}: KEEP/PLUS/MINUS {y}", flush=True)
        finally:
            card.close()
    finally:
        lock.release()


def classify(results):
    keep, plus, minus = (results[name]["success"] for name in BRANCHES)
    if not keep and plus != minus:
        return "directional_rescue"
    if not keep and plus and minus:
        return "both_rescue"
    if keep and not (plus and minus):
        return "harm"
    return "same"


def summarize(rows):
    counts = Counter(classify(r["results"]) for r in rows)
    n = counts["directional_rescue"]
    decision = ("expand" if n >= 2 else "replicate" if n == 1
                else "defer" if counts["harm"] > counts["both_rescue"] else "inspect")
    return dict(counts=dict(counts), decision=decision,
                directional_scene_ids=[r["case_id"] for r in rows
                                       if classify(r["results"]) == "directional_rescue"],
                unique_alternatives=sum(r["results"][k]["same_as"] is None for r in rows
                                        for k in BRANCHES[1:]))


def read_rounds(number):
    plans = [load_plan(i) for i in range(1, number + 1)]
    first = plans[0]
    ids = [s["case_id"] for plan in plans for s in plan["scenes"]]
    if len(set(ids)) != len(ids) or set(ids) & {s["case_id"] for s in first["dev"]} or any(
            (p["source"], p["dev"], p["archive_sha256"]) != (first["source"], first["dev"], first["archive_sha256"])
            for p in plans):
        raise SystemExit("раунды K-50 не образуют независимые наборы на одном источнике")
    return plans, [[read_result(p, s) for s in p["scenes"]] for p in plans]


def analyze(args):
    plans, rounds = read_rounds(args.round)
    rows = [r for r, _ in rounds[-1]]
    cumulative = summarize([r for evidence in rounds for r, _ in evidence])
    report = dict(plan=plans[-1]["sha256"], **summarize(rows), rows=rows, cumulative=cumulative)
    report["decision"] = cumulative["decision"]
    path = round_dir(args.round) / "analysis.json"
    pc.save_json(str(path), report)
    counts = Counter(cumulative["counts"])
    n = args.round * PER_GROUP
    print(f"До раунда {args.round} включительно: однонаправленные спасения {counts['directional_rescue']}/{n}, "
          f"спасения обоими знаками {counts['both_rescue']}/{n}, вред штатным успехам {counts['harm']}/{n}. "
          f"Решение {cumulative['decision']}. Отчёт {path}")


def fit_preferences(actor, evidence, *, steps=STEPS):
    wins = [r for r in evidence if classify(r[0]["results"]) == "directional_rescue"]
    harms = [r for r in evidence if classify(r[0]["results"]) == "harm"]
    if not wins:
        raise SystemExit("нет однонаправленных спасений для обучения K-50")
    raw_w, raw_b = actor.out.weight[1:].detach().clone(), actor.out.bias[1:].detach().clone()
    w, b = raw_w.clone().requires_grad_(), raw_b.clone().requires_grad_()
    opt = torch.optim.AdamW((w, b), lr=LR, weight_decay=0)

    def select(examples):
        h = torch.as_tensor(np.stack([a["hidden"][m["r0"]] for m, a in examples]))
        mu = torch.as_tensor(np.asarray([m["mu0"] for m, _ in examples], np.float32))
        return h, mu

    hidden, mu0 = select(wins)
    delta = np.asarray([m["delta"] for m, _ in wins], np.float64)
    sign = np.asarray([1 if m["results"]["PLUS"]["success"] else -1 for m, _ in wins])
    best = torch.as_tensor((mu0.numpy().astype(np.float64) + delta * sign[:, None]).astype(np.float32))
    worst = torch.as_tensor((mu0.numpy().astype(np.float64) - delta * sign[:, None]).astype(np.float32))
    anchors = select(harms) if harms else None
    for _ in range(steps):
        mean = dist.mu_of(torch, F.linear(hidden, w, b))
        gap = ((mean - worst).square() - (mean - best).square()).sum(-1) / (2 * dist.SIGMA ** 2)
        loss = F.softplus(-gap).sum()
        if anchors is not None:
            h, original = anchors
            new = dist.mu_of(torch, F.linear(h, w, b))
            loss = loss + ANCHOR * (new - original).square().sum() / (2 * dist.SIGMA ** 2)
        opt.zero_grad(set_to_none=True)
        (loss / (len(wins) + len(harms))).backward()
        opt.step()
    if not (torch.isfinite(w).all() and torch.isfinite(b).all()):
        raise SystemExit("обновлённая поправка K-50 нечисловая")
    with torch.no_grad():
        actor.out.weight[1:].copy_(w)
        actor.out.bias[1:].copy_(b)
        h = torch.as_tensor(np.stack([a["hidden"] for _, a in evidence]))
        for i, (_, a) in enumerate(evidence):
            actual = actor.out(h[i])[:, 0].numpy()
            if actual.tobytes() != a["raw"][:, 0].tobytes():
                raise SystemExit("K-50 изменил логиты при установке поправки")
    return dict(directional=len(wins), harms=len(harms), steps=steps)


def train(args):
    plans, rounds = read_rounds(args.round)
    first = plans[0]
    evidence = [item for group in rounds for item in group]
    signal = summarize([meta for meta, _ in evidence])
    if signal["decision"] == "replicate":
        raise SystemExit(f"одно однонаправленное спасение: прежде чем закреплять веса, "
                         f"соберите повторный пилот --round {args.round + 1}")
    if not signal["directional_scene_ids"]:
        raise SystemExit("нет однонаправленных спасений для обучения K-50")
    prep = pc.load_prepare()
    if source_ids(prep) != first["source"]:
        raise SystemExit("источник T32_s0 изменился")
    width = evidence[0][0]["width"]
    if any(m["width"] != width for m, _ in evidence):
        raise SystemExit("ширина актора расходится между раундами")
    inp = dict(plans=[p["sha256"] for p in plans], round=args.round, dev=first["dev"],
               rows={str(scene_path(p, s)): kcf.sha256(scene_path(p, s)) for p in plans for s in p["scenes"]},
               cfg=dict(steps=STEPS, lr=LR, anchor=ANCHOR, dev_min_net=first["dev_min_net"]), code=code_shas())
    lock = kcf.Lock(str(OUT / ".train.lock"), "обучение поправки K-50", kcf.Busy)
    try:
        if FIT_REPORT.exists():
            old = pc.load_json(FIT_REPORT)
            if old["input"] != inp or old["checkpoint_sha256"] != kcf.sha256(CHECKPOINT):
                raise SystemExit("актор уже закреплён на другом наборе K-50")
            print(f"{CHECKPOINT}: обучение уже завершено")
            return
        actor = kh.load_actor(torch, prep, "T", common.SEED, width)[0].requires_grad_(False)
        stats = fit_preferences(actor, evidence)
        common.freeze_checkpoint(CHECKPOINT, "K50", first["source"], actor, width, inp)
        pc.save_json(str(FIT_REPORT), dict(input=inp, checkpoint_sha256=kcf.sha256(CHECKPOINT), metrics=stats))
        print(f"{CHECKPOINT}: {stats}")
    finally:
        lock.release()


def dev_outcomes(rows, scenes):
    expected = {s["case_id"]: s["keep"] for s in scenes}
    if (len(rows) != len(expected) or {r["case_id"] for r in rows} != expected.keys()
            or any(r["keep"] is not expected[r["case_id"]] or type(r["success"]) is not bool for r in rows)):
        raise SystemExit("исходы dev K-50 не соответствуют закреплённым физическим сценам")
    gains = sum(not r["keep"] and r["success"] for r in rows)
    losses = sum(r["keep"] and not r["success"] for r in rows)
    return gains, losses


def check_dev_admission(valid, checkpoint_input):
    minimum = checkpoint_input["cfg"]["dev_min_net"]
    gains, losses = dev_outcomes(valid["rows"], checkpoint_input["dev"])
    net = gains - losses
    admitted = net >= minimum
    if (minimum != DEV_MIN_NET or valid.get("dev_min_net") != minimum
            or (valid.get("gains"), valid.get("losses"), valid.get("net")) != (gains, losses, net)
            or valid.get("admitted") is not admitted):
        raise SystemExit("отчёт dev K-50 расходится с закреплённым критерием или исходами сцен")
    if not admitted:
        raise SystemExit(f"K-50 не допущен к Screen: dev W={gains}, L={losses}, требуется W > L")


def dev(args):
    plan = load_plan(1)
    card = Card(args.device)
    try:
        sim, io, base, arm, prep = resources(card, plan)
        saved, actor = common.load_checkpoint(CHECKPOINT, "K50", prep, base)
        if (saved["report"]["dev"] != plan["dev"] or saved["report"]["plans"][0] != plan["sha256"]
                or saved["report"]["cfg"]["dev_min_net"] != plan["dev_min_net"]):
            raise SystemExit("dev-сцены отличаются от закреплённых при обучении")
        rows = []
        for scene in plan["dev"]:
            ref, archive = archive_read(plan["archive"], scene)
            fork, keep, rec = observe(sim, io, arm, scene, ref, archive)
            command, r0, eta = common.changed_command(arm, actor, keep, rec, fixed_route=True)
            control = rollout(sim, io, base, scene, ref, archive, fork, keep)
            verify_keep(control, ref, archive)
            actual, baseline = io.scale(command[None])[0], io.scale(keep[None])[0]
            changed = actual.tobytes() != baseline.tobytes()
            ep = rollout(sim, io, base, scene, ref, archive, fork, command) if changed else control
            k = ep["calls"][0]["k"]
            delta = actual[:k, :6] - baseline[:k, :6]
            row = dict(case_id=scene["case_id"], keep=control["success"], success=ep["success"], r0=r0,
                       mu_new=eta.tolist(), fork_hash=fork, changed=changed,
                       rms=float(np.sqrt(np.mean(np.square(delta, dtype=np.float64)))))
            rows.append(row)
            print(f"{scene['case_id']}: KEEP={int(row['keep'])}, K-50={int(row['success'])}, RMS={row['rms']:.6g}")
    finally:
        card.close()
    gains, losses = dev_outcomes(rows, plan["dev"])
    net = gains - losses
    admitted = net >= plan["dev_min_net"]
    path = OUT / "dev.json"
    pc.save_json(str(path), dict(plan=plan["sha256"], actor_hash=saved["actor_hash"],
                                 rows=rows, gains=gains, losses=losses, net=net,
                                 dev_min_net=plan["dev_min_net"], admitted=admitted))
    status = "допущен к Screen" if admitted else "порог W > L не пройден"
    print(f"W/L {gains}/{losses}, {status}. Сохранён {path}")


def main():
    p = argparse.ArgumentParser(description=__doc__)
    sub = p.add_subparsers(dest="command", required=True)
    for name, handler in (("prepare", prepare), ("collect", collect), ("analyze", analyze),
                          ("train", train), ("dev", dev)):
        cmd = sub.add_parser(name)
        if name != "dev":
            cmd.add_argument("--round", type=positive, default=1)
        if name in {"collect", "dev"}:
            cmd.add_argument("--device", required=True)
        cmd.set_defaults(handler=handler)
    args = p.parse_args()
    args.handler(args)


if __name__ == "__main__":
    main()
