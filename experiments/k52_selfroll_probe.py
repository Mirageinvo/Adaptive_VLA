#!/usr/bin/env python3
"""K-52: четыре продолжения parents_attn24 с тремя изменёнными чанками."""

import argparse
import hashlib
import json
from pathlib import Path
import socket
import time

import numpy as np

import k29_policy as k29
import k31_collect as col
import k32_operator as op
import k36_harness as kh
import k36_protocol as pc
import k37_confirm as kcf
from k39_cache import Replay
from k46_selfroll import OBS, check_commands, save_shard
import k55_baselines as base


PROTOCOL = "k52-parents-selfroll-probe-v1"
DATA, OUT = Path("data/k52/probe_v1"), Path("reports/k52/probe_v1")
PLAN, GENERATOR = OUT / "plan.json", OUT / "generator.json"
PER_GROUP, REPLICAS, INJECTIONS = 8, tuple(range(4)), 3
SCALES, TARGET_RMS = (0.02, 0.05, 0.10), 0.003


def code_shas():
    return base.code_shas() | {name: kcf.sha256(Path(__file__).with_name(name))
                               for name in (Path(__file__).name, "k32_operator.py", "k39_cache.py")}


def key(*values):
    return int.from_bytes(hashlib.sha256("|".join(map(str, (PROTOCOL, *values))).encode()).digest()[:8], "big")


def settings(parent):
    return dict(base=parent["sha256"], n=PER_GROUP, replicas=list(REPLICAS), injections=INJECTIONS,
                scales=list(SCALES), target_rms=TARGET_RMS, scale_q=parent["source"]["t32"]["scale_q"])


def load_plan():
    parent = base.load_plan()
    return base.read_plan(PLAN, PROTOCOL, code_shas(), settings(parent)), parent


def prepare(_args):
    lock = kcf.Lock(str(OUT / ".prepare.lock"), "план K-52", kcf.Busy)
    try:
        if PLAN.exists():
            print(f"{PLAN}: SHA {load_plan()[0]['sha256']}")
            return
        parent = base.load_plan()
        grouped, scenes, counts = {}, [], {}
        for scene in parent["scenes"]:
            if scene["smoke"]:
                continue
            row, original = base.read_result(parent, scene, base.ARMS[0])
            # Используем лимит среды, независимо от будущего исхода эпизода.
            eligible = [int(t) for t in original["elapsed"]
                        if t + INJECTIONS * col.N8 <= col.ENV["max_steps"]]
            label, task = row["summary"]["success"], scene["task"]
            counts[task, label] = counts.get((task, label), 0) + 1
            if eligible:
                tau = min(eligible, key=lambda t: key(scene["case_id"], "tau", t))
                grouped.setdefault((task, label), []).append(dict(scene, tau=tau, keep=label))
        coverage = {}
        for task in base.TASKS:
            coverage[task] = {}
            for keep in (False, True):
                ranked = sorted(grouped.get((task, keep), []), key=lambda s: key(s["case_id"], "scene"))
                selected = ranked[:PER_GROUP]
                for s in selected:
                    s["archive_sha256"] = kcf.sha256(base.result_path(s, base.ARMS[0]))
                scenes.extend(selected)
                coverage[task]["keep" if keep else "fail"] = dict(
                    scanned=counts.get((task, keep), 0), eligible=len(ranked), selected=len(selected))
            print(f"t{task}: {coverage[task]}")
        plan = base.seal(dict(protocol=PROTOCOL, code=code_shas(), **settings(parent),
                              scenes=scenes, coverage=coverage))
        pc.save_json(str(PLAN), plan)
        print(f"{PLAN}: {len(scenes)} развилок, {len(scenes) * len(REPLICAS)} продолжений")
    finally:
        lock.release()


def perturb(codec, weights, bounds, scale, rng):
    if scale == 0:
        return np.array(codec, copy=True), -1, False
    w = np.asarray(weights, np.float64)
    mass = w.sum(axis=0)
    if w.shape != (col.N8, 16) or not np.isfinite(w).all() or np.any(w < 0) or mass.sum() <= 0:
        raise SystemExit("временные веса листьев K-52 повреждены")
    leaf = int(rng.choice(len(mass), p=mass / mass.sum()))
    profile = w[:, leaf] / max(float(w[:, leaf].max()), 1e-12)
    raw = scale * profile[:, None] * rng.standard_normal(6)
    d = np.clip(raw, -op.CLIP, op.CLIP)
    rms = float(np.sqrt(np.mean(d ** 2)))
    d *= min(1.0, op.RMS_CAP / max(rms, 1e-12))
    lower, upper = bounds
    shift = np.clip(codec[:, :6] + 0.5 * (upper - lower) * d, lower, upper)
    result = np.array(codec, copy=True)
    result[:, :6] = shift
    saturated = bool(np.any(np.abs(raw) > op.CLIP) or rms > op.RMS_CAP
                     or np.any((shift == lower) | (shift == upper)))
    return result, leaf, saturated


class BranchArm:
    def __init__(self, arm, scene, replica, scale):
        self.arm, self.scene, self.replica, self.scale = arm, scene, replica, scale

    def begin(self, *args):
        self.arm.begin(*args)

    def executed(self, k):
        self.arm.executed(k)

    def decide(self, batch, po, state, t):
        self.arm.call = self.call
        a, _ = self.arm.decide(batch, po, state, t)
        chosen, leaf, saturated = a, -1, False
        if self.scene["tau"] <= t < self.scene["tau"] + INJECTIONS * col.N8:
            _, _, w = self.arm.features
            rng = np.random.default_rng(key(self.scene["case_id"], self.replica, t))
            chosen, leaf, saturated = perturb(a, w[0, :col.N8].float().cpu().numpy(),
                                              self.arm.bounds, self.scale, rng)
        return chosen, dict(keep=a, leaf=leaf, saturated=saturated)


class RecordedIO:
    def __init__(self, io, target_hash):
        self.io, self.target_hash, self.frames = io, target_hash, []

    def __getattr__(self, key):
        return getattr(self.io, key)

    def prep(self, obs, desc, task):
        if not self.frames and col.obs_hash(obs) != self.target_hash:
            raise col.Mismatch("хеш развилки K-52 отличается от штатного")
        self.frames.append({k: np.array(obs[k][0], copy=True) for k in OBS})
        return self.io.prep(obs, desc, task)


def branch(sim, io, arm, scene, original, replica, scale):
    tau = scene["tau"]
    logged = RecordedIO(io, original["obs_hash"][tau // col.N8])
    policy = BranchArm(arm, scene, replica, scale)
    ep = col.run_episode(sim, logged, policy, scene["task"], scene["pos"], prefix=original["actions"][:tau])
    calls = ep["calls"]
    if (any(ep[k] != scene[k] for k in ("init_hash", "init_hash_full"))
            or calls[0]["tau"] != tau
            or calls[0]["rec"]["keep"].tobytes() != original["a_codec"][tau // col.N8].tobytes()):
        raise col.Mismatch("начало или первая штатная команда K-52 отличается от архива")
    a = dict(actions=ep["actions"], elapsed=np.asarray([c["tau"] for c in calls]),
             k=np.asarray([c["k"] for c in calls]), obs_hash=np.asarray([c["hash"] for c in calls]),
             a_codec=np.stack([c["a_codec"] for c in calls]),
             leaf=np.asarray([c["rec"]["leaf"] for c in calls]),
             saturated=np.asarray([c["rec"]["saturated"] for c in calls]))
    a.update({k: np.stack([o[k] for o in logged.frames]) for k in OBS})
    d = []
    for c, keep in zip(calls[:INJECTIONS], io.scale(np.stack([c["rec"]["keep"] for c in calls[:INJECTIONS]]))):
        t, n = c["tau"], c["k"]
        if c["a_codec"][:, 6].tobytes() != c["rec"]["keep"][:, 6].tobytes():
            raise col.Mismatch("вмешательство K-52 изменило схват")
        d.append(ep["actions"][t:t + n, :6] - keep[:n, :6])
    rms = float(np.sqrt(np.square(np.concatenate(d), dtype=np.float64).mean()))
    return ep, a, rms


def generator(plan):
    return base.read_plan(GENERATOR, PROTOCOL, code_shas(), dict(plan=plan["sha256"]))


def calibration(sim, io, arm, scenes, scales=SCALES):
    """Фактически исполняет один чанк; исходы не участвуют в выборе масштаба."""
    start = time.monotonic()
    candidates = []
    for scale in scales:
        rms, duplicates, capped = [], 0, 0
        checks = {}
        for scene in scenes:
            trials = []
            desc = io.task_desc(scene["task"])
            for replica in REPLICAS:
                rp = Replay(sim, io, scene["task"], scene["pos"])
                if (rp.ih[0][0], rp.ih[1][0]) != (scene["init_hash"], scene["init_hash_full"]):
                    raise col.Mismatch("начальное наблюдение калибровки K-52 отличается от банка")
                arm.begin(scene["task"], scene["pos"])
                policy = BranchArm(arm, dict(scene, tau=0), replica, scale)
                policy.call = 0
                codec, rec = policy.decide(*io.prep(rp.obs, desc, scene["task"]), 0)
                actual, keep = io.scale(np.stack((codec, rec["keep"])))
                k = 0
                for a in actual:
                    if rp.done_step >= 0:
                        break
                    rp.step(a)
                    k += 1
                if not k:
                    raise col.Mismatch("калибровка K-52 не исполнила ни одной команды")
                a, baseline = actual[:k, :6], keep[:k, :6]
                trials.append((replica, a, baseline))
                rms.append(float(np.sqrt(np.square(a - baseline, dtype=np.float64).mean())))
                capped += int(rec["saturated"])
            prefix = min(len(a) for _, a, _ in trials)
            keep_prefixes = {baseline[:prefix].tobytes() for _, _, baseline in trials}
            if len(keep_prefixes) != 1:
                raise col.Mismatch("калибровка K-52 получила разные штатные команды из одной сцены")
            unique = len({a[:prefix].tobytes() for _, a, _ in trials})
            changed = [r for r, a, baseline in trials if np.any(a[:prefix] != baseline[:prefix])]
            checks[scene["case_id"]] = dict(steps_compared=prefix, unique_commands=unique, changed_replicas=changed)
            duplicates += len(trials) - unique
        eligible = bool(checks) and all(x["unique_commands"] >= 2 and x["changed_replicas"] for x in checks.values())
        candidates.append(dict(scale=scale, rms=float(np.median(rms)), rms_max=float(max(rms, default=0)),
                               duplicates=duplicates, saturated=capped, eligible=eligible, per_scene=checks))
    print(f"Калибровка {time.monotonic() - start:.1f} с: {candidates}")
    admissible = [r for r in candidates if r["eligible"] and np.isfinite(r["rms_max"]) and r["rms_max"] > 0]
    if not admissible:
        raise SystemExit("K-52: на каждой dev-сцене нужны изменения руки и хотя бы две разные команды")
    selected = min(admissible, key=lambda r: (r["duplicates"], abs(r["rms"] - TARGET_RMS), r["saturated"]))
    return selected, candidates


def admit_path(card):
    return OUT / "smoke" / f"{socket.gethostname()}__{card.g['uuid']}.json"


def smoke(args):
    plan, parent = load_plan()
    lock = kcf.Lock(str(OUT / ".smoke.lock"), "допуск K-52", kcf.Busy)
    try:
        card = base.open_card(args.device)
        try:
            path = admit_path(card)
            pc.save_json(str(path), dict(plan=plan["sha256"], admitted=False))
            sim = card.sim(base.SPACE, base.BANK)
            io, arm = base.parents_source(card, parent, capture=True)
            dev = [s for s in parent["scenes"] if s["smoke"]]
            if not GENERATOR.exists():
                selected, probes = calibration(sim, io, arm, dev)
                pc.save_json(str(GENERATOR), base.seal(dict(protocol=PROTOCOL, plan=plan["sha256"],
                                                          code=code_shas(), selected=selected, probes=probes)))
                gen = generator(plan)
            else:
                gen = generator(plan)
                selected, _ = calibration(sim, io, arm, dev, scales=(gen["selected"]["scale"],))
            scale = selected["scale"]
            costs, sizes = [], []
            for s in dev:
                ep, original = base.run(sim, io, arm, s)
                scene = dict(s, tau=0)
                repeat, _, _ = branch(sim, io, arm, scene, original, 0, 0.0)
                base.check_same(ep, repeat)
                replica = selected["per_scene"][s["case_id"]]["changed_replicas"][0]
                br, a, r = branch(sim, io, arm, scene, original, replica, scale)
                if not np.isfinite(r) or r <= 0:
                    raise col.Mismatch("в полном smoke K-52 не изменились исполненные команды руки")
                costs.append(br["seconds"])
                sizes.append(sum(x.nbytes for x in a.values()))
                print(f"{s['case_id']}: ноль побитово, RMS {r:.6g}, {br['seconds']:.1f} с, "
                      f"{sizes[-1]} байт до сжатия")
            pc.save_json(str(path), dict(plan=plan["sha256"], generator=gen["sha256"], admitted=True,
                                        calibration=selected, env=card.kcf.env_versions()))
            n = len(plan["scenes"]) * len(REPLICAS)
            print(f"Допуск {path}, масштаб {scale}. Оценка {np.mean(costs) * n / 3600:.2f} GPU-ч, "
                  f"{np.mean(sizes) * n / 2**30:.2f} ГиБ до сжатия")
        finally:
            card.close()
    finally:
        lock.release()


def path_of(scene, replica):
    return DATA / scene["case_id"] / f"r{replica}.npz"


def read_original(parent, scene):
    if kcf.sha256(base.result_path(scene, base.ARMS[0])) != scene["archive_sha256"]:
        raise SystemExit(f"{scene['case_id']}: штатная раскатка изменилась")
    _, original = base.read_result(parent, scene, base.ARMS[0])
    return original


def read_result(plan, gen, scene, replica, original):
    path = path_of(scene, replica)
    with np.load(path, allow_pickle=False) as z:
        row = json.loads(str(z["meta"]))
        a = {k: z[k] for k in ("actions", "a_codec", "elapsed", "k", "obs_hash", "leaf", "saturated", *OBS)}
    s, tau = row["summary"], scene["tau"]
    n = len(a["k"])
    if (row["plan"] != plan["sha256"] or row["generator"] != gen["sha256"] or row["case_id"] != scene["case_id"]
            or row["replica"] != replica or row["tau"] != tau
            or kh.summary_problems(dict(phys=s["physical"]), s, len(a["actions"]))
            or any(s[k] != scene[k] for k in ("init_hash", "init_hash_full"))
            or col.actions_sha(a["actions"]) != s["actions_sha1"]
            or col.actions_sha(a["actions"][tau:]) != row["suffix_sha1"]
            or col.actions_sha(a["actions"][tau:tau + INJECTIONS * col.N8]) != row["intervention_sha1"]
            or not n or a["a_codec"].shape != (n, col.N8, 7)
            or not np.array_equal(a["elapsed"], tau + np.arange(n) * col.N8)
            or not np.array_equal(a["k"], np.minimum(col.N8, s["steps"] - a["elapsed"]))
            or any(len(a[k]) != n for k in ("obs_hash", "leaf", "saturated", *OBS))
            or a["actions"][:tau].tobytes() != original["actions"][:tau].tobytes()
            or a["obs_hash"][0] != original["obs_hash"][tau // col.N8]
            or any(col.obs_hash({k: a[k][i:i+1] for k in OBS}) != h for i, h in enumerate(a["obs_hash"]))):
        raise SystemExit(f"{path}: повреждена запись реплики K-52")
    q = np.asarray(plan["scale_q"])
    check_commands(a, lambda x: k29.scale_exec(x, q), tau, s["steps"])
    return row


def collect(args):
    plan, parent = load_plan()
    gen = generator(plan)
    scenes = [s for s in plan["scenes"] if s["task"] in args.tasks]
    lock = kcf.Lock(str(DATA / ".collect.lock"), "сбор K-52", kcf.Busy)
    try:
        card = base.open_card(args.device)
        try:
            permit = pc.load_json(admit_path(card))
            if (not permit.get("admitted") or permit["plan"] != plan["sha256"]
                    or permit["generator"] != gen["sha256"] or permit["env"] != card.kcf.env_versions()):
                raise SystemExit("нужен успешный smoke K-52 на этой карте")
            sim = card.sim(base.SPACE, base.BANK)
            io, arm = base.parents_source(card, parent, capture=True)
            for scene in scenes:
                original = read_original(parent, scene)
                for replica in REPLICAS:
                    path = path_of(scene, replica)
                    if path.exists():
                        row = read_result(plan, gen, scene, replica, original)
                    else:
                        ep, a, r = branch(sim, io, arm, scene, original, replica, gen["selected"]["scale"])
                        row = dict(plan=plan["sha256"], generator=gen["sha256"], case_id=scene["case_id"],
                                   tau=scene["tau"], replica=replica, summary={k: ep[k] for k in kh.SUMMARY},
                                   seconds=ep["seconds"], rms=r, saturated=int(a["saturated"].sum()),
                                   gpu_uuid=card.g["uuid"], suffix_sha1=col.actions_sha(a["actions"][scene["tau"]:]),
                                   intervention_sha1=col.actions_sha(
                                       a["actions"][scene["tau"]:scene["tau"] + INJECTIONS * col.N8]))
                        save_shard(path, row, a)
                    print(f"{scene['case_id']} r{replica}: успех {int(row['summary']['success'])}, "
                          f"RMS {row['rms']:.6g}", flush=True)
        finally:
            card.close()
    finally:
        lock.release()


def analyze(_args):
    plan, parent = load_plan()
    gen = generator(plan)
    rows = []
    for s in plan["scenes"]:
        if all(path_of(s, r).exists() for r in REPLICAS):
            original = read_original(parent, s)
            rows.append(dict(s, replicas=[read_result(plan, gen, s, r, original) for r in REPLICAS]))
    print(f"Готово сцен со всеми репликами {len(rows)}/{len(plan['scenes'])}")
    if len(rows) != len(plan["scenes"]):
        raise SystemExit("анализ K-52 ждёт все закреплённые реплики")
    detailed = {}
    for t in base.TASKS:
        detailed[t] = {}
        for keep in (False, True):
            scenes = [s for s in rows if s["task"] == t and s["keep"] is keep]
            hist = [0] * (len(REPLICAS) + 1)
            for s in scenes:
                hist[sum(r["summary"]["success"] for r in s["replicas"])] += 1
            replicas = [r for s in scenes for r in s["replicas"]]
            changed = sum(hist[:-1]) if keep else sum(hist[1:])
            seconds = sum(r["seconds"] for r in replicas)
            detail = dict(scenes=len(scenes), histogram=hist, changed=changed,
                          rms_median=float(np.median([r["rms"] for r in replicas])) if replicas else None,
                          unique_suffixes=sum(len({r["suffix_sha1"] for r in s["replicas"]}) for s in scenes),
                          unique_interventions=sum(len({r["intervention_sha1"] for r in s["replicas"]})
                                                   for s in scenes),
                          capped_chunks=sum(r["saturated"] for r in replicas), gpu_hours=seconds / 3600,
                          hours_per_rescued_scene=seconds / 3600 / changed if changed and not keep else None)
            detailed[t]["keep" if keep else "fail"] = detail
        print(f"t{t}: {detailed[t]}")
    path = OUT / "analysis.json"
    doc = dict(plan=plan["sha256"], generator=gen["sha256"], per_task=detailed, rows=rows)
    pc.save_json(str(path), doc)
    print(f"Спасено разных сцен {sum(r['fail']['changed'] for r in detailed.values())}. Отчёт {path}")


def main():
    p = argparse.ArgumentParser(description=__doc__)
    sub = p.add_subparsers(dest="command", required=True)
    for name, handler in (("prepare", prepare), ("smoke", smoke), ("collect", collect), ("analyze", analyze)):
        cmd = sub.add_parser(name)
        if name in ("smoke", "collect"):
            cmd.add_argument("--device", required=True)
        if name == "collect":
            cmd.add_argument("--tasks", type=int, nargs="+", choices=base.TASKS, default=base.TASKS)
        cmd.set_defaults(handler=handler)
    args = p.parse_args()
    args.handler(args)


if __name__ == "__main__":
    main()
