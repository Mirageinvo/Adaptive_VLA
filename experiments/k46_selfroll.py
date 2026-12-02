#!/usr/bin/env python3
"""K-46 v1: стохастические продолжения замороженного T32_s0 на t8.

prepare → smoke --device D → collect --part K --device D → analyze.
В NPZ observation[t] восстанавливается из state и двух RGB-массивов с
сохранением оси B=1. Чанки начинаются в elapsed[t], исполнены первые k[t]
элементов a_codec[t] после io.scale. actions включает архивный префикс.
"""

import argparse
from collections import Counter
from collections.abc import Mapping
import hashlib
from itertools import combinations
import json
import os
from pathlib import Path
import socket
import time

import numpy as np

from k29_policy import scale_exec
import k31_collect as col
import k32_dist as dist
from k32_operator import DIM
import k32_policy as policy
import k36_harness as kh
import k36_protocol as pc
import k37_confirm as kcf
from k40b_eval_base import Card
from k39_failure_probe import reference


EXP = "k46-selfroll-v1"
TASK, SEED, SPACE = 8, 0, 46
BUDGET, PER_GROUP, N_REPLICA = 128, 16, 4
ARCHIVE = Path("reports/k37c/runs/c2")
AUDIT = Path("reports/k43/handoff/v1/audit.json")
OUT = Path("reports/k46/selfroll/v1")
DATA = Path("data/k46/selfroll/v1")
OBS = ("state", "agentview_image", "robot0_eye_in_hand_image")
CODE = ("k46_selfroll.py", "k31_collect.py", "k31_harness.py", "k32_policy.py",
        "k32_dist.py", "k32_operator.py", "k31_readout.py", "k29_policy.py",
        "k36_harness.py", "k39_failure_probe.py", "k40b_eval_base.py")


def rng_episode(case_id, replica):
    key = f"{EXP}|rng|{TASK}|{case_id}|{replica}"
    return int.from_bytes(hashlib.sha256(key.encode()).digest()[:8], "big")


def select_scenes(audit, jobs):
    indexed = {j["want"]["eid"]: j for j in jobs}
    rows = {r["eid"]: r for r in audit["rows"]}
    if (audit.get("partial") is not False or audit["cfg"]["budget"] != BUDGET
            or len(rows) != len(audit["rows"]) or rows.keys() != indexed.keys()):
        raise SystemExit("нужен полный аудит K-43 с бюджетом 128 для этого архива")
    groups = {False: [], True: []}
    for eid, row in rows.items():
        j = indexed[eid]
        w = j["want"]
        if (row["case_id"], row["seed"], row["success"]) != (w["case_id"], w["seed"], j["success"]):
            raise SystemExit(f"{eid}: аудит и архив расходятся")
        tau = row["handoff"]["tau"]
        if w["seed"] != SEED or tau is None:
            continue
        if (w["task"] != TASK or not isinstance(tau, int) or not 0 < tau < row["steps"]
                or tau % col.N8 or col.ENV["max_steps"] - tau < BUDGET):
            raise SystemExit(f"{eid}: некорректная развилка tau={tau}")
        case = w["case_id"]
        groups[row["success"]].append(dict(
            eid=eid, case_id=case, reset_id=w["reset_id"], tau=tau, task=TASK,
            keep=row["success"], keep_steps=row["steps"], npz_sha1=j["npz_sha1"],
            archive_part=j["part"], want=w,
            rng=[rng_episode(case, r) for r in range(N_REPLICA)]))
    summary = audit["summary"][str(SEED)]
    if (len(groups[False]), len(groups[True])) != (summary["F_e"], summary["S_e"]):
        raise SystemExit("число подходящих сцен расходится со сводкой аудита")
    pilot, smoke = [], []
    for keep, group in groups.items():
        group.sort(key=lambda s: hashlib.sha256(
            f"{EXP}|{TASK}|{s['case_id']}".encode()).hexdigest())
        if len(group) < PER_GROUP + 1:
            raise SystemExit(f"KEEP={int(keep)}: нужно {PER_GROUP + 1} физических сцен")
        pilot.extend(dict(s, part=i % 2) for i, s in enumerate(group[:PER_GROUP]))
        smoke.append(group[PER_GROUP])
    scenes = pilot + smoke
    if len({s["case_id"] for s in scenes}) != len(scenes) or len(
            {key for s in scenes for key in s["rng"]}) != len(scenes) * N_REPLICA:
        raise SystemExit("пересечение физических сцен или RNG-ключей")
    return pilot, smoke, dict(fail=len(groups[False]), success=len(groups[True]), n=summary["N"])


def read_reference(archive, scene):
    rec, z = reference(Path(archive), scene["archive_part"], scene["want"])
    summary = rec["summary"]
    if (rec["npz_sha1"] != scene["npz_sha1"] or summary["success"] != scene["keep"]
            or summary["steps"] != scene["keep_steps"]
            or np.count_nonzero(z["j_elapsed"] == scene["tau"]) != 1):
        raise SystemExit(f"{scene['eid']}: архив не соответствует развилке")
    return summary, z["actions"]


def plan_path():
    return OUT / "plan.json"


def code_shas():
    directory = Path(__file__).parent
    return {f: kcf.sha256(directory / f) for f in CODE}


def prepare(args):
    from k42_audit import archive_jobs

    audit = pc.load_json(args.audit)
    archived, k36 = kcf.load_plan(str(args.archive))
    pilot, smoke, availability = select_scenes(audit, archive_jobs(args.archive))
    for scene in pilot + smoke:
        summary, _ = read_reference(args.archive, scene)
        scene["keep_actions_sha1"] = summary["actions_sha1"]
    plan = dict(protocol=EXP, task=TASK, seed=SEED, archive=str(args.archive),
                archive_sha256=archived["sha256"], audit=str(args.audit),
                audit_sha256=kcf.sha256(args.audit), k36_prepare_sha1=k36["sha1"],
                actor_hash=k36["k32"]["seeds"][str(SEED)]["T"]["actor_hash"],
                source_weights_hash=k36["k32"]["seeds"][str(SEED)]["source"]["weights_hash"],
                scale_q=k36["k32_plan"]["scale_q"],
                budget=BUDGET, environment=col.ENV, sampler=dist.CONFIG, rng_space=SPACE,
                replicas=list(range(N_REPLICA)), availability=availability, pilot=pilot,
                smoke=smoke, code=code_shas())
    plan["sha256"] = kcf.canon_sha(plan)
    if plan_path().exists():
        if load_plan() != plan:
            raise SystemExit("план K-46 уже закреплён с другими данными")
    else:
        pc.save_json(str(plan_path()), plan)
    print(f"{plan_path()} SHA {plan['sha256']}")
    for label, keep in (("провалы", False), ("успехи", True)):
        tau = [s["tau"] for s in pilot if s["keep"] == keep]
        print(f"{label}: доступно {availability['success' if keep else 'fail']}, "
              f"отобрано {len(tau)}, tau min/median/max {min(tau)}/{np.median(tau):g}/{max(tau)}")
    tau = [s["tau"] for s in pilot]
    print(f"Все 32 сцены: tau min/median/max {min(tau)}/{np.median(tau):g}/{max(tau)}")
    print(f"smoke {[s['case_id'] for s in smoke]}, "
          f"части {[sum(s['part'] == p for s in pilot) for p in (0, 1)]}, "
          f"реплик {len(pilot) * N_REPLICA}")


def load_plan():
    plan = pc.load_json(plan_path())
    if (plan.get("protocol") != EXP
            or kcf.canon_sha({k: v for k, v in plan.items() if k != "sha256"}) != plan["sha256"]):
        raise SystemExit("план K-46 повреждён или принадлежит другому протоколу")
    if plan["code"] != code_shas():
        raise SystemExit("код K-46 отличается от закреплённого")
    return plan


def load_inputs(plan):
    c2, k36 = kcf.load_plan(plan["archive"])
    if (kcf.sha256(plan["audit"]) != plan["audit_sha256"]
            or c2["sha256"] != plan["archive_sha256"] or k36["sha1"] != plan["k36_prepare_sha1"]
            or k36["k32_plan"]["scale_q"] != plan["scale_q"]
            or dist.SIGMA != 0.5 or plan["environment"] != col.ENV):
        raise SystemExit("аудит, архив, масштабирование, окружение или sigma отличаются от плана")
    return k36


def input_hash(batch, po, state8):
    h = hashlib.sha256()

    def update(value):
        if isinstance(value, Mapping):
            for key, child in sorted(value.items()):
                h.update(key.encode())
                update(child)
        elif isinstance(value, (tuple, list)):
            for child in value:
                update(child)
        elif hasattr(value, "detach") or isinstance(value, np.ndarray):
            x = np.ascontiguousarray(value.detach().cpu().numpy()
                                     if hasattr(value, "detach") else value)
            h.update(str((x.shape, x.dtype)).encode())
            h.update(x.tobytes())
        else:
            h.update(repr(value).encode())

    update((batch, po, state8))
    return h.hexdigest()


class RecordingIO:
    def __init__(self, io, fork_hash=None, record=False, fingerprint=False):
        self.io, self.expected = io, fork_hash
        self.record, self.fingerprint = record, fingerprint
        self.first_hash = None
        self.frames, self.inputs = [], []

    def __getattr__(self, attr):
        return getattr(self.io, attr)

    def prep(self, obs, desc, task):
        if self.first_hash is None:
            self.first_hash = col.obs_hash(obs)
            if self.expected is not None and self.first_hash != self.expected:
                raise col.Mismatch("хеш развилки ≠ проверенному детерминированному повтору")
        if self.record:
            self.frames.append({k: np.array(obs[k][0], copy=True) for k in OBS})
        batch, po, state8 = self.io.prep(obs, desc, task)
        if self.fingerprint:
            self.inputs.append(input_hash(batch, po, state8))
        return batch, po, state8


class CheckedStart:
    """Сверяет состояние после штатного ожидания до первого шага префикса."""

    def __init__(self, sim, summary):
        self.sim, self.summary = sim, summary

    def reset(self, task, starts):
        self.steps = 0
        return self.sim.reset(task, starts)

    def step(self, action):
        result = self.sim.step(action)
        self.steps += 1
        if self.steps == col.ENV["waiting_steps"]:
            from k18_collector import init_hashes

            narrow, full = init_hashes(result[0], 1)
            if (narrow[0], full[0]) != (self.summary["init_hash"], self.summary["init_hash_full"]):
                raise col.Mismatch("начальное наблюдение после ожидания ≠ архиву")
        return result


def execute(sim, io, arm, scene, archive_summary, actions, replica=None, fork_hash=None,
            fingerprint=False):
    tau = scene["tau"]
    arm.stochastic = replica is not None
    arm.space = SPACE
    arm.episode = scene["rng"][replica] if replica is not None else kh.episode_number(scene["eid"])
    rio = RecordingIO(io, fork_hash, record=replica is not None, fingerprint=fingerprint)
    ep = col.run_episode(CheckedStart(sim, archive_summary), rio, arm, TASK,
                         scene["reset_id"], prefix=actions[:tau])
    calls = ep["calls"]
    if (not calls or calls[0]["tau"] != tau or calls[0]["hash"] != rio.first_hash
            or any(ep[key] != archive_summary[key] for key in ("init_hash", "init_hash_full"))
            or ep["actions"][:tau].tobytes() != actions[:tau].tobytes()):
        raise col.Mismatch(f"{scene['eid']}: начальное состояние, префикс или развилка ≠ архиву")
    return ep, rio


def deterministic_fork(sim, io, arm, scene, summary, actions):
    ep, rio = execute(sim, io, arm, scene, summary, actions)
    if (ep["actions"].tobytes() != actions.tobytes()
            or any(ep[key] != summary[key] for key in kh.SUMMARY)):
        raise col.Mismatch(f"{scene['eid']}: детерминированный T32 ≠ архиву")
    return rio.first_hash, ep["seconds"]


def replica_data(sim, io, arm, scene, archive_summary, actions, replica, fork_hash, smoke=False):
    ep, rio = execute(sim, io, arm, scene, archive_summary, actions, replica, fork_hash, smoke)
    calls = ep["calls"]
    records = [c["rec"] for c in calls]
    if len(calls) != len(rio.frames):
        raise SystemExit("число сохранённых входов ≠ числу чанков")
    for c, rec in zip(calls, records):
        absolute = c["tau"] // col.N8 + 1
        key = scene["rng"][replica]
        r, eta, _ = dist.sample(rec["logits"], rec["mu"], *policy.gens(SPACE, SEED, key, absolute))
        if (c["forced"] or rec["call"] != absolute or rec["episode"] != key
                or rec["elapsed"] != c["tau"] or r != rec["r"] or not np.array_equal(eta, rec["eta"])):
            raise SystemExit(f"{scene['eid']} r{replica}: неверный поток на шаге {c['tau']}")
    array = {key: np.stack([o[key] for o in rio.frames]) for key in OBS}
    array.update(actions=ep["actions"], elapsed=np.array([c["tau"] for c in calls]),
                 k=np.array([c["k"] for c in calls]), obs_hash=np.array([c["hash"] for c in calls]),
                 a_codec=np.stack([c["a_codec"] for c in calls]),
                 r=np.array([rec["r"] for rec in records]),
                 mu_r=np.stack([rec["mu"][rec["r"]] for rec in records]),
                 eta=np.stack([rec["eta"] for rec in records]))
    if smoke:
        array["input_hash"] = np.asarray(rio.inputs)
    check_commands(array, io.scale, scene["tau"], ep["steps"])
    meta = dict(summary={k: ep[k] for k in kh.SUMMARY}, seconds=ep["seconds"],
                eid=scene["eid"], case_id=scene["case_id"], keep=scene["keep"],
                task=TASK, tau=scene["tau"], replica=replica, rng_episode=scene["rng"][replica],
                fork_hash=fork_hash, chunks=len(calls),
                suffix_sha1=col.actions_sha(ep["actions"][scene["tau"]:]))
    return meta, array


def check_commands(array, scale, tau, steps):
    start = tau
    scaled = scale(array["a_codec"])
    for t, k, cmd in zip(array["elapsed"], array["k"], scaled):
        if (t != start or not 1 <= k <= col.N8
                or cmd[:k].tobytes() != array["actions"][t:t + k].tobytes()):
            raise SystemExit(f"масштабированные команды на шаге {t} ≠ исполненным")
        start += int(k)
    if start != steps:
        raise SystemExit("чанки не покрывают исполненный суффикс")


def save_shard(path, meta, arrays):
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp")
    with tmp.open("wb") as fh:
        np.savez_compressed(fh, meta=np.array(json.dumps(meta, ensure_ascii=False)), **arrays)
    tmp.replace(path)


def read_shard(path, plan, scene, replica, fork, load_inputs=False):
    """Проверяет шард пилота или smoke и при load_inputs возвращает массивы."""
    shapes = dict(elapsed=(), k=(), obs_hash=(), r=(), mu_r=(DIM["T"],),
                  eta=(DIM["T"],), a_codec=(col.N8, 7))
    with np.load(path, allow_pickle=False) as data:
        required = ("meta", *OBS, "actions", *shapes)
        if any(k not in data.files for k in required):
            raise SystemExit(f"{path}: неполный шард")
        meta = json.loads(str(data["meta"]))
        expected = dict(plan=plan["sha256"], eid=scene["eid"], case_id=scene["case_id"],
                        tau=scene["tau"], task=TASK, keep=scene["keep"], replica=replica,
                        rng_episode=scene["rng"][replica], fork_hash=fork["hash"])
        if any(meta.get(k) != v for k, v in expected.items()):
            raise SystemExit(f"{path}: шард относится к другой сцене, развилке или RNG")
        arrays = {key: data[key] for key in required if key != "meta"}
        if "input_hash" in data.files:
            arrays["input_hash"] = data["input_hash"]
    s = meta["summary"]
    actions, elapsed, ks = (arrays[key] for key in ("actions", "elapsed", "k"))
    n = meta["chunks"]
    if "input_hash" in arrays:
        shapes["input_hash"] = ()
    for key, shape in shapes.items():
        if arrays[key].shape != (n, *shape):
            raise SystemExit(f"{path}: неверная форма {key} {arrays[key].shape} для {n} чанков")
    for key, ndim in zip(OBS, (2, 4, 4)):
        if arrays[key].ndim != ndim or arrays[key].shape[0] != n:
            raise SystemExit(f"{path}: неверная форма {key} {arrays[key].shape} для {n} чанков")
    if (actions.dtype != np.float32 or actions.shape != (s["steps"], 7)
            or arrays["a_codec"].dtype != np.float32
            or kh.summary_problems({"phys": s["physical"]}, s, len(actions))
            or any(s[key] != fork[key] for key in ("init_hash", "init_hash_full"))
            or col.actions_sha(actions) != s["actions_sha1"]
            or col.actions_sha(actions[scene["tau"]:]) != meta["suffix_sha1"]
            or col.actions_sha(actions[:scene["tau"]]) != fork["prefix_sha1"]
            or n <= 0 or not np.issubdtype(ks.dtype, np.integer)
            or not np.issubdtype(elapsed.dtype, np.integer)
            or (ks < 1).any() or (ks > col.N8).any() or elapsed[0] != scene["tau"]
            or not np.array_equal(elapsed[1:], elapsed[:-1] + ks[:-1])
            or int(elapsed[-1] + ks[-1]) != s["steps"]
            or arrays["obs_hash"][0] != fork["hash"]):
        raise SystemExit(f"{path}: сводка, действия или границы чанков ≠ записи")
    for i, t in enumerate(elapsed):
        obs = {key: arrays[key][i:i + 1] for key in OBS}
        if col.obs_hash(obs) != arrays["obs_hash"][i]:
            raise SystemExit(f"{path}: хеш наблюдения на шаге {t} ≠ записи")
    q = np.asarray(plan["scale_q"], np.float64)
    try:
        check_commands(arrays, lambda a: scale_exec(a, q), scene["tau"], s["steps"])
    except SystemExit as exc:
        raise SystemExit(f"{path}: {exc}") from None
    return meta, arrays if load_inputs else None


def fork_file(scene_dir):
    return scene_dir / "fork.json"


def fork_record(plan, scene, archive_summary, actions, fork_hash, seconds):
    return dict(plan=plan["sha256"], eid=scene["eid"], tau=scene["tau"],
                npz_sha1=scene["npz_sha1"], keep_actions_sha1=archive_summary["actions_sha1"],
                hash=fork_hash, origin="deterministic_t32_exact_suffix",
                init_hash=archive_summary["init_hash"],
                init_hash_full=archive_summary["init_hash_full"],
                prefix_sha1=col.actions_sha(actions[:scene["tau"]]),
                physical=archive_summary["physical"], seconds=seconds)


def load_fork(plan, scene, path):
    f = pc.load_json(path)
    if (f.get("plan") != plan["sha256"] or f.get("eid") != scene["eid"]
            or f.get("tau") != scene["tau"] or f.get("npz_sha1") != scene["npz_sha1"]
            or f.get("keep_actions_sha1") != scene["keep_actions_sha1"]
            or f.get("origin") != "deterministic_t32_exact_suffix"
            or not isinstance(f.get("hash"), str) or len(f["hash"]) != 40):
        raise SystemExit(f"{path}: чужой или повреждённый эталон развилки")
    return f


def open_sim(card, k36):
    import k37_bank as c2bank

    card.kcf.check_gpu(card.idx, card.kcf.RES["min_free_gb"])
    card.kcf.bind_device(card.torch, card.idx, card.g)
    sim = card.sim(c2bank.SPACE, c2bank.BANK_DIR)
    source, arm = card.source(k36, SEED)
    io = source["io"]
    if not np.array_equal(io.inp.max_act_q, k36["k32_plan"]["scale_q"]):
        raise SystemExit("масштаб io ≠ scale_q плана K-32")
    return sim, io, arm


def admission_path(card):
    return OUT / "smoke" / f"{socket.gethostname()}__{card.g['uuid']}.json"


def check_training_inputs(io, scene, arrays, keep_actions):
    if "input_hash" not in arrays:
        raise SystemExit(f"{scene['eid']}: в шарде smoke отсутствует input_hash")
    actual = arrays["actions"]
    compared = min(len(actual), len(keep_actions))
    changed = np.flatnonzero(np.any(actual[:compared] != keep_actions[:compared], axis=1))
    after = [] if not len(changed) else np.flatnonzero(arrays["elapsed"] > changed[0]).tolist()
    indices = sorted({0, after[0] if after else len(arrays["elapsed"]) - 1})
    for i in indices:
        obs = {k: arrays[k][i:i + 1] for k in OBS}
        batch, po, state8 = io.prep(obs, io.task_desc(TASK), TASK)
        if input_hash(batch, po, state8) != arrays["input_hash"][i]:
            raise SystemExit(f"{scene['eid']}: вход модели после чтения шарда отличается")
    return [int(arrays["elapsed"][i]) for i in indices], bool(after)


def smoke(args):
    plan = load_plan()
    card = Card(args.device)
    try:
        path = admission_path(card)
        admission = dict(plan=plan["sha256"], host=socket.gethostname(), device_uuid=card.g["uuid"])
        pc.save_json(str(path), dict(admission, admitted=False))
        k36 = load_inputs(plan)
        startup = time.perf_counter()
        sim, io, arm = open_sim(card, k36)
        startup = time.perf_counter() - startup
        rows = []
        largest_raw_chunk = 0
        for scene in plan["smoke"]:
            summary, actions = read_reference(plan["archive"], scene)
            obs_hash, seconds = deterministic_fork(sim, io, arm, scene, summary, actions)
            fork = fork_record(plan, scene, summary, actions, obs_hash, seconds)
            scene_dir = DATA / "smoke" / path.stem / scene["case_id"]
            pc.save_json(str(fork_file(scene_dir)), fork)
            trials, after_any, timings = [], False, []
            arrays0, meta0 = None, None
            for replica, name in ((0, "r0"), (0, "r0-repeat"), (1, "r1")):
                start = time.perf_counter()
                meta, arrays = replica_data(sim, io, arm, scene, summary, actions, replica,
                                            obs_hash, smoke=True)
                meta["plan"] = plan["sha256"]
                dst = scene_dir / f"{name}.npz"
                save_shard(dst, meta, arrays)
                timings.append(time.perf_counter() - start)
                saved_meta, saved = read_shard(dst, plan, scene, replica, fork, load_inputs=True)
                tested, after = check_training_inputs(io, scene, saved, actions)
                after_any |= after
                largest_raw_chunk = max(largest_raw_chunk,
                                        sum(saved[k][0].nbytes for k in OBS))
                if name == "r0":
                    arrays0, meta0 = saved, saved_meta
                elif name == "r0-repeat":
                    if (saved_meta["summary"] != meta0["summary"]
                            or any(saved[k].tobytes() != arrays0[k].tobytes() for k in arrays0)):
                        raise SystemExit(f"{scene['case_id']}: одна реплика не воспроизводится")
                elif saved_meta["suffix_sha1"] == meta0["suffix_sha1"]:
                    raise SystemExit(f"{scene['case_id']}: две реплики исполнили одинаковые команды")
                trials.append(dict(name=name, replica=replica, success=saved_meta["summary"]["success"],
                                   rng_episode=saved_meta["rng_episode"], bytes=dst.stat().st_size,
                                   tested_elapsed=tested, after_divergence=after))
            rows.append(dict(case_id=scene["case_id"], keep=scene["keep"], fork_hash=obs_hash,
                             deterministic_seconds=seconds, trials=trials,
                             typical_replica_seconds=(timings[0] + timings[2]) / 2,
                             typical_replica_bytes=(trials[0]["bytes"] + trials[2]["bytes"]) // 2,
                             checked_after_divergence=after_any))
            print(f"{scene['case_id']} KEEP={int(scene['keep'])}: детерминированный контроль "
                  f"побитовый, r0 воспроизведена, r1 исполнила другие команды, "
                  f"входы {[(t['name'], t['tested_elapsed']) for t in trials]}, "
                  f"шард {rows[-1]['typical_replica_bytes'] / 2**20:.1f} МиБ, "
                  f"реплика {rows[-1]['typical_replica_seconds']:.1f} с", flush=True)
        if not any(r["checked_after_divergence"] for r in rows):
            raise SystemExit("не удалось проверить сохранённый чанк после расхождения с KEEP")
        bytes_total = sum(r["typical_replica_bytes"] * PER_GROUP * N_REPLICA for r in rows)
        hours = (2 * startup + PER_GROUP * sum(
            r["deterministic_seconds"] + N_REPLICA * r["typical_replica_seconds"]
            for r in rows)) / 3600
        # Верхняя оценка места для одного следующего файла по размеру сырых RGB/state.
        max_shard_bytes = (largest_raw_chunk + 4096) * (col.ENV["max_steps"] // col.N8) + 2**20
        pc.save_json(str(path), dict(admission, admitted=True, env=card.kcf.env_versions(),
                                    max_shard_bytes=max_shard_bytes, rows=rows,
                                    estimate=dict(gpu_hours=hours, bytes=bytes_total)))
        print(f"Допуск {path}. Оценка 128 реплик и 32 детерминированных повторов: "
              f"{hours:.1f} GPU-ч, шарды реплик ≈ {bytes_total / 2**30:.2f} ГиБ.")
    finally:
        card.close()


def pilot_dir(scene):
    return DATA / f"part-{scene['part']}" / scene["case_id"]


def collect(args):
    plan = load_plan()
    k36 = load_inputs(plan)
    lock = kcf.Lock(str(DATA / f"part-{args.part}" / ".lock"),
                    f"K-46 часть {args.part}", kcf.Busy)
    try:
        card = Card(args.device)
        try:
            admission = admission_path(card)
            if not admission.is_file():
                raise SystemExit(f"нет допуска {admission}; сначала smoke на {args.device}")
            admitted = pc.load_json(admission)
            if (admitted.get("admitted") is not True or admitted.get("plan") != plan["sha256"]
                    or admitted.get("device_uuid") != card.g["uuid"]
                    or admitted.get("host") != socket.gethostname()
                    or admitted.get("env") != card.kcf.env_versions()):
                raise SystemExit("нужен успешный smoke этого плана на этой карте и в этой среде")
            sim, io, arm = open_sim(card, k36)
            for scene in (s for s in plan["pilot"] if s["part"] == args.part):
                summary, actions = read_reference(plan["archive"], scene)
                root = pilot_dir(scene)
                fp = fork_file(root)
                if fp.exists():
                    fork = load_fork(plan, scene, fp)
                else:
                    obs_hash, seconds = deterministic_fork(sim, io, arm, scene, summary, actions)
                    fork = fork_record(plan, scene, summary, actions, obs_hash, seconds)
                    pc.save_json(str(fp), fork)
                for replica in plan["replicas"]:
                    path = root / f"r{replica}.npz"
                    if path.exists():
                        read_shard(path, plan, scene, replica, fork)
                        print(f"{scene['case_id']} r{replica} уже сохранена", flush=True)
                        continue
                    kcf.check_disk(str(DATA), admitted["max_shard_bytes"] / 2**30)
                    meta, arrays = replica_data(sim, io, arm, scene, summary, actions,
                                                replica, fork["hash"])
                    meta["plan"] = plan["sha256"]
                    save_shard(path, meta, arrays)
                    print(f"{scene['case_id']} KEEP={int(scene['keep'])} r{replica}: "
                          f"успех {int(meta['summary']['success'])}, "
                          f"суффикс {meta['summary']['steps'] - scene['tau']}, "
                          f"{path.stat().st_size / 2**20:.1f} МиБ", flush=True)
            print(f"Часть {args.part} готова")
        finally:
            card.close()
    finally:
        lock.release()


def analyze(args):
    plan = load_plan()
    rows = []
    physical_control = physical_replicas = bytes_total = 0
    gpu_seconds = 0.0
    expected = {pilot_dir(s) / f"r{i}.npz" for s in plan["pilot"] for i in plan["replicas"]}
    actual = {p for p in DATA.glob("part-*/*/r*.npz") if p.is_file()}
    if extra := actual - expected:
        raise SystemExit(f"есть лишние шарды пилота, например {min(extra)}")
    if len(actual) != 128 or actual != expected:
        raise SystemExit(f"сохранено {len(actual)}/128, analyze ждёт полный сбор")
    for scene in plan["pilot"]:
        root = pilot_dir(scene)
        fork = load_fork(plan, scene, fork_file(root))
        physical_control += fork["physical"]
        gpu_seconds += fork["seconds"]
        rows_for_scene = []
        for replica in plan["replicas"]:
            path = root / f"r{replica}.npz"
            meta, _ = read_shard(path, plan, scene, replica, fork)
            s = meta["summary"]
            physical_replicas += s["physical"]
            gpu_seconds += meta["seconds"]
            bytes_total += path.stat().st_size
            rows_for_scene.append(dict(replica=replica, success=s["success"],
                                       suffix_steps=s["steps"] - scene["tau"],
                                       suffix_sha1=meta["suffix_sha1"]))
        rows.append(dict(case_id=scene["case_id"], keep=scene["keep"], replicas=rows_for_scene))
    outcomes = {keep: [sum(r["success"] for r in s["replicas"]) for s in rows
                       if s["keep"] == keep] for keep in (False, True)}
    x = sum(n > 0 for n in outcomes[False])
    y, z = (sum(outcomes[keep]) for keep in (False, True))
    unique = sum(len({r["suffix_sha1"] for r in s["replicas"]}) for s in rows)
    pairs = [a["suffix_sha1"] != b["suffix_sha1"] for s in rows
             for a, b in combinations(s["replicas"], 2)]
    saved = [dict(case_id=s["case_id"], lengths=[r["suffix_steps"] for r in s["replicas"]
                                              if r["success"]])
             for s in rows if not s["keep"] and any(r["success"] for r in s["replicas"])]
    decision = "external_teacher" if x <= 2 else ("second_cohort" if x <= 5 else "expand_train")
    availability = plan["availability"]
    delta_pp = 100 * (availability["fail"] * y / 64
                      - availability["success"] * (1 - z / 64)) / availability["n"]
    counts = {label: [Counter(outcomes[keep])[i] for i in range(5)]
              for label, keep in (("fail", False), ("success", True))}
    report = dict(plan=plan["sha256"], X=x, Y=y, Z=z, histogram=counts,
                  rescued=saved, unique_suffixes=unique, distinct_pairs=sum(pairs),
                  pairs=len(pairs), delta_pp_single_sample=delta_pp, decision=decision,
                  physical_control=physical_control, physical_replicas=physical_replicas,
                  episode_gpu_hours=gpu_seconds / 3600, bytes=bytes_total, rows=rows)
    dst = OUT / "analysis.json"
    pc.save_json(str(dst), report)
    print(f"X / Y / Z = {x} / {y} / {z}. Из 16 провалов спасены {x} разных сцен. "
          f"Успешных продолжений на провалах {y}/64, сохранённых успехов {z}/64.")
    print(f"Число сцен с 0/4…4/4: провалы {counts['fail']}, успехи {counts['success']}.")
    for r in saved:
        print(f"{r['case_id']}: {len(r['lengths'])}/4, длины успешных суффиксов {r['lengths']}")
    print(f"Разных суффиксов {unique}/128, различных пар в одной сцене {sum(pairs)}/{len(pairs)}. "
          f"Реплики {physical_replicas} физических шагов, контроли {physical_control}, "
          f"{gpu_seconds / 3600:.1f} GPU-ч в цикле эпизодов, {bytes_total / 2**30:.2f} ГиБ.")
    print(f"Описательная ΔSR одной случайной попытки с весами аудита {delta_pp:+.1f} п.п. "
          f"Решение {decision}. Сохранено {dst}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)
    p = sub.add_parser("prepare")
    p.add_argument("--archive", type=Path, default=ARCHIVE)
    p.add_argument("--audit", type=Path, default=AUDIT)
    p.set_defaults(handler=prepare)
    for name, handler in (("smoke", smoke), ("collect", collect)):
        p = sub.add_parser(name)
        p.add_argument("--device", required=True)
        if name == "collect":
            p.add_argument("--part", type=int, choices=(0, 1), required=True)
        p.set_defaults(handler=handler)
    sub.add_parser("analyze").set_defaults(handler=analyze)
    args = parser.parse_args()
    args.handler(args)


if __name__ == "__main__":
    main()
