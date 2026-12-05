#!/usr/bin/env python3
"""K-55: общий банк разработки и штатные траектории parents_attn24 и T32."""

import argparse
import json
from pathlib import Path
import socket
import subprocess
import sys
import tempfile
import time
from types import SimpleNamespace

import numpy as np
import torch

import k15h_analyze as paired
import k16_policy as k16
import k26_policy as k26
import k29_model as model
import k29_policy as k29
import k31_collect as col
import k31_harness as kh31
import k32_dist as dist
import k32_model as actor_model
import k32_operator as op
import k33_bank as bank
import k33_policy as k33
import k33_protocol as p33
import k36_harness as kh
import k36_protocol as pc
import k37_confirm as kcf
from k40b_eval_base import Card
from k46_selfroll import ARCHIVE as C2_ARCHIVE, OBS, check_commands, save_shard
from k48_train import positive, source_ids


PROTOCOL = "k55-parents-t32-dev-v1"
SPACE, N = 550, 32
TASKS, SMOKE_TASKS = tuple(range(10)), (6, 8)
ARMS = ("parents_attn24_s0", "T32_s0")
DATA, OUT = Path("data/k55/v1"), Path("reports/k55/v1")
BANK = str(DATA / "bank")
PLAN = OUT / "plan.json"
MAX_CANDIDATES = 480


def code_shas():
    names = ("k55_baselines.py", "k15h_analyze.py", "k26_policy.py", "k29_policy.py",
             "k31_collect.py", "k33_bank.py", "k33_policy.py", "k36_bank.py",
             "k36_harness.py", "k37_confirm.py", "k39_failure_probe.py",
             "k40b_eval_base.py", "k46_selfroll.py", "k9h_multiarm_gate.py",
             "k16_harness.py", "k21_data.py", "k21_main_policy.py",
             "k32_policy.py", "k33_harness.py", "k32_dist.py", "k32_model.py",
             "k32_operator.py", "k36c_latency.py", "k39_cache.py", "k29_model.py")
    return {p: kcf.sha256(Path(__file__).with_name(p)) for p in names}


def seal(doc):
    return dict(doc, sha256=kcf.canon_sha(doc))


def read_plan(path, protocol, code, expected):
    doc = pc.load_json(path)
    if (doc.get("protocol") != protocol or doc.get("code") != code
            or doc.get("sha256") != kcf.canon_sha({k: v for k, v in doc.items() if k != "sha256"})
            or any(doc.get(key) != v for key, v in expected.items())):
        raise SystemExit(f"{path}: план или закреплённый код изменился")
    return doc


def previous_starts(task):
    sigs, seeds, checked = set(), set(), {}
    for path in sorted(Path("data").glob(f"**/bank/s*/t{task}.npz")):
        if path.parent.parent == Path(BANK):
            continue
        if path.parent.name == f"s{SPACE}":
            raise SystemExit(f"{path}: пространство {SPACE} уже занято")
        with np.load(path, allow_pickle=False) as z:
            sigs.update(z["sig"].tolist())
            seeds.update(z["seed"].tolist())
        checked[str(path)] = kcf.sha256(path)
    return sigs, seeds, checked


def build_task(pool, task):
    seen, seeds, checked = previous_starts(task)
    official = set(bank.official_joint_sigs(task))
    need = N + int(task in SMOKE_TASKS)
    candidates = []
    for start in range(0, MAX_CANDIDATES, 12):
        for row in pool.map(bank._gen_job, [(SPACE, task, i) for i in range(start, start + 12)]):
            if row["seed"] not in seeds:
                seeds.add(row["seed"])
                candidates.append(row)
        cases, _ = bank.select(candidates, need, set(seen), official)
        if len(cases) == need:
            break
    else:
        raise SystemExit(f"t{task}: допустимых сцен {len(cases)}/{need}")
    meta = cases[0]["meta"]
    if any(c["meta"] != meta for c in cases):
        raise SystemExit(f"t{task}: разные модели среды в банке")
    replay = pool.map(bank._replay_job, [(SPACE, task, c, meta) for c in cases])
    scenes = []
    for i, (case, ref) in enumerate(zip(cases, replay)):
        if (not ref["ok"] or ref["case_id"] != case["case_id"] or not ref["finite"]
                or ref["success"] or ref["done"]
                or any(case[k] != ref[k] for k in ("init_hash", "init_hash_full"))):
            raise SystemExit(f"{case['case_id']}: холодный повтор не пройден")
        scenes.append({k: case[k] for k in ("case_id", "sig", "seed", "init_hash", "init_hash_full")} |
                      dict(task=task, pos=i, smoke=i >= N))
    path = bank.save_task(SPACE, task, cases, meta, BANK)
    print(f"t{task}: {len(scenes)} сцен, банк {path}", flush=True)
    return path, scenes, checked


def load_plan():
    plan = read_plan(PLAN, PROTOCOL, code_shas(), dict(space=SPACE, env=col.ENV, n=N, arms=list(ARMS)))
    if (len(plan["scenes"]) != len(TASKS) * N + len(SMOKE_TASKS)
            or len({s["case_id"] for s in plan["scenes"]}) != len(plan["scenes"])
            or any(kcf.sha256(p) != sha for p, sha in plan["bank_files"].items())):
        raise SystemExit("состав или подписи банка K-55 изменились")
    return plan


def prepare(args):
    lock = kcf.Lock(str(OUT / ".prepare.lock"), "банк K-55", kcf.Busy)
    try:
        if PLAN.is_file():
            print(f"{PLAN}: SHA {load_plan()['sha256']}")
            return
        src = {"parents": k33.make_source("T0"), "t32": source_ids(pc.load_prepare())}
        with p33.pool(args.workers) as pool:
            results = [build_task(pool, task) for task in TASKS]
        doc = seal(dict(protocol=PROTOCOL, code=code_shas(), env=col.ENV, space=SPACE, n=N,
                        arms=list(ARMS), source=src,
                        scenes=[scene for _, scenes, _ in results for scene in scenes],
                        bank_files={p: kcf.sha256(p) for p, _, _ in results},
                        checked_prior={p: sha for _, _, checked in results for p, sha in checked.items()}))
        pc.save_json(str(PLAN), doc)
        print(f"{PLAN}: {len(TASKS) * N} пар, {len(SMOKE_TASKS)} smoke, SHA {doc['sha256']}")
    finally:
        lock.release()


class ParentsArm:
    """Штатная холодная рука K-26 с обычным интерфейсом k31_collect."""

    def __init__(self, native, *, capture=False):
        self.native = native
        self.device = native.k21.readout.L.device
        self.autocast = torch.autocast("cuda", dtype=torch.float16, enabled=self.device.type == "cuda")
        self.bounds = tuple(x.detach().float().cpu().numpy() for x in
                            (native.k21.readout.L, native.k21.readout.U))
        self.features = None
        if capture:
            native.k21.readout.register_forward_pre_hook(self.capture)

    def capture(self, _module, inputs):
        self.features = inputs

    def begin(self, _task, _init):
        self.fresh, self.features = True, None
        k16.STATE_BUF.clear()
        self.native.log.reset()

    def decide(self, batch, po, state8, _elapsed):
        k16.STATE_BUF.append(np.array(state8, dtype=np.float64, copy=True))
        action, _ = self.native.act(batch, po, self.autocast, self.fresh)
        self.fresh = False
        if action.shape != (1, 20, 7) or not np.isfinite(action).all():
            raise SystemExit("некорректная команда parents_attn24")
        return action[0, :col.N8], {"plan20": action[0]}

    def executed(self, _k):
        pass


def parents_source(card, plan, capture=False):
    source = plan["source"]["parents"]
    if problems := k33.source_problems("T0", source):
        raise SystemExit("; ".join(problems))
    native = k26.build_arm(card.device, k33.BASIS, ARMS[0], torch,
                           spec=source["spec"], plan_sha1=source["k26_plan_sha1"])
    io = kh31.IO(k29.Inputs(torch, native.proc, card.device))
    if not np.array_equal(io.inp.max_act_q, plan["source"]["t32"]["scale_q"]):
        raise SystemExit("масштабирование parents_attn24 расходится с T32")
    return io, ParentsArm(native, capture=capture)


def arm_source(card, plan, label):
    if label == ARMS[0]:
        return parents_source(card, plan)
    prep = pc.load_prepare()
    if source_ids(prep) != plan["source"]["t32"]:
        raise SystemExit("источник T32 изменился")
    src, arm = card.source(prep, 0)
    if not np.array_equal(src["io"].inp.max_act_q, plan["source"]["t32"]["scale_q"]):
        raise SystemExit("масштабирование T32 изменилось")
    return src["io"], arm


class TimedIO:
    def __init__(self, io):
        self.io = io
        self.prep_ms, self.scale_ms = [], []

    def __getattr__(self, key):
        return getattr(self.io, key)

    def prep(self, *args):
        start = time.perf_counter()
        value = self.io.prep(*args)
        if self.io.inp.dev.type == "cuda":
            torch.cuda.synchronize(self.io.inp.dev)
        self.prep_ms.append(1000 * (time.perf_counter() - start))
        return value

    def scale(self, a):
        start = time.perf_counter()
        value = self.io.scale(a)
        self.scale_ms.append(1000 * (time.perf_counter() - start))
        return value


class TimedArm:
    def __init__(self, arm):
        self.arm, self.call, self.ms = arm, 0, []

    def __getattr__(self, key):
        return getattr(self.arm, key)

    def decide(self, *args):
        self.arm.call = self.call
        start = time.perf_counter()
        value = self.arm.decide(*args)
        self.ms.append(1000 * (time.perf_counter() - start))
        return value


def run(sim, io, arm, scene):
    timed_io, timed_arm = TimedIO(io), TimedArm(arm)
    ep = col.run_episode(sim, timed_io, timed_arm, scene["task"], scene["pos"])
    if any(ep[k] != scene[k] for k in ("init_hash", "init_hash_full")):
        raise col.Mismatch(f"{scene['case_id']}: post-wait hash отличается от банка")
    calls = ep["calls"]
    arrays = dict(actions=ep["actions"], elapsed=np.array([c["tau"] for c in calls]),
                  k=np.array([c["k"] for c in calls]), obs_hash=np.array([c["hash"] for c in calls]),
                  a_codec=np.stack([c["a_codec"] for c in calls]),
                  prep_ms=np.asarray(timed_io.prep_ms), policy_ms=np.asarray(timed_arm.ms),
                  scale_ms=np.asarray(timed_io.scale_ms))
    return ep, arrays


def check_same(reference, candidate):
    check_execution(reference, reference["actions"], candidate, "штатный эпизод")
    if [c["hash"] for c in reference["calls"]] != [c["hash"] for c in candidate["calls"]]:
        raise col.Mismatch("новый путь не воспроизвёл штатный эпизод")


def check_execution(summary, actions, candidate, source):
    if (any(summary[k] != candidate[k] for k in kh.SUMMARY)
            or actions.tobytes() != candidate["actions"].tobytes()):
        raise col.Mismatch(f"действия, post-wait hash или исход не совпали с {source}")


def k33_reference(args):
    """Дочерний процесс с неизменённым циклом K-9h и установщиком руки K-33."""
    import k16_harness as h16
    import k21_data as d21
    import k9h_multiarm_gate as native

    plan = load_plan()
    scenes = [s for s in plan["scenes"] if s["smoke"] and s["case_id"] == args.case]
    if len(scenes) != 1:
        raise SystemExit("эталон K-33 разрешён только для закреплённой smoke-сцены")
    scene = scenes[0]
    source = plan["source"]["parents"]
    if problems := k33.source_problems("T0", source):
        raise SystemExit("; ".join(problems))
    pin = pc.load_json(d21.REPORT)["bar_pin"]
    ckpt = d21.check_pin(pin)
    utils = h16.wrap_process_state("third_party/actioncodec")
    utils.get_envs = bank.make_get_envs("bank", SPACE, BANK)
    k33.install_arm("T0", source, plan["sha256"], debug=False)
    e = plan["env"]
    # Штатный протокол K-33 с batch 5 остаётся прежним, K-9h допускает batch 1.
    sys.argv = [native.__file__, "--ckpt", ckpt, "--task-suite", "10", "--n-envs", "1",
                "--task-id", str(scene["task"]), "--init-start", str(scene["pos"]),
                "--seed", str(e["seed"]), "--rollout-seed-mode", "fixed",
                "--waiting-steps", str(e["waiting_steps"]), "--max-steps", str(e["max_steps"]),
                "--horizon", str(e["horizon"]), "--ensemble", "off", "--device", args.device,
                "--run-tag", "k55_stock_reference", "--save-actions", "--out", str(args.out),
                *k33.k9h_args("T0")]
    native.main()


def load_k33_reference(path, scene, plan):
    doc = pc.load_json(path)
    array_path = path.with_suffix(".actions.npz")
    if (doc["n_envs"] != 1 or doc["task_id"] != scene["task"] or doc["init_start"] != scene["pos"]
            or doc["arm_label"] != ARMS[0] or doc["actions_npz_sha1"] != k33.sha(array_path)[:12]
            or k33.joint_problems("T0", doc, plan["source"]["parents"], plan["sha256"], debug=False)):
        raise SystemExit(f"{path}: эталон K-33 относится к другой сцене или модели")
    row, = doc["episodes"]
    n = row["own_steps"]
    with np.load(array_path, allow_pickle=False) as z:
        a = z["actions"]
        if (a.dtype != np.float32 or a.shape != (n, 1, 7)
                or z["init_state_id"].tolist() != [scene["pos"]]
                or z["done_step"].tolist() != [row["done_step"]]):
            raise SystemExit(f"{path}: неверный массив исполненных действий K-33")
        a = a[:, 0].copy()
    h = col.actions_sha(a)
    if n != row["env_steps"] or h[:16] != row["action_sha1"]:
        raise SystemExit(f"{path}: длина или хеш эталона K-33 не совпали")
    summary = {k: row[k] for k in ("success", "success_step", "done_step", "own_steps",
                                  "init_hash", "init_hash_full")}
    summary.update(steps=n, physical=n + col.ENV["waiting_steps"], actions_sha1=h)
    return summary, a


def k33_references(args, plan, scenes):
    refs = {}
    with tempfile.TemporaryDirectory(prefix="k55-k33-") as tmp:
        for s in scenes:
            path = Path(tmp) / f"{s['case_id']}.json"
            subprocess.run([sys.executable, __file__, "_k33-reference", "--device", args.device,
                            "--case", s["case_id"], "--out", str(path)], check=True)
            refs[s["case_id"]] = load_k33_reference(path, s, plan)
    return refs


def verify_t32_archive(card, io, arm, plan, archive):
    import k37_bank as c2
    from k39_failure_probe import reference

    archived, prep = kcf.load_plan(str(archive))
    if source_ids(prep) != plan["source"]["t32"]:
        raise SystemExit("архив c2 относится к другой T32_s0")
    merged = pc.load_json(archive / "merged.json")
    if merged.get("ok") is not True or merged.get("plan_sha256") != archived["sha256"]:
        raise SystemExit("архив c2 не подтверждён merged.json")
    verified = {r["eid"] for r in merged["rows"] if r["policy"] == "T1"}
    selected = {}
    for part in range(kcf.N_PARTS):
        for w in kcf.part_wants(archived, prep, part):
            if w["kind"] == "T" and w["seed"] == 0 and w["task"] in SMOKE_TASKS and w["eid"] in verified:
                selected.setdefault(w["task"], (part, w))
    if selected.keys() != set(SMOKE_TASKS):
        raise SystemExit("в c2 нужны эталоны T32_s0 для двух smoke-задач")
    sim = card.sim(c2.SPACE, c2.BANK_DIR)
    constants = kh.consts(prep)
    rows = []
    for part, w in selected.values():
        ref, a = reference(archive, part, w)
        if issues := kh.episode_problems(ref, a, w, constants):
            raise SystemExit(f"{w['eid']}: архивный эталон повреждён: {issues}")
        s = dict(ref["summary"], case_id=w["case_id"], task=w["task"], pos=w["reset_id"])
        actual, _ = run(sim, io, arm, s)
        check_execution(ref["summary"], a["actions"], actual, w["eid"])
        rows.append(dict(eid=w["eid"], actions_sha1=actual["actions_sha1"], archive_plan=archived["sha256"]))
        print(f"{w['eid']}: T32_s0 побитово с c2", flush=True)
    return rows


def result_path(scene, label):
    return DATA / "episodes" / label / f"{scene['case_id']}.npz"


def read_result(plan, scene, label):
    path = result_path(scene, label)
    with np.load(path, allow_pickle=False) as z:
        row, a = json.loads(str(z["meta"])), {k: z[k] for k in z.files if k != "meta"}
    s = row["summary"]
    n = (s["steps"] + col.N8 - 1) // col.N8
    if (row["plan"] != plan["sha256"] or row["case_id"] != scene["case_id"] or row["arm"] != label
            or kh.summary_problems(dict(phys=s["physical"]), s, len(a["actions"]))
            or any(s[k] != scene[k] for k in ("init_hash", "init_hash_full"))
            or a["actions"].dtype != np.float32 or a["actions"].shape != (s["steps"], 7)
            or a["a_codec"].dtype != np.float32 or a["a_codec"].shape != (n, col.N8, 7)
            or not np.isfinite(a["actions"]).all() or not np.isfinite(a["a_codec"]).all()
            or col.actions_sha(a["actions"]) != s["actions_sha1"]
            or not np.array_equal(a["elapsed"], np.arange(n) * col.N8)
            or not np.array_equal(a["k"], np.minimum(col.N8, s["steps"] - a["elapsed"]))
            or a["obs_hash"].shape != (n,)
            or any(a[k].shape != (n,) or not np.isfinite(a[k]).all() or np.any(a[k] < 0)
                   for k in ("prep_ms", "policy_ms", "scale_ms"))):
        raise SystemExit(f"{path}: повреждены траектория, сводка или журнал")
    q = np.asarray(plan["source"]["t32"]["scale_q"])
    check_commands(a, lambda x: k29.scale_exec(x, q), 0, s["steps"])
    return row, a


def open_card(device):
    card = Card(device)
    try:
        card.kcf.check_gpu(card.idx, card.kcf.RES["min_free_gb"])
        card.kcf.bind_device(torch, card.idx, card.g)
    except BaseException:
        card.close()
        raise
    return card


def admission_path(card, label):
    return OUT / "smoke" / f"{label}__{socket.gethostname()}__{card.g['uuid']}.json"


def smoke(args):
    plan = load_plan()
    card = open_card(args.device)
    try:
        path = admission_path(card, args.arm)
        pc.save_json(str(path), dict(plan=plan["sha256"], admitted=False))
        scenes = [s for s in plan["scenes"] if s["smoke"]]
        refs = k33_references(args, plan, scenes) if args.arm == ARMS[0] else None
        sim = card.sim(SPACE, BANK)
        io, arm = arm_source(card, plan, args.arm)
        stock = [] if refs is not None else verify_t32_archive(card, io, arm, plan, args.archive)
        rows = []
        for scene in scenes:
            actual, a = run(sim, io, arm, scene)
            if refs is not None:
                s, actions = refs[scene["case_id"]]
                check_execution(s, actions, actual, "K-33 batch=1")
                stock.append(dict(case_id=scene["case_id"], actions_sha1=s["actions_sha1"]))
            else:
                repeat = col.run_episode(sim, io, arm, scene["task"], scene["pos"])
                check_same(repeat, actual)
            size = sum(x.nbytes for x in a.values())
            rows.append(dict(case_id=scene["case_id"], seconds=actual["seconds"], bytes_raw=size))
            print(f"{scene['case_id']}: команды побитово, {actual['seconds']:.1f} с, {size} байт")
        pc.save_json(str(path), dict(plan=plan["sha256"], admitted=True, stock_reference=stock,
                                    env=card.kcf.env_versions(), rows=rows))
        print(f"Допуск {path}. Оценка {len(TASKS) * N} эпизодов: "
              f"{len(TASKS) * N * np.mean([r['seconds'] for r in rows]) / 3600:.2f} GPU-ч")
    finally:
        card.close()


def collect(args):
    plan = load_plan()
    scenes = [s for s in plan["scenes"] if not s["smoke"] and s["task"] in args.tasks]
    lock = kcf.Lock(str(DATA / f".{args.arm}.lock"), "сбор K-55", kcf.Busy)
    try:
        card = open_card(args.device)
        try:
            path = admission_path(card, args.arm)
            doc = pc.load_json(path)
            if (not doc.get("admitted") or doc["plan"] != plan["sha256"]
                    or len(doc.get("stock_reference", [])) != len(SMOKE_TASKS)
                    or doc["env"] != card.kcf.env_versions()):
                raise SystemExit("нужен успешный smoke K-55 на этой карте")
            sim = card.sim(SPACE, BANK)
            io, arm = arm_source(card, plan, args.arm)
            for i, scene in enumerate(scenes, 1):
                path = result_path(scene, args.arm)
                if path.is_file():
                    row, _ = read_result(plan, scene, args.arm)
                else:
                    ep, arrays = run(sim, io, arm, scene)
                    row = dict(plan=plan["sha256"], arm=args.arm, case_id=scene["case_id"],
                               summary={k: ep[k] for k in kh.SUMMARY}, seconds=ep["seconds"],
                               gpu_uuid=card.g["uuid"], host=socket.gethostname())
                    save_shard(path, row, arrays)
                print(f"{i}/{len(scenes)} {scene['case_id']} {args.arm}: успех {int(row['summary']['success'])}",
                      flush=True)
        finally:
            card.close()
    finally:
        lock.release()


class LatencyArm:
    """Инференс без журнала router K-26 и статистики решений K-32."""

    def __init__(self, arm, label):
        self.arm, self.label = arm, label
        if label == ARMS[0]:
            arm.native.k21.collect = False
            arm.native.k21.keep_maps = False

    def begin(self, *_args):
        pass

    @torch.no_grad()
    def decide(self, batch, po, state8, elapsed):
        arm = self.arm
        if self.label == ARMS[0]:
            import k21_model as km

            s11 = torch.as_tensor(km.state11(state8), device=arm.device)
            with arm.autocast:
                out = arm.native.k21(batch, int(po), s11)
            hand = out["arm"][0, :col.N8].float()
            grip = out["grip_logit"][0, :col.N8].float()
        else:
            F, state, out = arm.forward(batch, po, state8)
            z = out["Z"][0].detach().float().cpu()
            hand = out["arm"][0, :col.N8].detach().float().cpu()
            grip = out["grip_logit"][0, :col.N8].detach().float().cpu()
            info = op.path_info(F)
            features = actor_model.state_vector(F, state[0].float().cpu().numpy(),
                                                elapsed, z.numpy(), arm.half.numpy(), info)
            x = torch.as_tensor(actor_model.actor_inputs_np(features[None], arm.H), dtype=torch.float32)
            with torch.autocast("cpu", enabled=False):
                logits, raw = arm.actor(x)
                mu = dist.mu_of(torch, raw)
            route, eta = dist.deterministic(logits[0].numpy(), mu[0].numpy())

            def edited(node, change):
                import k31_readout as kr

                result = arm.E["edited"](arm.dec, F, out, [kr.LEVELS[node]],
                                         [info["path"][node]], np.asarray(change)[None])
                return result["Zhat"][0].detach().float().cpu()

            ref = dict(Z0=z, arm=hand, half=arm.half, mid=arm.mid)
            hand, _ = op.command(torch, arm.kind, route, eta, ref, info, edited)
        return torch.cat([hand, torch.where(grip > 0, 1.0, -1.0)[:, None]], dim=-1).cpu().numpy(), {}


def latency_observations(sim, plan):
    from k39_cache import Replay

    queue, inputs = [], []
    for scene in plan["scenes"]:
        if scene["smoke"] or scene["pos"] != 0:
            continue
        task = scene["task"]
        rp = Replay(sim, SimpleNamespace(seed=bank.seed_all), task, scene["pos"])
        if (rp.ih[0][0], rp.ih[1][0]) != (scene["init_hash"], scene["init_hash_full"]):
            raise col.Mismatch(f"{scene['case_id']}: хеш наблюдения для задержки отличается от банка")
        queue.append((task, {k: np.array(rp.obs[k], copy=True) for k in OBS}))
        inputs.append(dict(task=task, case_id=scene["case_id"], obs_hash=col.obs_hash(rp.obs)))
    if [t for t, _ in queue] != list(TASKS):
        raise SystemExit("для замера нужна одна исходная сцена на задачу")
    return queue, inputs


def measure_latency_arm(card, plan, label, queue, n, warm):
    from k36c_latency import measure

    io, stock = arm_source(card, plan, label)
    descs = {task: io.task_desc(task) for task, _ in queue}
    reference = []
    for task, obs in queue:
        stock.begin(task, 0)
        codec, _ = stock.decide(*io.prep(obs, descs[task], task), 0)
        reference.append(io.scale(codec[None])[0])
    quiet = LatencyArm(stock, label)
    for (task, obs), want in zip(queue, reference):
        codec, _ = quiet.decide(*io.prep(obs, descs[task], task), 0)
        if io.scale(codec[None])[0].tobytes() != want.tobytes():
            raise col.Mismatch(f"{label} t{task}: замер задержки изменил исполняемую команду")
    dev = torch.device(card.device)
    report = measure(torch, dev, queue, {label: (io, quiet)}, n, warm)
    return dict(report[label], peak_memory_gb=report["peak_memory_gb"])


def latency(args):
    plan = load_plan()
    model.no_tf32(torch)
    card = open_card(args.device)
    try:
        sim = card.sim(SPACE, BANK)
        queue, inputs = latency_observations(sim, plan)
        results = {}
        for label in ARMS:
            results[label] = measure_latency_arm(card, plan, label, queue, len(queue) * args.repeats, args.warm)
            timing = results[label]["total"]
            print(f"{label}: p50 {timing['median']:.2f} мс, p95 {timing['p95']:.2f} мс", flush=True)
            kh.free(torch)
        path = OUT / "latency.json"
        pc.save_json(str(path), dict(plan=plan["sha256"], batch=1, inputs=inputs,
                                    repeats_per_scene=args.repeats, warmup=args.warm,
                                    gpu_uuid=card.g["uuid"], host=socket.gethostname(),
                                    measurement="preprocess_to_scaled_actions", observation_point="post_wait_start",
                                    tf32=False, policies=results))
        print(f"Сохранено {path}")
    finally:
        card.close()


def analyze(_args):
    plan = load_plan()
    scenes = [s for s in plan["scenes"] if not s["smoke"]]
    states = [(s["task"], s["case_id"]) for s in scenes]
    outcomes, timing, completeness = {}, {}, {}
    for label in ARMS:
        outcomes[label], calls, cards = {}, [], set()
        for scene, state in zip(scenes, states):
            if result_path(scene, label).exists():
                row, a = read_result(plan, scene, label)
                outcomes[label][state] = row["summary"]["success"]
                fields = [a[k] for k in ("prep_ms", "policy_ms", "scale_ms")]
                calls.append(np.column_stack([*fields, sum(fields)]))
                cards.add(row["gpu_uuid"])
        completeness[label] = len(calls)
        if calls:
            T = np.concatenate(calls)
            timing[label] = dict(calls=len(T), gpu_uuids=sorted(cards), fields=["prep", "policy", "scale", "total"],
                                 p50=np.median(T, axis=0).tolist(), p95=np.percentile(T, 95, axis=0).tolist())
    print(f"Готово из {len(states)} на политику: {completeness}")
    by_task = {}
    for t in TASKS:
        labels = {lab: [y for (task, _), y in o.items() if task == t] for lab, o in outcomes.items()}
        by_task[t] = {lab: dict(episodes=len(y), successes=sum(y), failures=len(y) - sum(y))
                      for lab, y in labels.items()}
        print(f"t{t}: {by_task[t]}")
    if any(len(o) != len(states) for o in outcomes.values()):
        raise SystemExit("анализ K-55 ждёт все пары эпизодов")
    stats = paired.compare(outcomes[ARMS[0]], outcomes[ARMS[1]], states, boot_n=10000, boot_seed=55023)
    for t in TASKS:
        subset = [s for s in states if s[0] == t]
        by_task[t]["paired"] = paired.compare(outcomes[ARMS[0]], outcomes[ARMS[1]], subset,
                                              boot_n=10000, boot_seed=55024 + t)
    path = OUT / "analysis.json"
    pc.save_json(str(path), dict(plan=plan["sha256"], scenes=len(states), comparison=stats,
                                sr={lab: paired.equal_weight(o, states) for lab, o in outcomes.items()},
                                per_task=by_task, instrumented_rollout_ms=timing))
    print(f"parents_attn24 − T32: W/L={stats['gain']}/{stats['loss']}, "
          f"ΔSR {100 * stats['d_sr_equal_weight']:+.2f} п.п. Отчёт {path}")


def main():
    p = argparse.ArgumentParser(description=__doc__)
    sub = p.add_subparsers(dest="command", required=True)
    for name, handler in (("prepare", prepare), ("smoke", smoke), ("collect", collect), ("analyze", analyze)):
        cmd = sub.add_parser(name)
        if name == "prepare":
            cmd.add_argument("--workers", type=positive, default=2)
        if name in ("smoke", "collect"):
            cmd.add_argument("--device", required=True)
            cmd.add_argument("--arm", choices=ARMS, required=True)
        if name == "smoke":
            cmd.add_argument("--archive", type=Path, default=C2_ARCHIVE)
        if name == "collect":
            cmd.add_argument("--tasks", type=int, nargs="+", choices=TASKS, default=TASKS)
        cmd.set_defaults(handler=handler)
    cmd = sub.add_parser("_k33-reference")
    cmd.add_argument("--device", required=True)
    cmd.add_argument("--case", required=True)
    cmd.add_argument("--out", required=True, type=Path)
    cmd.set_defaults(handler=k33_reference)
    cmd = sub.add_parser("latency")
    cmd.add_argument("--device", required=True)
    cmd.add_argument("--repeats", type=positive, default=10)
    cmd.add_argument("--warm", type=positive, default=20)
    cmd.set_defaults(handler=latency)
    args = p.parse_args()
    args.handler(args)


if __name__ == "__main__":
    main()
