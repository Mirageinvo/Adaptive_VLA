#!/usr/bin/env python3
"""K-54: один полный вызов учителя после четвёртого действия чанка."""

import argparse
import hashlib
import json
from pathlib import Path
import time

import numpy as np

import k15h_analyze as paired
import k31_collect as col
import k36_harness as kh
import k36_protocol as pc
import k37_confirm as kcf
from k39_cache import Replay
from k46_selfroll import OBS, save_shard
import k55_baselines as base


PROTOCOL = "k54-refresh-teacher-v1"
DATA, OUT = Path("data/k54/teacher_v1"), Path("reports/k54/teacher_v1")
PLAN = OUT / "plan.json"
N, MID = 16, 4


def code_shas():
    return base.code_shas() | {Path(__file__).name: kcf.sha256(__file__),
                               "k39_cache.py": kcf.sha256(Path(__file__).with_name("k39_cache.py"))}


def key(case):
    return int.from_bytes(hashlib.sha256(f"{PROTOCOL}|{case}".encode()).digest()[:8], "big")


def load_plan():
    parent = base.load_plan()
    plan = base.read_plan(PLAN, PROTOCOL, code_shas(), dict(base=parent["sha256"], n=N, midpoint=MID,
                                                          scale_q=parent["source"]["t32"]["scale_q"]))
    return plan, parent


def prepare(_args):
    parent = base.load_plan()
    scopes = [[s for s in parent["scenes"] if s["task"] == t and not s["smoke"]] for t in base.TASKS]
    scenes = [dict(s, tau=col.N8 * (key(s["case_id"]) % (col.ENV["max_steps"] // col.N8)))
              for stage in scopes for s in sorted(stage, key=lambda s: key(s["case_id"] + "|scene"))[:N]]
    doc = base.seal(dict(protocol=PROTOCOL, base=parent["sha256"], code=code_shas(),
                         n=N, midpoint=MID, scenes=scenes, scale_q=parent["source"]["t32"]["scale_q"]))
    lock = kcf.Lock(str(OUT / ".prepare.lock"), "план K-54", kcf.Busy)
    try:
        if PLAN.exists() and load_plan()[0] != doc:
            raise SystemExit("план K-54 уже закреплён")
        if not PLAN.exists():
            pc.save_json(str(PLAN), doc)
    finally:
        lock.release()
    print(f"{PLAN}: {len(scenes)} естественных стартов, SHA {doc['sha256']}")


class CheckedSim:
    def __init__(self, sim):
        self.sim = sim

    def reset(self, *args):
        return self.sim.reset(*args)

    def step(self, action):
        obs, r, d, s = self.sim.step(action)
        if (float(r[0]) >= 1) != bool(s[0]):
            raise col.Mismatch("награда среды расходится с check_success")
        return obs, r, d, s


def unfinished(replay):
    return replay.done_step < 0 and replay.steps < col.ENV["max_steps"]


def snapshot(obs, suffix):
    return {f"{k}_{suffix}": np.array(obs[k][0], copy=True) for k in OBS}


def paired_episode(sim, io, arm, scene, ref, recorded, *, refresh):
    """Повтор до t, затем 4+4 с одним вызовом в середине и границей t+8."""
    start = time.monotonic()
    desc = io.task_desc(scene["task"])
    rp = Replay(CheckedSim(sim), io, scene["task"], scene["pos"])
    if (rp.ih[0][0], rp.ih[1][0]) != (ref["init_hash"], ref["init_hash_full"]):
        raise col.Mismatch("начальное наблюдение K-54 отличается от архива")
    arm.begin(scene["task"], scene["pos"])
    tau = scene["tau"]
    actions, hashes, record = [], [], {}

    def step(a):
        actions.append(np.array(a, dtype=np.float32, copy=True))
        rp.step(a)

    for i, action in enumerate(recorded["actions"][:tau]):
        if i % col.N8 == 0:
            h = col.obs_hash(rp.obs)
            if h != recorded["obs_hash"][i // col.N8]:
                raise col.Mismatch(f"{scene['case_id']}: архивный префикс отличается на шаге {i}")
            hashes.append(h)
        step(action)

    while unfinished(rp):
        t = rp.steps
        if t % col.N8:
            raise col.Mismatch(f"вызов вне границы чанка {t}")
        h = col.obs_hash(rp.obs)
        hashes.append(h)
        arm.call = t // col.N8
        codec, rec = arm.decide(*io.prep(rp.obs, desc, scene["task"]), t)
        if t == tau:
            i = t // col.N8
            if h != recorded["obs_hash"][i] or codec.tobytes() != recorded["a_codec"][i].tobytes():
                raise col.Mismatch(f"{scene['case_id']}: старый план в t отличается от K-55")
            record = snapshot(rp.obs, "t") | dict(old_plan=rec["plan20"].copy(), old_hash=np.asarray(h))
        issued = np.array(codec, copy=True)
        for offset in range(col.N8):
            if not unfinished(rp):
                break
            if t == tau and offset == MID:
                record.update(snapshot(rp.obs, "t4"), mid_hash=np.asarray(col.obs_hash(rp.obs)))
                if refresh:
                    _, new = arm.decide(*io.prep(rp.obs, desc, scene["task"]), t + MID)
                    record["new_plan"] = new["plan20"].copy()
                    issued[MID:, :6] = record["new_plan"][:MID, :6]
                record["issued"] = issued.copy()
            step(io.scale(issued[None, offset:offset + 1])[0, 0])
        arm.executed(rp.steps - t)
        if t == tau and "issued" in record:
            record["k_after_mid"] = np.asarray(rp.steps - t - MID)
    a = np.stack(actions)
    summary = dict(success=bool(rp.reward >= 1), success_step=rp.succ_step, done_step=rp.done_step,
                   own_steps=rp.steps, steps=rp.steps, physical=rp.steps + col.ENV["waiting_steps"],
                   init_hash=rp.ih[0][0], init_hash_full=rp.ih[1][0], actions_sha1=col.actions_sha(a))
    return summary, dict(record, actions=a, obs_hash=np.asarray(hashes)), time.monotonic() - start


def same_keep(summary, arrays, ref, original):
    if (summary != ref or arrays["actions"].tobytes() != original["actions"].tobytes()
            or not np.array_equal(arrays["obs_hash"], original["obs_hash"])):
        raise col.Mismatch("исполнитель 4+4 не воспроизвёл KEEP")


def collect_one(sim, io, arm, scene, ref, original):
    report, a, seconds = paired_episode(sim, io, arm, scene, ref, original, refresh=True)
    reached = "new_plan" in a
    if reached:
        t = scene["tau"]
        k = int(a["k_after_mid"])
        issued = a["issued"]
        if (not 1 <= k <= MID or a["actions"][:t + MID].tobytes() != original["actions"][:t + MID].tobytes()
                or issued[:MID].tobytes() != a["old_plan"][:MID].tobytes()
                or issued[MID:, 6].tobytes() != a["old_plan"][MID:col.N8, 6].tobytes()
                or a["actions"][t + MID:t + MID + k].tobytes()
                != io.scale(issued[None])[0, MID:MID + k].tobytes()):
            raise col.Mismatch("префикс, штатный схват или исполненная подмена K-54 не совпали")
    else:
        same_keep(report, a, ref, original)
    return dict(keep=ref, teacher=report, reached=reached, seconds=seconds), a


def result_path(scene):
    return DATA / "scenes" / f"{scene['case_id']}.npz"


def read_result(plan, parent, scene):
    path = result_path(scene)
    stock_path = base.result_path(scene, base.ARMS[0])
    stock, original = base.read_result(parent, scene, base.ARMS[0])
    with np.load(path, allow_pickle=False) as z:
        row, actions = json.loads(str(z["meta"])), z["actions"]
        if row["source_sha256"] != kcf.sha256(stock_path) or row["keep"] != stock["summary"]:
            raise SystemExit(f"{path}: эталон KEEP расходится с архивом K-55")
        if row["reached"] != ("new_plan" in z.files):
            raise SystemExit(f"{path}: отсутствует план учителя")
        if row["reached"]:
            old, new, issued = (z[k] for k in ("old_plan", "new_plan", "issued"))
            k, tau = z["k_after_mid"], scene["tau"]
            mid = tau + MID
            valid = min(MID, len(actions) - mid)
            if k.ndim != 0 or k.dtype.kind not in "iu" or not 1 <= valid <= MID or int(k) != valid:
                raise SystemExit(f"{path}: длина исполненного остатка не соответствует эпизоду")
            for suffix, h in (("t", "old_hash"), ("t4", "mid_hash")):
                if col.obs_hash({key: z[f"{key}_{suffix}"][None] for key in OBS}) != str(z[h]):
                    raise SystemExit(f"{path}: хеш наблюдения {suffix} не совпал")
            if (old.shape != (20, 7) or new.shape != (20, 7) or issued.shape != (col.N8, 7)
                    or tau // col.N8 >= len(original["a_codec"])
                    or old[:col.N8].tobytes() != original["a_codec"][tau // col.N8].tobytes()
                    or str(z["old_hash"]) != original["obs_hash"][tau // col.N8]
                    or actions[:mid].tobytes() != original["actions"][:mid].tobytes()
                    or issued[:MID].tobytes() != old[:MID].tobytes()
                    or issued[MID:, 6].tobytes() != old[MID:col.N8, 6].tobytes()
                    or issued[MID:, :6].tobytes() != new[:MID, :6].tobytes()
                    or actions[mid:mid + valid].tobytes()
                    != base.k29.scale_exec(issued, np.asarray(plan["scale_q"]))[MID:MID + valid].tobytes()):
                raise SystemExit(f"{path}: повреждён записанный чанк учителя")
    s = row["teacher"]
    if (row["plan"] != plan["sha256"] or row["case_id"] != scene["case_id"] or row["tau"] != scene["tau"]
            or kh.summary_problems(dict(phys=s["physical"]), s, len(actions))
            or col.actions_sha(actions) != s["actions_sha1"]
            or not row["reached"] and s != row["keep"]
            or any(s[k] != scene[k] for k in ("init_hash", "init_hash_full"))):
        raise SystemExit(f"{path}: сводка или команды не соответствуют плану")
    return row


def admit_path(card):
    return OUT / "smoke" / f"{card.g['uuid']}.json"


def smoke(args):
    plan, parent = load_plan()
    card = base.open_card(args.device)
    try:
        path = admit_path(card)
        pc.save_json(str(path), dict(plan=plan["sha256"], admitted=False))
        sim = card.sim(base.SPACE, base.BANK)
        io, arm = base.parents_source(card, parent)
        rows = []
        for dev in (s for s in parent["scenes"] if s["smoke"]):
            scene = dict(dev, tau=0)
            ep, original = base.run(sim, io, arm, scene)
            ref = {k: ep[k] for k in kh.SUMMARY}
            keep, arrays, _ = paired_episode(sim, io, arm, scene, ref, original, refresh=False)
            same_keep(keep, arrays, ref, original)
            row, data = collect_one(sim, io, arm, scene, ref, original)
            rows.append(dict(case_id=scene["case_id"], seconds=row["seconds"], reached=row["reached"],
                             bytes_raw=sum(a.nbytes for a in data.values())))
            print(f"{scene['case_id']}: KEEP побитово, развилка {row['reached']}, {row['seconds']:.1f} с")
        if not any(r["reached"] for r in rows):
            raise SystemExit("smoke не достиг учительского вызова")
        pc.save_json(str(path), dict(plan=plan["sha256"], admitted=True, env=card.kcf.env_versions(), rows=rows))
        print(f"Допуск {path}. Примерно {len(plan['scenes']) * np.mean([r['seconds'] for r in rows]) / 3600:.2f} GPU-ч, "
              f"{len(plan['scenes']) * np.mean([r['bytes_raw'] for r in rows]) / 2**30:.2f} ГиБ до сжатия")
    finally:
        card.close()


def collect(args):
    plan, parent = load_plan()
    wanted = [s for s in plan["scenes"] if s["task"] in args.tasks]
    scenes = [s for s in wanted if base.result_path(s, base.ARMS[0]).is_file()]
    if len(scenes) != len(wanted):
        print(f"Готовых исходных раскаток K-55 {len(scenes)}/{len(wanted)}. Сбор по доступным сценам.")
    if not scenes:
        return
    lock = kcf.Lock(str(DATA / ".collect.lock"), "сбор K-54", kcf.Busy)
    try:
        card = base.open_card(args.device)
        try:
            permit = pc.load_json(admit_path(card))
            if (not permit.get("admitted") or permit["plan"] != plan["sha256"]
                    or permit["env"] != card.kcf.env_versions()):
                raise SystemExit("нужен успешный smoke K-54 на этой карте")
            sim = card.sim(base.SPACE, base.BANK)
            io, arm = base.parents_source(card, parent)
            for i, scene in enumerate(scenes, 1):
                path = result_path(scene)
                if path.exists():
                    row = read_result(plan, parent, scene)
                else:
                    r, original = base.read_result(parent, scene, base.ARMS[0])
                    row, a = collect_one(sim, io, arm, scene, r["summary"], original)
                    row.update(plan=plan["sha256"], case_id=scene["case_id"], tau=scene["tau"],
                               gpu_uuid=card.g["uuid"],
                               source_sha256=kcf.sha256(base.result_path(scene, base.ARMS[0])))
                    save_shard(path, row, a)
                print(f"{i}/{len(scenes)} {scene['case_id']}: KEEP={int(row['keep']['success'])} "
                      f"teacher={int(row['teacher']['success'])} достигнута={row['reached']}", flush=True)
        finally:
            card.close()
    finally:
        lock.release()


def analyze(_args):
    plan, parent = load_plan()
    scenes = plan["scenes"]
    rows = {(s["task"], s["case_id"]): read_result(plan, parent, s) for s in scenes if result_path(s).is_file()}
    print(f"Готово {len(rows)}/{len(scenes)}")
    if len(rows) != len(scenes):
        raise SystemExit("анализ K-54 ждёт все развилки; повторите collect после пополнения архива K-55")
    x, y = ({s: r[name]["success"] for s, r in rows.items()} for name in ("teacher", "keep"))
    reached = [s for s, r in rows.items() if r["reached"]]
    per_task = {}
    for t in base.TASKS:
        keys = [s for s in rows if s[0] == t]
        stats = paired.compare(x, y, keys, boot_n=10000, boot_seed=54034 + t)
        per_task[t] = dict(episodes=len(keys), reached=sum(rows[s]["reached"] for s in keys),
                           keep_successes=sum(y[s] for s in keys), teacher_successes=sum(x[s] for s in keys),
                           comparison=stats)
        print(f"t{t}: W/L={stats['gain']}/{stats['loss']}, развилки {per_task[t]['reached']}/{len(keys)}")
    result = dict(plan=plan["sha256"], scenes=len(rows), reached=len(reached), per_task=per_task,
                  sr=dict(keep=paired.equal_weight(y, rows), teacher=paired.equal_weight(x, rows)),
                  all_starts=paired.compare(x, y, rows, boot_n=10000, boot_seed=54023))
    if reached:
        result["reached_only"] = paired.compare(x, y, reached, boot_n=10000, boot_seed=54024)
    path = OUT / "analysis.json"
    pc.save_json(str(path), result)
    print(f"Учитель W/L={result['all_starts']['gain']}/{result['all_starts']['loss']}. Отчёт {path}")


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
