#!/usr/bin/env python3
"""Парный пилот K-52 на новом десятизадачном банке LIBERO-Long."""

import argparse
import json
from pathlib import Path
import socket

import numpy as np
import torch

import k15h_analyze as paired
import k29_policy as k29
import k31_collect as col
import k33_bank as bank
import k33_protocol as p33
import k36_harness as kh
import k36_protocol as pc
import k37_confirm as kcf
from k46_selfroll import check_commands, save_shard
from k48_train import positive
import k52_selfroll_fit as fit
import k55_baselines as base


PROTOCOL = "k52-parents-selfroll-screen-v1"
DATA, OUT = fit.DATA / "screen", fit.OUT / "screen"
PLAN, RUN, BANK = OUT / "plan.json", OUT / "run.json", str(DATA / "bank")
SPACE, N = 520, 20
POLICIES = ("parents_base", *fit.POLICIES)


def settings(trained):
    names = (Path(__file__).name, "k33_protocol.py")
    code = fit.code_shas() | {n: kcf.sha256(Path(__file__).with_name(n)) for n in names}
    return dict(code=code, space=SPACE, n=N, policies=list(POLICIES), env=col.ENV,
                training=trained["input"]["plan"], checkpoint=trained["checkpoint"])


def trained_report(training):
    report = pc.load_json(fit.REPORT)
    if report["input"]["plan"] != training["sha256"] or report["checkpoint"] != kcf.sha256(fit.WEIGHTS):
        raise SystemExit("веса K-52 относятся к другому плану обучения")
    return report


def build_task(pool, task):
    sigs, seeds, checked = set(), set(), {}
    for path in sorted(Path("data").glob(f"**/bank/s*/t{task}.npz")):
        if path.parent.parent == Path(BANK):
            continue
        if path.parent.name == f"s{SPACE}":
            raise SystemExit(f"{path}: пространство сцен K-52 уже занято")
        with np.load(path, allow_pickle=False) as z:
            sigs.update(z["sig"].tolist())
            seeds.update(z["seed"].tolist())
        checked[str(path)] = kcf.sha256(path)
    official = set(bank.official_joint_sigs(task))
    need = N + int(task in base.SMOKE_TASKS)
    candidates = []
    for start in range(0, base.MAX_CANDIDATES, 12):
        for row in pool.map(bank._gen_job, [(SPACE, task, i) for i in range(start, start + 12)]):
            if row["seed"] not in seeds:
                seeds.add(row["seed"])
                candidates.append(row)
        cases, _ = bank.select(candidates, need, set(sigs), official)
        if len(cases) == need:
            break
    else:
        raise SystemExit(f"t{task}: пригодных стартов {len(cases)}/{need}")
    meta = cases[0]["meta"]
    if any(c["meta"] != meta for c in cases):
        raise SystemExit(f"t{task}: разные модели среды в банке K-52")
    replay = pool.map(bank._replay_job, [(SPACE, task, c, meta) for c in cases])
    scenes = []
    for pos, (case, ref) in enumerate(zip(cases, replay)):
        if (not ref["ok"] or not ref["finite"] or ref["success"] or ref["done"]
                or any(case[k] != ref[k] for k in ("case_id", "init_hash", "init_hash_full"))):
            raise SystemExit(f"{case['case_id']}: холодное воспроизведение старта не прошло")
        scenes.append({k: case[k] for k in ("case_id", "sig", "seed", "init_hash", "init_hash_full")}
                      | dict(task=task, pos=pos, smoke=pos >= N))
    path = bank.save_task(SPACE, task, cases, meta, BANK)
    print(f"t{task}: {len(scenes)} сцен", flush=True)
    return path, scenes, checked


def load_plan():
    training, _, _, parent = fit.load_plan()
    trained = trained_report(training)
    expected = settings(trained)
    code = expected.pop("code")
    plan = base.read_plan(PLAN, PROTOCOL, code, expected)
    scenes = plan["scenes"]
    if (plan["parent"] != parent["sha256"]
            or len(scenes) != len(base.TASKS) * N + len(base.SMOKE_TASKS)
            or len({s["case_id"] for s in scenes}) != len(scenes)
            or any(kcf.sha256(p) != sha for p, sha in plan["bank_files"].items())):
        raise SystemExit("состав или подписи банка Screen K-52 изменились")
    return plan, trained, parent


def prepare(args):
    with fit.locked(OUT / ".prepare.lock", "банк Screen K-52"):
        if PLAN.is_file():
            load_plan()
            print(f"{PLAN}: уже закреплён")
            return
        training, _, _, parent = fit.load_plan()
        trained = trained_report(training)
        with p33.pool(args.workers) as pool:
            bank_tasks = [build_task(pool, t) for t in base.TASKS]
        plan = base.seal(dict(protocol=PROTOCOL, **settings(trained), parent=parent["sha256"],
                              scenes=[s for _, rows, _ in bank_tasks for s in rows],
                              bank_files={p: kcf.sha256(p) for p, _, _ in bank_tasks},
                              previous={k: v for _, _, old in bank_tasks for k, v in old.items()}))
        pc.save_json(str(PLAN), plan)
        print(f"{PLAN}: {N * len(base.TASKS)} парных стартов, {len(base.SMOKE_TASKS)} smoke")


def saved_projections(trained):
    doc = torch.load(fit.WEIGHTS, map_location="cpu", weights_only=True)
    weights = doc["projections"]
    if (doc["input"] != trained["input"] or weights.keys() != set(fit.POLICIES)
            or any(w.ndim != 2 or w.shape[0] != 6 or w.dtype != torch.float32 or not torch.isfinite(w).all()
                   for w in weights.values())):
        raise SystemExit("проекции Screen K-52 отличаются от обучения")
    return weights


def policy_aliases(weights):
    rescue, random = (weights[p].contiguous().view(torch.int32) for p in fit.POLICIES)
    return {"parents_random": "parents_rescue"} if torch.equal(rescue, random) else {}


def resources(card, trained, parent, weights):
    io, stock = base.parents_source(card, parent, capture=True)
    arm = fit.LeafArm(stock)
    if ([arm.lower.tolist(), arm.upper.tolist()] != trained["input"]["bounds"]
            or any(w.shape[1] != arm.width for w in weights.values())):
        raise SystemExit("границы или проекции Screen K-52 отличаются от обучения")
    return card.sim(SPACE, BANK), io, arm, {k: w.to(card.device) for k, w in weights.items()}


def admission(card):
    return OUT / "smoke" / f"{socket.gethostname()}__{card.g['uuid']}.json"


def load_run(plan, aliases):
    if not RUN.is_file():
        raise SystemExit("Screen K-52 ещё не начал сбор")
    run = pc.load_json(RUN)
    if (run.get("plan") != plan["sha256"] or run.get("aliases") != aliases
            or not run.get("gpu_uuid") or not isinstance(run.get("env"), dict)
            or run.get("sha256") != kcf.canon_sha({k: v for k, v in run.items() if k != "sha256"})):
        raise SystemExit("паспорт прогона Screen K-52 не соответствует плану или весам")
    return run


def pin_run(plan, card, env, aliases):
    run = base.seal(dict(plan=plan["sha256"], gpu_uuid=card.g["uuid"], env=env, aliases=aliases))
    if RUN.is_file():
        saved = load_run(plan, aliases)
        if saved != run:
            raise SystemExit(f"Screen K-52 закреплён за {saved['gpu_uuid']} и записанным окружением")
    else:
        if any(DATA.glob("episodes/*/*.npz")):
            raise SystemExit("имеются эпизоды Screen K-52 без паспорта прогона")
        pc.save_json(str(RUN), run)
    return run


def rollout(sim, io, arm, scene, projection):
    arm.projection = projection
    ep, arrays = base.run(sim, io, arm, scene)
    changed = 0
    if projection is not None:
        for call in ep["calls"]:
            k = call["k"]
            cmd, keep = call["a_codec"], call["rec"]["keep"]
            if cmd[:, 6].tobytes() != keep[:, 6].tobytes():
                raise col.Mismatch("адаптер K-52 изменил схват")
            issued, original = io.scale(np.stack((cmd, keep)))
            changed += int(issued[:k, :6].tobytes() != original[:k, :6].tobytes())
    return ep, arrays, changed


def compare_commands(io, arm, calls, weights):
    squares, steps, changed = 0.0, 0, 0
    for call, features in zip(calls, arm.features, strict=True):
        k = call["k"]
        commands = [arm.projected_command(call["a_codec"], features, weights[p]) for p in fit.POLICIES]
        rescue, random = io.scale(np.stack(commands))[:, :k, :6]
        squares += float(np.square(rescue.astype(np.float64) - random).sum())
        steps += k
        changed += int(rescue.tobytes() != random.tobytes())
    return dict(squared_error=squares, steps=steps, changed_chunks=changed,
                chunks=len(calls), rms=float(np.sqrt(squares / (steps * 6))))


def smoke(args):
    plan, trained, parent = load_plan()
    with fit.locked(OUT / ".smoke.lock", "допуск Screen K-52"):
        card = base.open_card(args.device)
        try:
            path = admission(card)
            env = card.kcf.env_versions()
            pc.save_json(str(path), dict(plan=plan["sha256"], admitted=False, env=env))
            weights = saved_projections(trained)
            aliases = policy_aliases(weights)
            sim, io, arm, weights = resources(card, trained, parent, weights)
            zero = torch.zeros_like(weights[fit.POLICIES[0]])
            rows = []
            for scene in (s for s in plan["scenes"] if s["smoke"]):
                arm.record = True
                ref, _, _ = rollout(sim, io, arm, scene, None)
                difference = compare_commands(io, arm, ref["calls"], weights)
                arm.record = False
                noop, _, _ = rollout(sim, io, arm, scene, zero)
                base.check_same(ref, noop)
                changed = {p: rollout(sim, io, arm, scene, weights[p])[2] for p in fit.POLICIES if p not in aliases}
                changed.update({p: changed[source] for p, source in aliases.items()})
                print(f"{scene['case_id']}: нулевая проекция побитово, изменённые чанки {changed}, "
                      f"RMS rescue − random {difference['rms']:.7g}", flush=True)
                rows.append(dict(case_id=scene["case_id"], changed=changed, rescue_random=difference))
            active = any(row["changed"]["parents_rescue"] for row in rows)
            differences = [row["rescue_random"] for row in rows]
            rms = float(np.sqrt(sum(d["squared_error"] for d in differences)
                                / (6 * sum(d["steps"] for d in differences))))
            pc.save_json(str(path), dict(plan=plan["sha256"], admitted=active, env=env, rows=rows,
                                         aliases=aliases, random=trained["random"], rescue_random_rms=rms))
            if not active:
                raise SystemExit("parents_rescue не меняет исполненные команды в smoke")
            print(f"Пересечение train-реплик {trained['random']['overlap']}/{trained['random']['total']}, "
                  f"RMS rescue − random {rms:.7g}, эпизодов Screen {N * len(base.TASKS) * (len(POLICIES) - len(aliases))}")
            print(f"Допуск {path}")
        finally:
            card.close()


def result_path(scene, label):
    return DATA / "episodes" / label / f"{scene['case_id']}.npz"


def read_result(run, parent, scene, label):
    path = result_path(scene, label)
    with np.load(path, allow_pickle=False) as z:
        meta = json.loads(str(z["meta"]))
        a = {k: z[k] for k in ("actions", "a_codec", "elapsed", "k")}
    s = meta["summary"]
    n = (s["steps"] + col.N8 - 1) // col.N8
    expected = dict(plan=run["plan"], run=run["sha256"], gpu_uuid=run["gpu_uuid"],
                    case_id=scene["case_id"], arm=label)
    if (any(meta.get(k) != v for k, v in expected.items())
            or type(s["success"]) is not bool or kh.summary_problems(dict(phys=s["physical"]), s, len(a["actions"]))
            or any(s[k] != scene[k] for k in ("init_hash", "init_hash_full"))
            or a["actions"].dtype != np.float32 or a["actions"].shape != (s["steps"], 7)
            or a["a_codec"].dtype != np.float32 or a["a_codec"].shape != (n, col.N8, 7)
            or col.actions_sha(a["actions"]) != s["actions_sha1"]
            or not np.isfinite(a["actions"]).all() or not np.isfinite(a["a_codec"]).all()
            or not np.array_equal(a["elapsed"], np.arange(n) * col.N8)
            or not np.array_equal(a["k"], np.minimum(col.N8, s["steps"] - a["elapsed"]))
            or not 0 <= meta["changed_chunks"] <= n):
        raise SystemExit(f"{path}: запуск, карта или команды Screen K-52 не совпали")
    q = np.asarray(parent["source"]["t32"]["scale_q"])
    check_commands(a, lambda x: k29.scale_exec(x, q), 0, s["steps"])
    return meta


def collect(args):
    plan, trained, parent = load_plan()
    scenes = [s for s in plan["scenes"] if not s["smoke"]]
    with fit.locked(DATA / ".collect.lock", "Screen K-52"):
        card = base.open_card(args.device)
        try:
            path = admission(card)
            permit = pc.load_json(path) if path.is_file() else {}
            env = card.kcf.env_versions()
            if (not permit.get("admitted") or permit["plan"] != plan["sha256"]
                    or permit["env"] != env):
                raise SystemExit("нужен успешный smoke K-52 на этой карте")
            weights = saved_projections(trained)
            aliases = policy_aliases(weights)
            if permit.get("aliases") != aliases:
                raise SystemExit("допуск Screen K-52 относится к другим политикам")
            run = pin_run(plan, card, env, aliases)
            sim, io, arm, weights = resources(card, trained, parent, weights)
            policies = [p for p in POLICIES if p not in aliases]
            done = 0
            for scene in scenes:
                for label in policies:
                    path = result_path(scene, label)
                    if path.is_file():
                        meta = read_result(run, parent, scene, label)
                    else:
                        ep, a, changed = rollout(sim, io, arm, scene, weights.get(label))
                        meta = dict(plan=plan["sha256"], run=run["sha256"], arm=label, case_id=scene["case_id"],
                                    summary={k: ep[k] for k in kh.SUMMARY}, seconds=ep["seconds"],
                                    gpu_uuid=card.g["uuid"], changed_chunks=changed)
                        save_shard(path, meta, a)
                    done += 1
                    print(f"{done}/{len(scenes) * len(policies)} {scene['case_id']} {label}: "
                          f"успех {int(meta['summary']['success'])}", flush=True)
        finally:
            card.close()


def analyze(_args):
    plan, trained, parent = load_plan()
    aliases = policy_aliases(saved_projections(trained))
    run = load_run(plan, aliases)
    scenes = {(s["task"], s["case_id"]): s for s in plan["scenes"] if not s["smoke"]}
    outcomes, changes = {}, {}
    for label in POLICIES:
        if label in aliases:
            continue
        rows = {key: read_result(run, parent, scene, label)
                for key, scene in scenes.items() if result_path(scene, label).is_file()}
        print(f"{label}: {len(rows)}/{len(scenes)}")
        outcomes[label] = {key: row["summary"]["success"] for key, row in rows.items()}
        changes[label] = sum(r["changed_chunks"] for r in rows.values())
    if any(len(rows) != len(scenes) for rows in outcomes.values()):
        raise SystemExit("Screen K-52 ждёт все парные эпизоды")
    executed = len(scenes) * len(outcomes)
    for alias, source in aliases.items():
        outcomes[alias], changes[alias] = outcomes[source], changes[source]
        print(f"{alias}: использованы эпизоды {source}, веса совпадают побитово")
    contrasts = (("parents_rescue", "parents_base"), ("parents_rescue", "parents_random"),
                 ("parents_random", "parents_base"))

    def compare(keys, seed):
        return {f"{a} − {b}": paired.compare(outcomes[a], outcomes[b], keys, boot_n=10000, boot_seed=seed)
                for a, b in contrasts}

    comparisons = compare(scenes, 52023)
    per_task = {}
    for t in base.TASKS:
        keys = [key for key in scenes if key[0] == t]
        per_task[t] = dict(successes={p: sum(outcomes[p][s] for s in keys) for p in POLICIES},
                           comparisons=compare(keys, 52024 + t))
    path = OUT / "analysis.json"
    pc.save_json(str(path), dict(plan=plan["sha256"], run=run["sha256"], gpu_uuid=run["gpu_uuid"],
                                 aliases=aliases, executed_episodes=executed,
                                 scenes=len(scenes), comparisons=comparisons,
                                 primary="parents_rescue − parents_base", per_task=per_task,
                                 sr={p: paired.equal_weight(o, scenes) for p, o in outcomes.items()},
                                 successes={p: sum(o.values()) for p, o in outcomes.items()},
                                 changed_chunks=changes))
    for label, row in comparisons.items():
        print(f"{label}: W/L={row['gain']}/{row['loss']}, "
              f"ΔSR {100 * row['d_sr_equal_weight']:+.2f} п.п.")
    print(f"Сохранено {path}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)
    for name, handler in (("prepare", prepare), ("smoke", smoke), ("collect", collect), ("analyze", analyze)):
        cmd = sub.add_parser(name)
        cmd.set_defaults(handler=handler)
        if name == "prepare":
            cmd.add_argument("--workers", type=positive, default=2)
        if name in ("smoke", "collect"):
            cmd.add_argument("--device", required=True)
    args = parser.parse_args()
    args.handler(args)


if __name__ == "__main__":
    main()
