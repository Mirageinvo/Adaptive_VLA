#!/usr/bin/env python3
"""K-46: подготовка наблюдений и целей из спасений и штатных успехов T32."""

import argparse
import hashlib
import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np

import k33_bank as bank
import k36_protocol as pc
import k37_confirm as kcf
import k46_selfroll as pilot
import k46_selfroll_expand as expand
from k29_policy import scale_exec
from k39_cache import Replay
from k40b_eval_base import Card


PROTOCOL = "k46-selfroll-training-data-v1"
OUT = Path("reports/k46/selfroll/train_v1")
DATA = Path("data/k46/selfroll/train_v1")
VAL_RESCUE, VAL_KEEP = 3, 4


def split_cases(cases, n_val, role):
    ranked = sorted(set(cases), key=lambda c: hashlib.sha256(
        f"{PROTOCOL}|{role}|{c}".encode()).hexdigest())
    if len(ranked) <= n_val:
        raise SystemExit(f"{role}: недостаточно разных сцен для train/val")
    val = set(ranked[:n_val])
    return {c: ("val" if c in val else "train") for c in ranked}


def check_actor(path, arrays, chunks):
    r = arrays["r"]
    if (r.shape != (chunks,) or not np.issubdtype(r.dtype, np.integer)
            or ((r < 0) | (r >= pilot.dist.N_ROUTES)).any()):
        raise SystemExit(f"{path}: r должен быть целым уровнем 0…{pilot.dist.N_ROUTES - 1}")
    for key in ("mu_r", "eta"):
        values = arrays[key]
        if (values.shape != (chunks, pilot.DIM["T"]) or values.dtype.kind != "f"
                or not np.isfinite(values).all()):
            raise SystemExit(f"{path}: неверная форма или нечисловое значение {key}")


def prepare(args):
    extension, parent, _ = expand.load_plans()
    report_path = expand.OUT / "analysis.json"
    report = pc.load_json(report_path)
    if (report.get("plan") != extension["sha256"]
            or report.get("parent_plan") != parent["sha256"]):
        raise SystemExit("анализ расширения K-46 относится к другому плану")
    source = {s["case_id"]: (plan, s, root(s))
              for plan, scenes, root in (
                  (parent, parent["pilot"], pilot.pilot_dir),
                  (extension, extension["scenes"], lambda s: expand.DATA / s["case_id"]))
              for s in scenes if not s["keep"]}
    rescued = sorted(report["training_successes"], key=lambda r: (r["case_id"], r["replica"]))
    keep = [s for s in parent["pilot"] if s["keep"]]
    rescue_split = split_cases([r["case_id"] for r in rescued], VAL_RESCUE, "rescue")
    keep_split = split_cases([s["case_id"] for s in keep], VAL_KEEP, "keep")
    keys = {(r["case_id"], r["replica"]) for r in rescued}
    if (len(rescued) != len(keys) or len(rescued) != report["combined_Y"]
            or len(rescue_split) != report["combined_X"] or set(rescue_split) & set(keep_split)):
        raise SystemExit("пересечение или неверное число спасений в отчёте")
    examples = []
    for r in rescued:
        plan, scene, root = source[r["case_id"]]
        path = root / f"r{r['replica']}.npz"
        if (r["replica"] not in plan["replicas"] or r["tau"] != scene["tau"] or str(path) != r["shard"]
                or r["plan"] != plan["sha256"] or kcf.sha256(path) != r["sha256"]):
            raise SystemExit(f"{path}: шард спасения отличается от отчёта")
        fork = pilot.load_fork(plan, scene, pilot.fork_file(root))
        meta, arrays = pilot.read_shard(path, plan, scene, r["replica"], fork, load_inputs=True)
        check_actor(path, arrays, meta["chunks"])
        if not meta["summary"]["success"] or meta["summary"]["steps"] - meta["tau"] != r["steps"]:
            raise SystemExit(f"{path}: исход или длина спасения не совпали")
        examples.append(dict(r, role="rescue", split=rescue_split[r["case_id"]],
                             chunks=meta["chunks"]))
    keep_scenes = [dict(s, split=keep_split[s["case_id"]]) for s in keep]
    plan = dict(protocol=PROTOCOL, parent_plan=parent["sha256"],
                expansion_plan=extension["sha256"], expansion_analysis_sha256=kcf.sha256(report_path),
                scale_q=parent["scale_q"], code_sha256=kcf.sha256(__file__),
                rescue=examples, keep=keep_scenes)
    plan["sha256"] = kcf.canon_sha(plan)
    path = OUT / "plan.json"
    lock = kcf.Lock(str(OUT / ".prepare.lock"), "учебный план K-46", kcf.Busy)
    try:
        if path.exists():
            if pc.load_json(path) != plan:
                raise SystemExit(f"{path}: учебный сплит уже закреплён с другими данными")
        else:
            pc.save_json(str(path), plan)
    finally:
        lock.release()
    for split in ("train", "val"):
        print(f"{split}: {sum(v == split for v in rescue_split.values())} спасённых сцен, "
              f"{sum(r['split'] == split for r in examples)} продолжений, "
              f"{sum(v == split for v in keep_split.values())} штатных успехов")
    print(f"Сохранено {path}")


def load_plan():
    plan = pc.load_json(OUT / "plan.json")
    parent = pilot.load_plan()
    report = expand.OUT / "analysis.json"
    if (plan.get("protocol") != PROTOCOL or plan["parent_plan"] != parent["sha256"]
            or plan["code_sha256"] != kcf.sha256(__file__)
            or plan["expansion_analysis_sha256"] != kcf.sha256(report)
            or plan["sha256"] != kcf.canon_sha({k: v for k, v in plan.items() if k != "sha256"})):
        raise SystemExit("изменились данные, план или код подготовки K-46")
    return plan, parent


def keep_path(scene):
    return DATA / "keep" / f"{scene['case_id']}.npz"


def replay_keep(sim, plan, parent, scene):
    rec, z = pilot.reference(Path(parent["archive"]), scene["archive_part"], scene["want"])
    summary = rec["summary"]
    if (not summary["success"] or rec["npz_sha1"] != scene["npz_sha1"]
            or summary["actions_sha1"] != scene["keep_actions_sha1"]):
        raise SystemExit(f"{scene['eid']}: штатный успех не совпал с архивом")
    arr = {key: z[f"j_{key}"] for key in ("elapsed", "k", "a_codec", "r", "eta")}
    arr["mu_r"] = z["j_mu"][np.arange(len(arr["r"])), arr["r"]]
    arr["actions"] = z["actions"]
    check_actor(scene["eid"], arr, len(arr["elapsed"]))
    q = np.asarray(plan["scale_q"], np.float64)
    pilot.check_commands(arr, lambda a: scale_exec(a, q), 0, summary["steps"])
    if pilot.col.actions_sha(arr["actions"]) != summary["actions_sha1"]:
        raise SystemExit(f"{scene['eid']}: исполненные команды отличаются от архива")
    rp = Replay(sim, SimpleNamespace(seed=bank.seed_all), pilot.TASK, scene["reset_id"])
    if (rp.ih[0][0], rp.ih[1][0]) != (summary["init_hash"], summary["init_hash_full"]):
        raise SystemExit(f"{scene['eid']}: начальное наблюдение отличается от архива")
    fork = pilot.load_fork(parent, scene, pilot.fork_file(pilot.pilot_dir(scene)))
    frames, hashes = {key: [] for key in pilot.OBS}, []
    for t, k in zip(arr["elapsed"], arr["k"]):
        h = pilot.col.obs_hash(rp.obs)
        if t == scene["tau"] and h != fork["hash"]:
            raise SystemExit(f"{scene['eid']}: наблюдение развилки отличается от пилота")
        for key in frames:
            frames[key].append(np.array(rp.obs[key][0], copy=True))
        hashes.append(h)
        for action in arr["actions"][t:t + k]:
            rp.step(action)
    if (rp.reward >= 1, rp.succ_step, rp.done_step, rp.steps) != (
            summary["success"], summary["success_step"], summary["done_step"], summary["steps"]):
        raise SystemExit(f"{scene['eid']}: повтор отличается от исхода или длины KEEP")
    arr.update({k: np.stack(v) for k, v in frames.items()})
    arr["obs_hash"] = np.asarray(hashes)
    return dict(plan=plan["sha256"], case_id=scene["case_id"], split=scene["split"],
                summary=summary, chunks=len(hashes), role="keep"), arr


def keep_example(path, plan, parent, scene):
    with np.load(path, allow_pickle=False) as z:
        meta = json.loads(str(z["meta"]))
        arr = {k: z[k] for k in (*pilot.OBS, "elapsed", "k", "a_codec", "actions", "obs_hash",
                                 "r", "mu_r", "eta")}
    n = meta["chunks"]
    summary = meta["summary"]
    if (meta["plan"] != plan["sha256"] or meta["case_id"] != scene["case_id"]
            or meta["split"] != scene["split"] or not summary["success"]
            or pilot.col.actions_sha(arr["actions"]) != scene["keep_actions_sha1"]
            or arr["obs_hash"].shape != (n,)
            or any(len(arr[k]) != n for k in arr if k != "actions")):
        raise SystemExit(f"{path}: шард KEEP повреждён или относится к другому плану")
    if not len(arr["actions"]) == summary["steps"] == scene["keep_steps"]:
        raise SystemExit(f"{path}: длина KEEP отличается от архивной")
    check_actor(path, arr, n)
    if not np.array_equal(arr["mu_r"], arr["eta"]):
        raise SystemExit(f"{path}: eta KEEP отличается от детерминированной mu_r")
    for i, expected in enumerate(arr["obs_hash"]):
        if pilot.col.obs_hash({k: arr[k][i:i + 1] for k in pilot.OBS}) != expected:
            raise SystemExit(f"{path}: повреждено наблюдение {i}")
    fork = pilot.load_fork(parent, scene, pilot.fork_file(pilot.pilot_dir(scene)))
    indices = np.flatnonzero(arr["elapsed"] == scene["tau"])
    if len(indices) != 1 or arr["obs_hash"][indices[0]] != fork["hash"]:
        raise SystemExit(f"{path}: наблюдение развилки KEEP отличается от пилота")
    q = np.asarray(plan["scale_q"], np.float64)
    pilot.check_commands(arr, lambda a: scale_exec(a, q), 0, summary["steps"])
    return dict(case_id=scene["case_id"], split=scene["split"], role="keep",
                chunks=n, steps=summary["steps"], shard=str(path), sha256=kcf.sha256(path))


def collect_keep(args):
    plan, parent = load_plan()
    pilot.load_inputs(parent)
    lock = kcf.Lock(str(DATA / ".keep.lock"), "учебные успехи T32", kcf.Busy)
    try:
        card = Card(args.device)
        try:
            permit = expand.admission(card, parent)
            card.kcf.bind_device(card.torch, card.idx, card.g)
            import k37_bank as c2

            sim = card.sim(c2.SPACE, c2.BANK_DIR)
            for i, scene in enumerate(plan["keep"], 1):
                path = keep_path(scene)
                if not path.exists():
                    kcf.check_disk(str(DATA), permit["max_shard_bytes"] / 2**30)
                    meta, arr = replay_keep(sim, plan, parent, scene)
                    pilot.save_shard(path, meta, arr)
                row = keep_example(path, plan, parent, scene)
                print(f"{i}/{len(plan['keep'])} {scene['case_id']} {scene['split']}: "
                      f"{row['chunks']} чанков KEEP", flush=True)
        finally:
            card.close()
    finally:
        lock.release()


def dataset(args):
    plan, parent = load_plan()
    examples = []
    for r in plan["rescue"]:
        if kcf.sha256(r["shard"]) != r["sha256"]:
            raise SystemExit(f"{r['shard']}: шард спасения изменился")
        examples.append(r)
    for scene in plan["keep"]:
        examples.append(keep_example(keep_path(scene), plan, parent, scene))
    for split in ("train", "val"):
        for role in ("rescue", "keep"):
            group = [r for r in examples if (r["split"], r["role"]) == (split, role)]
            print(f"{split}/{role}: {len({r['case_id'] for r in group})} сцен, "
                  f"{len(group)} траекторий, {sum(r['chunks'] for r in group)} чанков")
    path = OUT / "dataset.json"
    pc.save_json(str(path), dict(protocol=PROTOCOL, plan=plan["sha256"],
                                task=pilot.TASK, scale_q=plan["scale_q"], examples=examples))
    print(f"Сохранено {path}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)
    sub.add_parser("prepare").set_defaults(handler=prepare)
    p = sub.add_parser("collect-keep")
    p.add_argument("--device", required=True)
    p.set_defaults(handler=collect_keep)
    sub.add_parser("dataset").set_defaults(handler=dataset)
    args = parser.parse_args()
    args.handler(args)


if __name__ == "__main__":
    main()
