#!/usr/bin/env python3
"""K-46: 76 продолжений на 19 архивных провалах вне пилота и smoke."""

import argparse
from collections import Counter
from pathlib import Path
import socket

import numpy as np

import k36_protocol as pc
import k37_confirm as kcf
import k46_selfroll as pilot
from k40b_eval_base import Card


PROTOCOL = "k46-selfroll-expand-v1"
OUT = Path("reports/k46/selfroll/expand_v1")
DATA = Path("data/k46/selfroll/expand_v1")
N_SCENES = 19


def pilot_result(parent):
    path = pilot.OUT / "analysis.json"
    result = pc.load_json(path)
    if (result.get("plan") != parent["sha256"] or result.get("decision") != "expand_train"
            or result["X"] < 6):
        raise SystemExit("нужен завершённый пилот K-46 с решением expand_train")
    return result, kcf.sha256(path)


def remaining_scenes(parent, audit, jobs):
    original, smoke, available = pilot.select_scenes(audit, jobs)
    want_pilot = [{k: v for k, v in scene.items() if k != "keep_actions_sha1"}
                  for scene in parent["pilot"]]
    want_smoke = [{k: v for k, v in scene.items() if k != "keep_actions_sha1"}
                  for scene in parent["smoke"]]
    if original != want_pilot or smoke != want_smoke or available != parent["availability"]:
        raise SystemExit("аудит и архив дают другой состав пилота K-46")
    excluded = {s["case_id"] for s in original + smoke}
    old_keys = {key for s in original + smoke for key in s["rng"]}
    by_eid = {j["want"]["eid"]: j for j in jobs}
    scenes = []
    for row in sorted(audit["rows"], key=lambda r: r["case_id"]):
        tau, case = row["handoff"]["tau"], row["case_id"]
        if row["seed"] != pilot.SEED or row["success"] or tau is None or case in excluded:
            continue
        job = by_eid[row["eid"]]
        want = job["want"]
        scenes.append(dict(eid=row["eid"], case_id=case, reset_id=want["reset_id"],
                           tau=tau, task=pilot.TASK, keep=False, keep_steps=row["steps"],
                           npz_sha1=job["npz_sha1"], archive_part=job["part"], want=want,
                           rng=[pilot.rng_episode(case, r) for r in parent["replicas"]]))
    keys = [key for s in scenes for key in s["rng"]]
    if (len(scenes) != N_SCENES or len({s["case_id"] for s in scenes}) != N_SCENES
            or len(keys) != len(set(keys)) or old_keys.intersection(keys)):
        raise SystemExit(f"ожидались {N_SCENES} новых провалов с уникальными RNG, найдено {len(scenes)}")
    return scenes


def prepare(args):
    from k42_audit import archive_jobs

    parent = pilot.load_plan()
    _, analysis_sha = pilot_result(parent)
    pilot.load_inputs(parent)
    audit = pc.load_json(parent["audit"])
    scenes = remaining_scenes(parent, audit, archive_jobs(Path(parent["archive"])))
    for scene in scenes:
        summary, _ = pilot.read_reference(parent["archive"], scene)
        scene["keep_actions_sha1"] = summary["actions_sha1"]
    plan = dict(protocol=PROTOCOL, parent_plan=parent["sha256"], pilot_analysis_sha256=analysis_sha,
                code_sha256=kcf.sha256(__file__), scale_q=parent["scale_q"],
                replicas=parent["replicas"], scenes=scenes)
    plan["sha256"] = kcf.canon_sha(plan)
    path = OUT / "plan.json"
    if path.exists():
        if pc.load_json(path) != plan:
            raise SystemExit(f"{path}: расширение уже закреплено с другим составом")
    else:
        pc.save_json(str(path), plan)
    tau = [s["tau"] for s in scenes]
    print(f"{path} SHA {plan['sha256']}")
    print(f"{len(scenes)} новых провалов, {len(scenes) * len(plan['replicas'])} реплик. "
          f"tau min/median/max {min(tau)}/{np.median(tau):g}/{max(tau)}")
    print("Сцены " + ", ".join(s["case_id"] for s in scenes))


def load_plans():
    parent = pilot.load_plan()
    result, analysis_sha = pilot_result(parent)
    plan = pc.load_json(OUT / "plan.json")
    if (plan.get("protocol") != PROTOCOL or plan["parent_plan"] != parent["sha256"]
            or plan["pilot_analysis_sha256"] != analysis_sha
            or plan["code_sha256"] != kcf.sha256(__file__)
            or kcf.canon_sha({k: v for k, v in plan.items() if k != "sha256"}) != plan["sha256"]):
        raise SystemExit("план расширения, код или результаты пилота расходятся")
    return plan, parent, result


def admission(card, parent):
    path = pilot.admission_path(card)
    if not path.is_file():
        raise SystemExit(f"нет допуска {path}, сначала smoke основного K-46 на {card.device}")
    admitted = pc.load_json(path)
    if (admitted.get("admitted") is not True or admitted.get("plan") != parent["sha256"]
            or admitted.get("device_uuid") != card.g["uuid"]
            or admitted.get("host") != socket.gethostname()
            or admitted.get("env") != card.kcf.env_versions()):
        raise SystemExit("нужен успешный smoke основного K-46 на этой карте и в этой среде")
    return admitted


def collect(args):
    plan, parent, _ = load_plans()
    k36 = pilot.load_inputs(parent)
    lock = kcf.Lock(str(DATA / ".lock"), "расширение K-46", kcf.Busy)
    try:
        card = Card(args.device)
        try:
            permit = admission(card, parent)
            sim, io, arm = pilot.open_sim(card, k36)
            total = len(plan["scenes"]) * len(plan["replicas"])
            done = 0
            for scene in plan["scenes"]:
                summary, actions = pilot.read_reference(parent["archive"], scene)
                root = DATA / scene["case_id"]
                fp = pilot.fork_file(root)
                if fp.exists():
                    fork = pilot.load_fork(plan, scene, fp)
                else:
                    obs_hash, seconds = pilot.deterministic_fork(sim, io, arm, scene, summary, actions)
                    fork = pilot.fork_record(plan, scene, summary, actions, obs_hash, seconds)
                    pc.save_json(str(fp), fork)
                for replica in plan["replicas"]:
                    path = root / f"r{replica}.npz"
                    done += 1
                    if path.exists():
                        pilot.read_shard(path, plan, scene, replica, fork)
                        print(f"{done}/{total} {scene['case_id']} r{replica} уже сохранена", flush=True)
                        continue
                    kcf.check_disk(str(DATA), permit["max_shard_bytes"] / 2**30)
                    meta, arrays = pilot.replica_data(sim, io, arm, scene, summary, actions,
                                                      replica, fork["hash"])
                    meta["plan"] = plan["sha256"]
                    pilot.save_shard(path, meta, arrays)
                    print(f"{done}/{total} {scene['case_id']} r{replica}: "
                          f"успех {int(meta['summary']['success'])}, "
                          f"суффикс {meta['summary']['steps'] - scene['tau']}", flush=True)
        finally:
            card.close()
    finally:
        lock.release()


def example(path, plan, meta):
    return dict(case_id=meta["case_id"], replica=meta["replica"], tau=meta["tau"],
                steps=meta["summary"]["steps"] - meta["tau"], plan=plan["sha256"],
                shard=str(path), sha256=kcf.sha256(path))


def pilot_successes(parent, result):
    by_case = {s["case_id"]: s for s in parent["pilot"] if not s["keep"]}
    saved = []
    for row in result["rows"]:
        if row["keep"] or not any(rep["success"] for rep in row["replicas"]):
            continue
        scene = by_case[row["case_id"]]
        root = pilot.pilot_dir(scene)
        fork = pilot.load_fork(parent, scene, pilot.fork_file(root))
        for rep in row["replicas"]:
            if not rep["success"]:
                continue
            path = root / f"r{rep['replica']}.npz"
            meta, _ = pilot.read_shard(path, parent, scene, rep["replica"], fork)
            if not meta["summary"]["success"] or meta["suffix_sha1"] != rep["suffix_sha1"]:
                raise SystemExit(f"{path}: исход или суффикс расходится с анализом пилота")
            saved.append(example(path, parent, meta))
    if len(saved) != result["Y"] or len({r["case_id"] for r in saved}) != result["X"]:
        raise SystemExit("спасения в манифесте расходятся со сводкой пилота")
    return saved


def analyze(args):
    plan, parent, pilot_report = load_plans()
    expected = {DATA / s["case_id"] / f"r{r}.npz"
                for s in plan["scenes"] for r in plan["replicas"]}
    actual = {p for p in DATA.glob("*/r*.npz") if p.is_file()}
    if extra := actual - expected:
        raise SystemExit(f"лишний шард расширения {min(extra)}")
    if actual != expected:
        raise SystemExit(f"сохранено {len(actual)}/{len(expected)} реплик")
    hist = Counter()
    rows, saved = [], []
    for scene in plan["scenes"]:
        root = DATA / scene["case_id"]
        fork = pilot.load_fork(plan, scene, pilot.fork_file(root))
        results = []
        for replica in plan["replicas"]:
            path = root / f"r{replica}.npz"
            meta, _ = pilot.read_shard(path, plan, scene, replica, fork)
            success = meta["summary"]["success"]
            results.append(dict(replica=replica, success=success, suffix_sha1=meta["suffix_sha1"]))
            if success:
                saved.append(example(path, plan, meta))
        hist[sum(r["success"] for r in results)] += 1
        rows.append(dict(case_id=scene["case_id"], tau=scene["tau"], replicas=results))
    x, y = len(rows) - hist[0], len(saved)
    old = pilot_successes(parent, pilot_report)
    report = dict(plan=plan["sha256"], parent_plan=parent["sha256"],
                  X=x, Y=y, histogram=[hist[i] for i in range(len(plan["replicas"]) + 1)],
                  combined_X=x + pilot_report["X"], combined_Y=y + pilot_report["Y"],
                  rows=rows, training_successes=old + saved)
    path = OUT / "analysis.json"
    pc.save_json(str(path), report)
    print(f"Расширение: спасены {x}/{len(rows)} сцен, успешных продолжений {y}/{len(expected)}. "
          f"0/4…4/4: {report['histogram']}")
    print(f"Вместе с пилотом: {report['combined_X']} разных спасённых сцен, "
          f"{report['combined_Y']} успешных продолжений. Сохранено {path}")


def main():
    p = argparse.ArgumentParser(description=__doc__)
    sub = p.add_subparsers(dest="command", required=True)
    sub.add_parser("prepare").set_defaults(handler=prepare)
    collect_parser = sub.add_parser("collect")
    collect_parser.add_argument("--device", required=True)
    collect_parser.set_defaults(handler=collect)
    sub.add_parser("analyze").set_defaults(handler=analyze)
    args = p.parse_args()
    args.handler(args)


if __name__ == "__main__":
    main()
