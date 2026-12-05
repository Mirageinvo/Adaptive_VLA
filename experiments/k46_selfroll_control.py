#!/usr/bin/env python3
"""K-46: контроль с выбором собственных продолжений без учёта исхода."""

import argparse
from collections import defaultdict
import hashlib
from pathlib import Path

import numpy as np
import torch

import k36_protocol as pc
import k37_confirm as kcf
from k40b_eval_base import Card
import k46_selfroll as raw
import k46_selfroll_eval as pilot
import k46_selfroll_fit as fit
import k48_train as shared
import k49_actor_fit as index


PROTOCOL = "k46-selfroll-random-control-v1"
POLICY = "KEEP_random"
DATA, OUT = fit.DATA / "random_control", fit.OUT / "random_control"
SELECTION, CACHE = OUT / "selection.json", DATA / "context.npz"
REPORT, CHECKPOINT = OUT / "train.json", DATA / "readout.pt"


def code_shas():
    return fit.code_shas() | index.code_shas() | {Path(__file__).name: kcf.sha256(__file__)}


def choose_controls(examples, rows):
    original, candidates = defaultdict(dict), defaultdict(dict)
    for row in examples:
        if (row["role"], row["split"]) == ("rescue", "train"):
            case, rep = row["case_id"], row["replica"]
            if rep in original[case]:
                raise SystemExit(f"{case}: повтор спасения в исходном пакете")
            original[case][rep] = row
    for row in rows:
        case, rep = row["case_id"], row["replica"]
        if case not in original:
            continue
        if row["keep"] or row["split"] != "train" or rep in candidates[case]:
            raise SystemExit(f"{case}: неверный индекс реплик train")
        candidates[case][rep] = row
    if not original:
        raise SystemExit("нет сцен для контроля K-46")
    selected, per_case = [], []
    for case, rescued in sorted(original.items()):
        pool = candidates[case]
        if set(pool) != set(range(index.N_REPLICA)):
            raise SystemExit(f"{case}: нужны все четыре реплики")
        # Ранжирование получает только case_id и номер реплики.
        ranking = sorted(pool, key=lambda r: hashlib.sha256(f"{PROTOCOL}|{case}|{r}".encode()).digest())
        chosen = ranking[:len(rescued)]
        if (set(rescued) != {r for r, row in pool.items() if row["success"]}
                or any(row["sha256"] != pool[r]["sha256"] for r, row in rescued.items())):
            raise SystemExit(f"{case}: исходные спасения расходятся с индексом")
        selected.extend(pool[r] for r in sorted(chosen))
        per_case.append(dict(case_id=case, reference=sorted(rescued), random=sorted(chosen),
                             successful=sum(pool[r]["success"] for r in chosen),
                             overlap=len(set(chosen) & rescued.keys())))
    return selected, per_case


def pin(files):
    return {str(path): kcf.sha256(path) for path in files}


def verify_files(files):
    if any(kcf.sha256(path) != digest for path, digest in files.items()):
        raise SystemExit("закреплённые входы K-46 random control изменились")


def load_selection():
    doc = pc.load_json(SELECTION)
    if (doc["sha256"] != kcf.canon_sha({k: v for k, v in doc.items() if k != "sha256"})
            or doc["protocol"] != PROTOCOL or doc["code"] != code_shas()):
        raise SystemExit("план выбора реплик K-46 изменился")
    verify_files(doc["files"])
    return doc


def select_inputs(prep):
    identity, _ = pilot.projections(prep)
    path = fit.DATA / "context.npz"
    if kcf.sha256(path) != identity["cache_sha256"]:
        raise SystemExit("исходный кэш K-46 изменился")
    meta, arrays = fit.read_cache(path)
    bundle_path = shared.BUNDLE / "manifest.json"
    bundle = shared.checked_json(bundle_path)
    fields = ("case_id", "role", "split", "file")
    if (bundle["sha256"] != identity["bundle"] or meta["input"]["bundle"] != bundle["sha256"]
            or meta["bounds"] != identity["bounds"] or meta["excluded_c2"] != identity["excluded_c2"]
            or len(meta["examples"]) != len(bundle["examples"])):
        raise SystemExit("кэш и исходный пакет K-46 расходятся")
    cached, cursor = {}, 0
    for example, row in zip(meta["examples"], bundle["examples"]):
        stop = cursor + row["chunks"]
        if (any(example[k] != row[k] for k in fields) or row["file"] in cached
                or example["start"] != cursor or example["stop"] != stop or stop <= cursor):
            raise SystemExit("границы траекторий исходного кэша K-46 некорректны")
        cached[row["file"]] = (example, {k: v[cursor:stop] for k, v in arrays.items()})
        cursor = stop
    if cursor != len(arrays["k"]):
        raise SystemExit("траектории не покрывают исходный кэш K-46")
    plan = index.load_plan()
    if plan["source"] != identity["source"] or plan["split"] != bundle["k46_plan"]:
        raise SystemExit("индекс реплик относится к другой T32 или сплиту K-46")
    rows, per_case = choose_controls(bundle["examples"], plan["rows"])
    doc = dict(protocol=PROTOCOL, code=code_shas(), source=identity["source"], rows=rows,
               scenes=per_case, total=len(rows), successful=sum(r["success"] for r in rows),
               overlap=sum(s["overlap"] for s in per_case),
               files=pin((path, bundle_path, fit.REPORT, fit.CHECKPOINT, index.OUT / "plan.json")))
    doc["sha256"] = kcf.canon_sha(doc)
    training_files = {(r["case_id"], r["replica"]): r["file"] for r in bundle["examples"]
                      if (r["role"], r["split"]) == ("rescue", "train")}
    return doc, meta, cached, training_files, plan


def cache(args):
    lock = kcf.Lock(str(DATA / ".cache.lock"), "контроль выбора суффиксов K-46", kcf.Busy)
    try:
        if CACHE.exists():
            plan = load_selection()
            meta, _ = fit.read_cache(CACHE)
            if meta["selection"] != plan["sha256"]:
                raise SystemExit("кэш относится к другому выбору реплик")
            print(f"{CACHE}: кэш уже собран")
            return
        prep = pc.load_prepare()
        plan, meta, cached, training_files, index_plan = select_inputs(prep)
        if SELECTION.exists() and load_selection() != plan:
            raise SystemExit("реплики контроля уже закреплены")
        if not SELECTION.exists():
            pc.save_json(str(SELECTION), plan)
        print(f"Выбрано {plan['total']} суффиксов с {len(plan['scenes'])} сцен, "
              f"успешных {plan['successful']}, общих с KEEP_rescue {plan['overlap']}", flush=True)
        replaced = set(training_files.values())
        retained = [v for file, v in cached.items() if file not in replaced]
        fresh = cache_controls(args, prep, plan, meta, cached, training_files, index_plan)
        pieces = retained + fresh
        rows, offset = [], 0
        for row, arrays in pieces:
            n = len(arrays["k"])
            rows.append(dict(row, start=offset, stop=offset + n))
            offset += n
        shared.save_context(CACHE, dict(selection=plan["sha256"], examples=rows,
                                        bounds=meta["bounds"], excluded_c2=meta["excluded_c2"]),
                            {k: np.concatenate([a[k] for _, a in pieces]) for k in fit.KEYS})
        print(f"{CACHE}: {offset} чанков")
    finally:
        lock.release()


def cache_controls(args, prep, plan, meta, cached, training_files, index_plan):
    fresh, pending = {}, []
    for row in plan["rows"]:
        key = row["case_id"], row["replica"]
        if key in training_files:
            fresh[key] = cached[training_files[key]]
        else:
            pending.append(row)
    if pending:
        shards = index.Shards(index_plan)
        card = Card(args.device)
        try:
            card.kcf.bind_device(torch, card.idx, card.g)
            source, base = card.source(prep, fit.SEED)
            io, arm = source["io"], fit.LeafArm(base)
            if (not np.array_equal(io.inp.max_act_q, plan["source"]["scale_q"])
                    or [v.tolist() for v in arm.action_bounds] != meta["bounds"]):
                raise SystemExit("масштабирование или границы отличаются от исходного K-46")
            for i, row in enumerate(pending, 1):
                case, rep = row["case_id"], row["replica"]
                work = DATA / "work" / case / f"r{rep}.npz"
                key = dict(selection=plan["sha256"], shard=row["sha256"], fork=row["fork_sha256"])
                if work.exists():
                    saved, arrays = fit.read_cache(work)
                    if saved != key:
                        raise SystemExit(f"{work}: кэш относится к другой реплике")
                    verify_files({row["path"]: row["sha256"],
                                  str(raw.fork_file(Path(row["path"]).parent)): row["fork_sha256"]})
                else:
                    _, recorded = shards.read(row)
                    arrays = fit.cache_example(arm, io, row, recorded)
                    shared.save_context(work, key, arrays)
                example = dict(case_id=case, role="rescue", split="train", file=row["path"])
                fresh[case, rep] = example, arrays
                print(f"{i}/{len(pending)} {case} r{rep}: {len(arrays['k'])} чанков", flush=True)
        finally:
            card.close()
    # Порядок реплик внутри сцены определяет соответствие RNG и суффикса в fit.fit.
    return [fresh[row["case_id"], row["replica"]] for row in plan["rows"]]


def train(_args):
    lock = kcf.Lock(str(OUT / ".train.lock"), "обучение контроля K-46", kcf.Busy)
    try:
        plan = load_selection()
        meta, arrays = fit.read_cache(CACHE)
        if meta["selection"] != plan["sha256"]:
            raise SystemExit("кэш относится к другому выбору реплик")
        identity = dict(selection=plan["sha256"], protocol=PROTOCOL, source=plan["source"],
                        files=pin((SELECTION, CACHE, fit.CHECKPOINT)), steps=fit.STEPS, lr=fit.LR)
        if REPORT.exists():
            saved, _ = projection(identity["source"])
            if saved != identity:
                raise SystemExit("контроль K-46 уже обучен на другом кэше")
            print(f"{CHECKPOINT}: обучение уже завершено")
            return
        weights, result = fit.fit(meta, arrays)
        shared.save_torch(CHECKPOINT, dict(input=identity, projection=weights["KEEP_rescue"]))
        pc.save_json(str(REPORT), dict(input=identity, checkpoint_sha256=kcf.sha256(CHECKPOINT),
                                    validation={POLICY: result["KEEP_rescue"], "T32": result["T32"]}))
        print(f"{POLICY}: {result['KEEP_rescue']}. Сохранён {CHECKPOINT}")
    finally:
        lock.release()


def projection(source):
    plan = load_selection()
    report = pc.load_json(REPORT)
    if report["checkpoint_sha256"] != kcf.sha256(CHECKPOINT):
        raise SystemExit("чекпойнт контроля K-46 изменился")
    saved = torch.load(CHECKPOINT, map_location="cpu", weights_only=True)
    identity, weight = saved["input"], saved["projection"]
    if (identity != report["input"] or identity["protocol"] != PROTOCOL
            or identity["selection"] != plan["sha256"] or identity["source"] != source
            or (identity["steps"], identity["lr"]) != (fit.STEPS, fit.LR)
            or weight.ndim != 2 or weight.shape[0] != 6 or not torch.isfinite(weight).all()):
        raise SystemExit("контроль K-46 не соответствует отчёту, источнику или бюджету обучения")
    verify_files(identity["files"])
    return identity, weight


def main():
    p = argparse.ArgumentParser(description=__doc__)
    sub = p.add_subparsers(dest="command", required=True)
    cmd = sub.add_parser("cache")
    cmd.add_argument("--device", required=True)
    cmd.set_defaults(handler=cache)
    sub.add_parser("train").set_defaults(handler=train)
    args = p.parse_args()
    args.handler(args)


if __name__ == "__main__":
    main()
