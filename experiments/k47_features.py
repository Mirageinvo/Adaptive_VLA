#!/usr/bin/env python3
"""Общий кэш T32_s0 и аудит квантованных поправок K-47."""

import argparse
import json
from pathlib import Path
import time

import numpy as np

import k47_tokenizer as tok


EXPERT_AUDIT = tok.OUTPUT.with_name("audit_k9a_val.json")
CACHE = Path("data/k47/haar/v1/t32_s0.npz")
RESIDUAL_AUDIT = tok.OUTPUT.with_name("audit_residual.json")
SPLITS = ("train", "val")


def audit_rows(data, tasks, report):
    rows = tok.select_rows(data, tasks)
    added = tok.fill_val_from_k9a(rows, data, tasks, tok.load_k9a_val(data))
    if report["split"]["train_episode_holdout"] or added != report["split"]["k9a_val"]:
        raise SystemExit("состав val отличается от экспертного аудита K-47")
    order, labels, splits = [], [], []
    for split in SPLITS:
        for t, ids in rows[split].items():
            spec = dict(chunks=len(ids), episodes=len(np.unique(data["episode"][ids])))
            if not len(ids) or spec != report["counts"][split][str(t)]:
                raise SystemExit(f"{split}/t{t}: строки отличаются от экспертного аудита K-47")
            order.extend(ids)
            labels.extend([t] * len(ids))
            splits.extend([split] * len(ids))
    return dict(row=np.asarray(order), task=np.asarray(labels), split=np.asarray(splits))


def extract(data, selection, source, arm):
    import k20_data as d20

    commands, features = [], []
    total = len(selection["row"])
    start = time.perf_counter()
    for i, (row, t) in enumerate(zip(selection["row"], selection["task"]), 1):
        state = np.asarray(data["state8"][[row]], np.float64)
        batch = d20.prompt_batch(source["bar"], [np.array(data["IMG"][row], copy=True)],
                                 d20.norm_states(state), [str(data["task"][row])])
        step = int(data["step"][row])
        arm.begin(int(t), 0, int(data["episode"][row]))
        arm.call = step // tok.N
        command, rec = arm.decide(batch, int(data["pos_offset"][row]), state, step)
        commands.append(command)
        features.append(rec["S"])
        if i % 128 == 0 or i == total:
            print(f"Кэш T32 {i}/{total}, {(time.perf_counter() - start) / i:.3f} с/чанк",
                  flush=True)
    ids = selection["row"]
    return dict(selection, B=np.stack(commands).astype(np.float32),
                S=np.stack(features).astype(np.float32),
                A=data["act"][ids, :tok.N, :tok.CHANNELS],
                episode=data["episode"][ids], step=data["step"][ids],
                half=np.asarray(arm.half, np.float32), L=np.asarray(arm.L, np.float32),
                U=np.asarray(arm.U, np.float32))


def check_cache(cache):
    n = len(cache["row"])
    if cache["row"].shape != (n,) or len(np.unique(cache["row"])) != n:
        raise SystemExit("в кэше T32 повторяются строки K-21")
    shapes = dict(B=(n, tok.N, 7), A=(n, tok.N, tok.CHANNELS), task=(n,), split=(n,),
                  episode=(n,), step=(n,), half=(tok.CHANNELS,), L=(tok.CHANNELS,),
                  U=(tok.CHANNELS,))
    if cache["S"].ndim != 2 or cache["S"].shape[0] != n or not np.isfinite(cache["S"]).all():
        raise SystemExit("некорректные признаки T32 S")
    for key, shape in shapes.items():
        array = cache[key]
        if array.shape != shape or (key != "split" and not np.isfinite(array).all()):
            raise SystemExit(f"некорректный массив кэша T32 {key}")
    if (cache["half"] <= 0).any() or (cache["U"] <= cache["L"]).any():
        raise SystemExit("некорректные границы команд T32")
    train = cache["split"] == "train"
    val = cache["split"] == "val"
    if not (train | val).all() or np.intersect1d(cache["episode"][train], cache["episode"][val]).size:
        raise SystemExit("некорректный сплит эпизодов в кэше T32")
    if any(set(cache["task"][mask]) != set(tok.TASKS) for mask in (train, val)):
        raise SystemExit("в кэше T32 нужны все десять задач в train и val")


def read_cache(path):
    with np.load(path, allow_pickle=False) as npz:
        meta = json.loads(str(npz["meta"]))
        cache = {key: npz[key] for key in npz.files if key != "meta"}
    if meta.get("policy") != "T32_s0":
        raise SystemExit(f"{path}: ожидался кэш T32_s0")
    check_cache(cache)
    return cache, meta


def collect(args):
    import k21_data as d21
    import k32_protocol as p32
    import k36_protocol as p36
    import k37_confirm as kcf
    from k40b_eval_base import Card

    data = d21.load_prepared(require_teacher=False)
    prep = p36.load_prepare()
    base = p32.load_base()
    source = dict(k21_prep_id=d21.prep_id(data["prep_report"]),
                  k21_npz_sha1=data["prep_report"]["out"]["sha1"],
                  k32_base_sha1=p32.sha(p32.BASE),
                  k9a_npz_sha1=data["prep_report"]["inputs"]["cache"]["sha1"])
    report = p36.load_json(args.expert_audit)
    if (report.get("protocol") != "k47-haar-v1" or report["tasks"] != base["tasks"]
            or base["tasks"] != prep["k32_plan"]["tasks"]
            or any(report["source"].get(k) != v for k, v in source.items())):
        raise SystemExit("экспертный аудит K-47, подготовка K-21 и версия T32 расходятся")
    selection = audit_rows(data, base["tasks"], report)
    seed = prep["k32"]["seeds"]["0"]
    meta = dict(source, policy="T32_s0", expert_audit_sha1=p32.sha(args.expert_audit),
                k36_prepare_sha1=prep["sha1"], actor_hash=seed["T"]["actor_hash"],
                source_weights_hash=seed["source"]["weights_hash"], runner_sha1=p32.sha(__file__))
    lock = kcf.Lock(str(args.cache.with_suffix(".lock").resolve()), "кэш T32 для K-47", kcf.Busy)
    try:
        if args.cache.exists():
            old, previous = read_cache(args.cache)
            if previous != meta or any(not np.array_equal(old[k], v) for k, v in selection.items()):
                raise SystemExit(f"{args.cache}: кэш относится к другому аудиту или источнику T32")
            print(f"Кэш уже готов, {len(old['row'])} чанков. {args.cache}")
            return
        card = Card(args.device)
        try:
            card.kcf.bind_device(card.torch, card.idx, card.g)
            model, arm = card.source(prep, 0)
            cache = extract(data, selection, model, arm)
        finally:
            card.close()
        check_cache(cache)
        temp = args.cache.with_suffix(".tmp")
        with temp.open("wb") as file:
            np.savez(file, meta=np.array(json.dumps(meta, sort_keys=True)), **cache)
        temp.replace(args.cache)
        print(f"Сохранено {len(cache['row'])} чанков. {args.cache}")
    finally:
        lock.release()


def report_metrics(errors, task):
    by_task = {str(t): tok.mse(errors[task == t]) for t in tok.TASKS}
    macro = {key: np.sqrt(np.mean([m[key] for m in by_task.values()]))
             for key in ("command", "sum_2", "sum_4", "sum_8")}
    return dict(macro_rmse=macro, per_task_rmse={
        t: {k: np.sqrt(v) for k, v in m.items()} for t, m in by_task.items()})


def residual_metrics(cache):
    from k40b_train import compose_np

    train = cache["split"] == "train"
    val = ~train
    half, lo, hi = (cache[k] for k in ("half", "L", "U"))
    b, target, task = (cache[k][val] for k in ("B", "A", "task"))
    arm = cache["B"][..., :tok.CHANNELS]
    target_delta = (cache["A"].astype(np.float64) - arm) / half
    baseline = dict(method="T32", **report_metrics(b[..., :tok.CHANNELS] - target, task))

    def compose_arm(delta):
        return compose_np(b, delta, half, lo, hi)[..., :tok.CHANNELS]

    def command_mse(delta):
        return np.mean((compose_arm(delta) - target) ** 2, axis=(1, 2))

    results = []
    reconstructions = tok.reconstruction_suite(target_delta[train], target_delta[val],
                                                oracle_error=command_mse)
    for count, name, step, delta, mask_bits, _ in reconstructions:
        proposed = b[..., :tok.CHANNELS] + np.asarray(delta, np.float32) * half
        command = compose_arm(delta)
        results.append(dict(method=name, vectors=count,
                            bits=count * tok.CHANNELS * tok.BITS + mask_bits,
                            step=step.tolist(), clip_fraction=float(np.mean(command != proposed)),
                            before_clip=report_metrics(proposed - target, task),
                            **report_metrics(command - target, task)))
    return dict(baseline=baseline, methods=results,
                oracle_objective="per_chunk_command_mse_after_compose_in_codec_units")


def analyze(args):
    import k21_data as d21
    import k32_protocol as p32

    cache, meta = read_cache(args.cache)
    report = residual_metrics(cache)
    report.update(source=meta, cache_sha1=d21.sha_stream(args.cache),
                  expert_target="(A-B_arm)/half", summary_units="action_codec")
    baseline = report["baseline"]["macro_rmse"]["command"]
    print(f"T32, RMSE руки {baseline:.6f}. Метрики после compose, координаты кодека.")
    print("Oracle выбирает маску с наименьшим RMSE команды после compose для каждого чанка.")
    print(f"{'K':>2} {'метод':<13} {'биты':>5} {'RMSE':>10} {'Σ2':>10} {'Σ4':>10} "
          f"{'Σ8':>10} {'clip':>8}")
    for m in report["methods"]:
        rmse = " ".join(f"{m['macro_rmse'][k]:10.6f}" for k in ("command", "sum_2", "sum_4", "sum_8"))
        print(f"{m['vectors']:2} {m['method']:13} {m['bits']:5} {rmse} {m['clip_fraction']:8.2%}")
    p32.save_json(str(args.out), report)
    print(f"Сохранено {args.out}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)
    p = sub.add_parser("cache")
    p.add_argument("--device", required=True)
    p.add_argument("--expert-audit", type=Path, default=EXPERT_AUDIT)
    p.add_argument("--cache", type=Path, default=CACHE)
    p.set_defaults(handler=collect)
    p = sub.add_parser("audit-residual")
    p.add_argument("--cache", type=Path, default=CACHE)
    p.add_argument("--out", type=Path, default=RESIDUAL_AUDIT)
    p.set_defaults(handler=analyze)
    args = parser.parse_args()
    args.handler(args)


if __name__ == "__main__":
    main()
