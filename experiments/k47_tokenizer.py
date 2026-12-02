#!/usr/bin/env python3
"""K-47 v1. CPU-аудит восьмишагового токенайзера руки на K-21."""

import argparse
import hashlib
from itertools import combinations
from pathlib import Path

import numpy as np


N, CHANNELS = 8, 6
TASKS, BUDGETS, PREFIXES = range(10), (2, 4, 8), (2, 4, 8)
BITS, MASK_BITS, PERCENTILE = 6, 7, 99.5
MAX_CODE = (1 << (BITS - 1)) - 1
# Индекс 0 — среднее. Далее детали Хаара по уровням, слева направо.
INTERVALS = ((0, 8), (0, 4), (4, 8), (0, 2), (2, 4), (4, 6), (6, 8))
PARENT = (0, 0, 1, 1, 2, 2, 3, 3)
OUTPUT = Path("reports/k47/haar/v1/audit.json")
HOLDOUT_KEY = "k47-val-holdout-v1"


def haar_basis():
    basis = np.zeros((N, N))
    basis[0] = 1 / np.sqrt(N)
    for i, (start, end) in enumerate(INTERVALS, 1):
        middle = (start + end) // 2
        weight = 1 / np.sqrt(end - start)
        basis[i, start:middle] = weight
        basis[i, middle:end] = -weight
    return basis


def dct_basis():
    t = np.arange(N) + 0.5
    k = np.arange(N)[:, None]
    basis = np.sqrt(2 / N) * np.cos((np.pi / N) * k * t)
    basis[0] = 1 / np.sqrt(N)
    return basis


def encode(actions, basis):
    """NumPy или Torch, матрица базиса [8, 8] и команды [..., 8, 6]."""
    return basis @ actions


def decode(coefficients, basis):
    return basis.T @ coefficients


def legal_masks(kind, count):
    """Среднее обязательно. Маски упорядочены по индексам коэффициентов."""
    if kind not in ("haar", "dct") or not 1 <= count <= N:
        raise ValueError(f"неизвестный базис или бюджет {kind}/{count}")
    masks = []
    for indices in combinations(range(1, N), count - 1):
        kept = (0, *indices)
        if kind == "dct" or all(PARENT[i] in kept for i in indices):
            masks.append([i in kept for i in range(N)])
    return np.asarray(masks, dtype=bool)


def choose_mask(quantized, masks, target=None):
    """Энергия прогноза в политике, экономия квадрата ошибки при oracle."""
    score = quantized ** 2 if target is None else quantized * (2 * target - quantized)
    return masks[np.argmax(score.sum(axis=-1) @ masks.T, axis=-1)]


def quant_steps(train):
    mag = np.abs(train)
    limit = np.percentile(mag, PERCENTILE, axis=0)
    return np.where(limit == 0, mag.max(axis=0), limit) / MAX_CODE


def quantize(coefficients, step):
    """Симметричные целые коды. При нулевом шаге канал кодируется нулём."""
    scaled = np.divide(coefficients, step, out=np.zeros_like(coefficients), where=step > 0)
    codes = np.clip(np.rint(scaled), -MAX_CODE, MAX_CODE).astype(np.int8)
    return codes, codes * step


def select_rows(data, task_text):
    """Полные чанки задач LIBERO-Long по точным текстам K-32 и сплитам K-21."""
    texts = [task_text[str(t)] for t in TASKS]
    if len(set(texts)) != len(TASKS):
        raise SystemExit("закреплённые тексты задач K-32 повторяются")
    train, val = (np.asarray(data[key]) for key in ("train_rows", "val_rows"))
    episode = data["episode"]
    if np.intersect1d(episode[train], episode[val]).size:
        raise SystemExit("train/val пересекаются по исходным эпизодам")
    eligible = ((data["step"] >= 0) & (data["step"] % N == 0)
                & data["valid"][:, :N].all(axis=1))
    result = {}
    for split, rows in (("train", train), ("val", val)):
        rows = rows[eligible[rows]]
        tasks = data["task"][rows]
        result[split] = {t: rows[tasks == text] for t, text in enumerate(texts)}
    return result


def fill_val_by_episode(rows, episode):
    """Дополняет пустые задачи val целыми эпизодами исходного train."""
    train, val = rows["train"], rows["val"]
    held_out = {}
    for t, ids in train.items():
        if len(val[t]):
            continue
        candidates = np.unique(episode[ids]).tolist()
        if len(candidates) < 2:
            raise SystemExit(f"K-21 val/t{t}: для holdout нужно хотя бы два подходящих "
                             f"train-эпизода, есть {len(candidates)}")
        # ceil(N/5) оставляет хотя бы один train-эпизод при N >= 2.
        n = (len(candidates) + 4) // 5
        ranked = sorted(candidates, key=lambda e: hashlib.sha256(
            f"{HOLDOUT_KEY}|{t}|{e}".encode()).digest())
        held_out[str(t)] = ranked[:n]
        move = np.isin(episode[ids], ranked[:n])
        train[t], val[t] = ids[~move], ids[move]
    if np.intersect1d(episode[np.concatenate(list(train.values()))],
                      episode[np.concatenate(list(val.values()))]).size:
        raise SystemExit("train/val пересекаются по эпизодам после holdout")
    return held_out


def load_k9a_val(data):
    """Метки исходного val для тех же строк, что использовались в K-21."""
    import k21_data as d21

    source = data["prep_report"]["inputs"]["cache"]
    path = Path(source["path"])
    if not path.is_file() or d21.sha_stream(path) != source["sha1"]:
        raise SystemExit(f"{path}: кэш K-9a отсутствует или отличается от prepare K-21")
    n = len(data["episode"])
    with np.load(path, allow_pickle=False) as cache:
        if not {"episode", "step", "split"} <= set(cache.files):
            raise SystemExit(f"{path}: в кэше K-9a отсутствуют ключи строк или сплит")
        for key in ("episode", "step"):
            if not np.array_equal(cache[key][:n], data[key]):
                raise SystemExit(f"{path}: {key} кэша K-9a ≠ строкам K-21")
        split = cache["split"][:n]
    if split.shape != (n,):
        raise SystemExit(f"{path}: метки сплита K-9a не покрывают строки K-21")
    return split == "val"


def fill_val_from_k9a(rows, data, task_text, original_val):
    """Добавляет экспертные чанки K-9a только для пустых задач val."""
    # K-9a хранит только полные 20-шаговые окна; valid K-21 заполнялся
    # только для строк train/val_sel, поэтому здесь используем метки K-9a.
    episode, step = data["episode"], data["step"]
    train_episodes = episode[data["train_rows"]]
    eligible = original_val & ~np.isin(episode, train_episodes) & (step >= 0) & (step % N == 0)
    added = {}
    for t, ids in rows["val"].items():
        if len(ids):
            continue
        take = np.flatnonzero(eligible & (data["task"] == task_text[str(t)]))
        if len(take):
            rows["val"][t] = take
            added[str(t)] = dict(rows=take.tolist(), episodes=np.unique(episode[take]).tolist(),
                                 chunks=len(take))
    return added


def reconstruction_suite(train, val, *, oracle_error=None):
    """Шкалы по train. oracle_error принимает декодированные чанки и оценивает каждый."""
    coeff = {}
    for kind, basis in (("haar", haar_basis()), ("dct", dct_basis())):
        step = quant_steps(encode(train, basis))
        target = encode(val, basis)
        _, quantized = quantize(target, step)
        coeff[kind] = (basis, step, target, quantized)
    for count in BUDGETS:
        width = N // count
        train_means = train.reshape(-1, count, width, CHANNELS).mean(axis=2)
        val_means = val.reshape(-1, count, width, CHANNELS).mean(axis=2)
        step = quant_steps(train_means)
        _, q_means = quantize(val_means, step)
        yield count, "block_mean", step, np.repeat(q_means, width, axis=1), 0, 1
        for kind in ("dct", "haar"):
            basis, step, target, quantized = coeff[kind]
            fixed = np.arange(N) < count
            yield count, f"{kind}_fixed", step, decode(quantized * fixed[:, None], basis), 0, 1
            masks = legal_masks(kind, count)
            if oracle_error is None:
                best = choose_mask(quantized, masks, target=target)
            else:
                errors = [oracle_error(decode(quantized * mask[:, None], basis))
                          for mask in masks]
                best = masks[np.argmin(errors, axis=0)]
            # Один формат выбора у обоих базисов, даже у единственной маски Хаара при K=2.
            side = MASK_BITS if count < N else 0
            yield count, f"{kind}_oracle", step, decode(quantized * best[..., None], basis), side, len(masks)


def mse(errors):
    cumulative = np.cumsum(errors, axis=1)
    return dict(command=float(np.mean(errors ** 2)), **{
        f"sum_{k}": float(np.mean(cumulative[:, k - 1] ** 2)) for k in PREFIXES
    })


def audit_data(data, task_text, *, fill_missing_val=False, k9a_val=None):
    rows = select_rows(data, task_text)
    held_out = fill_val_by_episode(rows, data["episode"]) if fill_missing_val else {}
    added = fill_val_from_k9a(rows, data, task_text, k9a_val) if k9a_val is not None else {}
    missing = [f"{split}/t{t}" for split, by_task in rows.items()
               for t, ids in by_task.items() if not len(ids)]
    if missing:
        raise SystemExit("K-21: нет действительных восьмишаговых чанков в " + ", ".join(missing))
    train = data["act"][np.concatenate(list(rows["train"].values())), :N, :CHANNELS].astype(np.float64)
    val = data["act"][np.concatenate(list(rows["val"].values())), :N, :CHANNELS].astype(np.float64)
    if not np.isfinite(train).all() or not np.isfinite(val).all():
        raise SystemExit("команды K-21 содержат неконечные значения")
    counts = {split: {str(t): dict(chunks=len(ids), episodes=len(np.unique(data["episode"][ids])))
                      for t, ids in by_task.items()} for split, by_task in rows.items()}
    offsets = np.cumsum([len(ids) for ids in rows["val"].values()])[:-1]
    metrics = []
    for count, name, step, decoded, side, n_masks in reconstruction_suite(train, val):
        per_task_mse = {str(t): mse(error) for t, error in
                        zip(TASKS, np.split(decoded - val, offsets))}
        by_task = {t: {key: np.sqrt(value) for key, value in score.items()}
                   for t, score in per_task_mse.items()}
        macro = {key: np.sqrt(np.mean([score[key] for score in per_task_mse.values()]))
                 for key in next(iter(per_task_mse.values()))}
        payload = count * CHANNELS * BITS
        metrics.append(dict(vectors=count, method=name, payload_bits=payload,
                            mask_bits=side, bits=payload + side, legal_masks=n_masks,
                            step=step.tolist(), macro_rmse=macro, per_task_rmse=by_task))
    return dict(tasks=task_text, counts=counts, val_macro_tasks=list(TASKS),
                split=dict(source="k21", train_episode_holdout=held_out, k9a_val=added),
                quantization=dict(bits=BITS, max_code=MAX_CODE, percentile=PERCENTILE,
                                  calibration="pooled_train", zero_percentile="max_abs_train",
                                  zero_step="zero_code"),
                metrics=metrics)


def print_audit(report):
    counts = report["counts"]
    if held_out := report["split"]["train_episode_holdout"]:
        print("Перенесено эпизодов из train в val")
        print("  " + "  ".join(f"t{t} {len(eps)}" for t, eps in held_out.items()))
    if added := report["split"]["k9a_val"]:
        print("Добавлены экспертные данные из val K-9a")
        for t, entry in added.items():
            print(f"  t{t}  {len(entry['episodes'])} эпизодов, {entry['chunks']} чанков")
    print(f"Покрытие train и val {len(report['val_macro_tasks'])}/{len(TASKS)}. Чанки по задачам.")
    print("  " + "  ".join(f"t{t} {counts['train'][str(t)]['chunks']}/"
                          f"{counts['val'][str(t)]['chunks']}" for t in TASKS))
    print("RMSE в координатах кодека. Все задачи имеют равный вес. Σk — RMSE суммы первых k команд.")
    print(f"{'K':>2} {'метод':<13} {'биты':>5} {'RMSE':>10} {'Σ2':>10} {'Σ4':>10} {'Σ8':>10}")
    for row in report["metrics"]:
        m = row["macro_rmse"]
        err = " ".join(f"{m[key]:10.6f}" for key in ("command", "sum_2", "sum_4", "sum_8"))
        print(f"{row['vectors']:2} {row['method']:13} {row['bits']:5} {err}")
    at_four = {r["method"]: r["per_task_rmse"] for r in report["metrics"] if r["vectors"] == 4}
    print("RMSE команд по задачам, K=4. Подробные метрики для всех бюджетов в JSON.")
    print("      " + " ".join(f"{name:>13}" for name in at_four))
    for t in TASKS:
        print(f"t{t:<4} " + " ".join(f"{m[str(t)]['command']:13.6f}" for m in at_four.values()))


def audit(out, *, fill_missing_val=False, use_k9a_val=False):
    import k21_data as d21
    import k32_protocol as p32

    data = d21.load_prepared(require_teacher=False)
    base = p32.load_base()
    k9a_val = load_k9a_val(data) if use_k9a_val else None
    report = audit_data(data, base["tasks"], fill_missing_val=fill_missing_val, k9a_val=k9a_val)
    report.update(protocol="k47-haar-v1", source=dict(
        k21_prep_id=d21.prep_id(data["prep_report"]),
        k21_npz_sha1=data["prep_report"]["out"]["sha1"],
        k32_base_sha1=p32.sha(p32.BASE), runner_sha1=p32.sha(__file__)))
    if use_k9a_val:
        report["source"]["k9a_npz_sha1"] = data["prep_report"]["inputs"]["cache"]["sha1"]
    print_audit(report)
    if out is None:
        if use_k9a_val:
            out = OUTPUT.with_name("audit_k9a_val.json")
        else:
            out = OUTPUT.with_name("audit_holdout.json") if fill_missing_val else OUTPUT
    p32.save_json(str(out), report)
    print(f"Сохранено {out}")


def selftest():
    x = np.random.default_rng(47).normal(size=(12, N, CHANNELS))
    haar, dct = haar_basis(), dct_basis()
    for basis in (haar, dct):
        np.testing.assert_allclose(basis @ basis.T, np.eye(N), atol=1e-14)
        np.testing.assert_allclose(decode(encode(x, basis), basis), x, atol=1e-14)
    for i, (start, end) in enumerate(INTERVALS, 1):
        c = np.zeros((N, CHANNELS))
        c[i] = 1
        change = decode(c, haar)
        np.testing.assert_array_equal(change[:start], 0)
        np.testing.assert_array_equal(change[end:], 0)
        np.testing.assert_allclose(change[start:end].sum(axis=0), 0, atol=1e-14)
    pairs = np.repeat(x.reshape(-1, 4, 2, CHANNELS).mean(axis=2), 2, axis=1)
    c = encode(x, haar)
    c[:, 4:] = 0
    np.testing.assert_allclose(decode(c, haar), pairs, atol=1e-14)
    codes, q_zero = quantize(np.zeros((N, CHANNELS)), quant_steps(np.zeros_like(x)))
    np.testing.assert_array_equal(codes, 0)
    np.testing.assert_array_equal(q_zero, 0)
    sparse = np.zeros((2000, N, CHANNELS))
    sparse[-4:, 4, 0] = [-2, -1, 1, 2]
    step = quant_steps(sparse)
    assert step[4, 0] == 2 / MAX_CODE and np.count_nonzero(step) == 1
    codes, _ = quantize(sparse, step)
    np.testing.assert_array_equal(codes[-4:, 4, 0], [-MAX_CODE, -16, 16, MAX_CODE])
    signed, _ = quantize(np.array([-1e4, -1.5, 0, 1.5, 1e4]), np.ones(5))
    np.testing.assert_array_equal(signed, [-MAX_CODE, -2, 0, 2, MAX_CODE])
    for kind, basis, expected in (("haar", haar, (1, 5, 1)), ("dct", dct, (7, 35, 1))):
        c = encode(x, basis)
        _, q = quantize(c, quant_steps(c[:6]))
        for count, n_masks in zip(BUDGETS, expected):
            masks = legal_masks(kind, count)
            assert masks.shape == (n_masks, N) and masks[:, 0].all()
            np.testing.assert_array_equal(masks.sum(axis=1), count)
            np.testing.assert_array_equal(choose_mask(np.zeros_like(q[:1]), masks)[0], masks[0])
            best = choose_mask(q, masks, target=c)
            got = ((decode(q * best[..., None], basis) - x) ** 2).sum(axis=(1, 2))
            oracle = ((decode(q[:, None] * masks[None, ..., None], basis) -
                       x[:, None]) ** 2).sum(axis=(2, 3)).min(axis=1)
            np.testing.assert_allclose(got, oracle, atol=1e-14)
    print("Самопроверки K-47 пройдены: восстановление, локальность, ноль, маски и oracle.")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)
    sub.add_parser("selftest")
    p = sub.add_parser("audit")
    mode = p.add_mutually_exclusive_group()
    mode.add_argument("--fill-missing-val", action="store_true",
                      help="перенести по хешу 20%% train-эпизодов в val для задач без полных val-чанков")
    mode.add_argument("--use-k9a-val", action="store_true",
                      help="добавить полные экспертные чанки из исходного val K-9a")
    p.add_argument("--out", type=Path)
    args = parser.parse_args()
    if args.command == "selftest":
        selftest()
    else:
        audit(args.out, fill_missing_val=args.fill_missing_val, use_k9a_val=args.use_k9a_val)


if __name__ == "__main__":
    main()
