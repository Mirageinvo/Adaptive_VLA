#!/usr/bin/env python3
"""CPU-анализ пар K-45 без изменения весов и без раскаток."""

import argparse
from pathlib import Path

import numpy as np

import k36_protocol as pc
import k44_level as k44
from k45_generator_probe import EXP, PREVIEW_PER_TASK, perturbation


N_FOLDS = 4
OUTCOMES = ("keep", "plus", "minus")


def load_rows(path):
    if not path.name.startswith("train_"):
        raise SystemExit("нужен полный отчёт train_GPU-*.json")
    probe_path = path.with_name(path.name.removeprefix("train_"))
    report, probe = pc.load_json(path), pc.load_json(probe_path)
    if (probe.get("protocol") != EXP or report.get("probe_sha256") != k44.sha256(probe_path)
            or str(report.get("sigma")) not in probe["scales"]
            or report.get("n_per_task") != k44.PER_TASK):
        raise SystemExit("отчёт не соответствует закреплённой пробе K-45")

    scenes, outcomes = probe["train"], report["rows"]
    expected = k44.PER_TASK * len(k44.TASKS)
    if (len(scenes) != expected or len({s["case_id"] for s in scenes}) != expected
            or set(outcomes) != {s["eid"] for s in scenes}):
        raise SystemExit(f"нужен полный отчёт по {expected} закреплённым физическим сценам")
    preview_path = path.with_name(f"pairs_{probe_path.name}")
    if report.get("preview_sha256") != k44.sha256(preview_path):
        raise SystemExit(f"{preview_path}: SHA первых 24 сцен не совпадает с полным отчётом")
    preview = pc.load_json(preview_path)
    if (preview.get("n_per_task") != PREVIEW_PER_TASK
            or any(preview.get(key) != report[key] for key in ("probe_sha256", "sigma"))):
        raise SystemExit(f"{preview_path}: первые 24 сцены относятся к другой пробе или sigma")
    preview_ids = set()
    rows = []
    for task in k44.TASKS:
        cohort = [s for s in scenes if s["task"] == task]
        if len(cohort) != k44.PER_TASK:
            raise SystemExit(f"t{task}: неверное число сцен")
        for rank, scene in enumerate(cohort):
            eid, case_id = scene["eid"], scene["case_id"]
            r = outcomes[eid]
            if rank < PREVIEW_PER_TASK:
                preview_ids.add(eid)
                if r != preview["rows"].get(eid):
                    raise SystemExit(f"{eid}: запись расходится с первыми 24 сценами")
            if (any(r.get(key) != scene[key] for key in ("task", "tau", "active"))
                    or any(not isinstance(r.get(key), bool) for key in OUTCOMES)):
                raise SystemExit(f"{eid}: запись не соответствует плану или нет исхода")
            delta = int(r["plus"]) - int(r["minus"])
            e = np.zeros(6)
            if scene["active"]:
                e = np.asarray(r.get("e"), dtype=np.float64)
                if not np.array_equal(e, perturbation(case_id).astype(np.float64)):
                    raise SystemExit(f"{eid}: направление возмущения ≠ закреплённому")
                if not isinstance(r.get("duplicate_pair"), bool) or (r["duplicate_pair"] and delta):
                    raise SystemExit(f"{eid}: некорректная запись о совпадении команд")
            elif any(r[key] != r["keep"] for key in ("plus", "minus")):
                raise SystemExit(f"{eid}: на неактивной сцене исход изменился")
            rows.append(dict(r, eid=eid, case_id=case_id, fold=rank % N_FOLDS,
                             e=e, delta=delta))
    if set(preview["rows"]) != preview_ids:
        raise SystemExit(f"{preview_path}: набор исходных сцен отличается от закреплённых первых 24")
    return rows, report


def counts(rows):
    active = [r for r in rows if r["active"]]
    fail = [r for r in active if not r["keep"]]
    success = [r for r in active if r["keep"]]
    contrasts = {}
    for branch in ("plus", "minus"):
        w = sum(r[branch] for r in fail)
        loss = sum(not r[branch] for r in success)
        contrasts[branch] = dict(W=w, L=loss, D=w - loss)
    return dict(n=len(rows), active=len(active), keep_fail=len(fail), keep_success=len(success),
                discordant=sum(r["delta"] != 0 for r in active),
                duplicate_pair=sum(r["duplicate_pair"] for r in active),
                saved_by_either=sum(r["plus"] or r["minus"] for r in fail),
                saved_by_both=sum(r["plus"] and r["minus"] for r in fail),
                lost_by_either=sum(not r["plus"] or not r["minus"] for r in success),
                lost_by_both=sum(not r["plus"] and not r["minus"] for r in success),
                contrasts=contrasts)


def direction(rows):
    """Среднее (Y+ − Y−)e внутри задачи, затем среднее по задачам."""
    task_vectors = []
    for task in k44.TASKS:
        cohort = [r["delta"] * r["e"] for r in rows if r["task"] == task]
        task_vectors.append(np.mean(cohort, axis=0))
    return np.mean(task_vectors, axis=0)


def fold_diagnostic(rows):
    folds = []
    for fold in range(N_FOLDS):
        train = [r for r in rows if r["fold"] != fold]
        test = [r for r in rows if r["fold"] == fold and r["delta"]]
        g = direction(train)
        predictions = []
        for r in test:
            score = float(g @ r["e"])
            predicted = 0 if abs(score) <= 1e-12 else int(np.sign(score))
            predictions.append(dict(eid=r["eid"], task=r["task"], keep=r["keep"],
                                    winner=r["delta"], score=score, predicted=predicted))
        folds.append(dict(fold=fold, train_discordant=sum(r["delta"] != 0 for r in train),
                          norm=float(np.linalg.norm(g)), test_discordant=len(test),
                          correct=sum(p["predicted"] == p["winner"] for p in predictions),
                          wrong=sum(p["predicted"] == -p["winner"] for p in predictions),
                          ties=sum(p["predicted"] == 0 for p in predictions),
                          predictions=predictions))
    totals = {key: sum(f[key] for f in folds)
              for key in ("test_discordant", "correct", "wrong", "ties")}
    return dict(folds=folds, **totals)


def influence(rows):
    g = direction(rows)
    norm = float(np.linalg.norm(g))
    removed = []
    for r in rows:
        if not r["delta"]:
            continue
        h = direction([other for other in rows if other["eid"] != r["eid"]])
        hn = float(np.linalg.norm(h))
        cosine = float(np.clip((g @ h) / (norm * hn), -1.0, 1.0)) if norm and hn else None
        removed.append(dict(eid=r["eid"], norm=hn, cosine_to_full=cosine))
    return dict(vector=g.tolist(), norm=norm, leave_one_discordant_out=removed)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("report", type=Path, help="полный отчёт train_GPU-*.json")
    args = parser.parse_args()
    rows, report = load_rows(args.report)
    totals = counts(rows)
    by_task = {str(t): counts([r for r in rows if r["task"] == t]) for t in k44.TASKS}
    cv = fold_diagnostic(rows)
    stability = influence(rows)
    result = dict(protocol=EXP, sigma=report["sigma"], probe_sha256=report["probe_sha256"],
                  preview_sha256=report["preview_sha256"],
                  train_sha256=k44.sha256(args.report), totals=totals, by_task=by_task,
                  direction_cv=cv, direction_stability=stability)
    print(f"σ {result['sigma']:g}, {totals['n']} сцен, активных {totals['active']}")
    for name, c in [("Все", totals), *((f"t{t}", by_task[str(t)]) for t in k44.TASKS)]:
        print(f"{name}: хотя бы один знак спас {c['saved_by_either']}/{c['keep_fail']} "
              f"(оба {c['saved_by_both']}), испортил {c['lost_by_either']}/{c['keep_success']} "
              f"(оба {c['lost_by_both']}), Y+ ≠ Y− {c['discordant']}")
        for branch, v in c["contrasts"].items():
            print(f"  {branch} − KEEP: W {v['W']} L {v['L']} D {v['D']:+d}")
    for fold in cv["folds"]:
        print(f"Фолд {fold['fold']}: train-пар с разными исходами {fold['train_discordant']}, "
              f"верно {fold['correct']}/{fold['test_discordant']}, "
              f"ошибок {fold['wrong']}, без предпочтения {fold['ties']}")
    print(f"Все фолды: верно {cv['correct']}/{cv['test_discordant']}, "
          f"ошибок {cv['wrong']}, без предпочтения {cv['ties']}")
    removed = stability["leave_one_discordant_out"]
    cos = [r["cosine_to_full"] for r in removed if r["cosine_to_full"] is not None]
    print(f"|g|={stability['norm']:.6g}, минимальный cos после исключения одной пары "
          f"{min(cos) if cos else '—'}, нулевых направлений {sum(r['norm'] == 0 for r in removed)}")
    path = args.report.with_name(args.report.name.replace("train_", "analysis_", 1))
    pc.save_json(str(path), result)
    print(f"Сохранено {path}")


if __name__ == "__main__":
    main()
