"""Registered scene-paired contrasts for the tree mechanisms study."""
import csv
from math import comb

import numpy as np


SEEDS = (101, 102)
CONTRASTS = {
    "smolvla": {"T-R": {"T": 1, "R": -1}, "T-J4": {"T": 1, "J4": -1},
                "J4-R": {"J4": 1, "R": -1}, "T-F16": {"T": 1, "F16": -1}},
    "square": {"S00-S10": {"S00": 1, "S10": -1}, "CL-CU": {"CL": 1, "CU": -1},
               "S00-S01": {"S00": 1, "S01": -1}, "S01-S11": {"S01": 1, "S11": -1},
               "S10-S11": {"S10": 1, "S11": -1},
               "interaction": {"S00": 1, "S10": -1, "S01": -1, "S11": 1}},
}
PRIMARY = {"smolvla": ("T-R", "T-J4"), "square": ("S00-S10", "CL-CU")}
SQUARE_MAIN_EFFECTS = {
    "parent_main": {"S00": .5, "S10": -.5, "S01": .5, "S11": -.5},
    "interval_main": {"S00": .5, "S10": .5, "S01": -.5, "S11": -.5},
}


def bootstrap(outcomes, tasks, contrasts, primary=(), *, samples=20_000):
    """Outcomes keyed by (variant, training seed), aligned to one physical bank."""
    tasks = np.asarray(tasks)
    groups = {int(task): np.flatnonzero(tasks == task) for task in np.unique(tasks)}
    if not groups or tasks.ndim != 1 or samples < 1:
        raise ValueError("Expected a nonempty physical bank and bootstrap draw count")
    for (arm, seed), values in outcomes.items():
        values = np.asarray(values)
        if seed not in SEEDS or values.shape != tasks.shape or not np.isin(values, [0, 1]).all():
            raise ValueError(f"Invalid binary outcomes for {arm}, seed {seed}")
    rng = np.random.default_rng(42)
    draws = {task: rng.choice(idx, (samples, len(idx)), replace=True) for task, idx in groups.items()}
    by_seed, means, breakdown = [], [], []
    for name, coefficients in contrasts.items():
        delta = {}
        for seed in SEEDS:
            if not all((arm, seed) in outcomes for arm in coefficients):
                continue
            row = sum(sign * np.asarray(outcomes[arm, seed], dtype=float) for arm, sign in coefficients.items())
            delta[seed] = row
            wins, losses = int((row > 0).sum()), int((row < 0).sum())
            result = dict(contrast=name, seed=seed, wins=wins, losses=losses,
                          delta_pp=100 * float(np.mean([row[g].mean() for g in groups.values()])))
            if len(coefficients) == 2:
                result["p_exact"] = min(1., 2 * sum(comb(wins + losses, i) for i in range(min(wins, losses) + 1))
                                        / 2 ** (wins + losses))
            by_seed.append(result)
            breakdown.extend(dict(contrast=name, seed=seed, task=task, n=len(idx),
                                  delta_pp=100 * float(row[idx].mean())) for task, idx in groups.items())
        if len(delta) != len(SEEDS):
            continue
        paired = np.mean(list(delta.values()), axis=0)
        boot = sum(paired[idx].mean(1) for idx in draws.values()) * (100 / len(groups))
        lo, hi = np.quantile(boot, (.025, .975)).tolist()
        result = dict(contrast=name, n=len(tasks), delta_pp=100 * float(np.mean([paired[g].mean() for g in groups.values()])),
                      ci95_low_pp=lo, ci95_high_pp=hi, degenerate_bootstrap=bool(np.ptp(boot) == 0))
        if name in primary:
            result["ci98_75_low_pp"], result["ci98_75_high_pp"] = np.quantile(boot, (.00625, .99375)).tolist()
        means.append(result)
    return by_seed, means, breakdown


def write_table(path, rows):
    if rows:
        fields = list(dict.fromkeys(key for row in rows for key in row))
        with path.open("w", newline="", encoding="utf-8") as stream:
            writer = csv.DictWriter(stream, fields)
            writer.writeheader()
            writer.writerows(rows)
