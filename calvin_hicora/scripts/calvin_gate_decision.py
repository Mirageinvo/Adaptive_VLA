#!/usr/bin/env python3
"""Stop / continue decision for one SR-300 gate.

Dead policy at 10k and at 20k: non-finite train token CE, or SR1 < 0.05 while
train token accuracy is at least 0.80. At 20k and 30k, also stop when the
paired bootstrap 95% CI of AvgLen(now) - AvgLen(previous) lies entirely below 0.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np


def _load(path: str) -> dict:
    return json.loads(Path(path).read_text())


def _radar_row(path: str, step: int) -> dict:
    found = None
    for line in Path(path).read_text().splitlines():
        if not line.strip():
            continue
        row = json.loads(line)
        if int(row["optimizer_step"]) == int(step):
            found = row
    if found is None:
        raise SystemExit(f"no radar row for optimizer_step={step} in {path}")
    return found


def _paired_ci(previous: dict, current: dict, n_boot: int, seed: int) -> tuple[float, float, float]:
    prev = {c["chain_id"]: c for c in previous["chains"]}
    cur = {c["chain_id"]: c for c in current["chains"]}
    common = sorted(set(prev) & set(cur))
    if len(common) < 2:
        raise SystemExit("paired gate needs the same chain ids in both SR json files")
    sa = np.array([prev[i]["score"] for i in common], dtype=float)
    sb = np.array([cur[i]["score"] for i in common], dtype=float)
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(common), size=(n_boot, len(common)))
    delta = (sb[idx] - sa[idx]).mean(axis=1)
    lo, hi = np.percentile(delta, [2.5, 97.5])
    return float(sb.mean() - sa.mean()), float(lo), float(hi)


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--step", type=int, required=True)
    parser.add_argument("--sr", required=True)
    parser.add_argument("--radar", required=True)
    parser.add_argument("--previous-sr", default="")
    parser.add_argument("--out", required=True)
    parser.add_argument("--n-boot", type=int, default=10000)
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()

    sr = _load(args.sr)
    radar = _radar_row(args.radar, args.step)
    train_ce = float(radar["train/token_ce"])
    train_acc = float(radar["train/token_acc1"])
    sr1 = float(sr["SR1"])
    reasons: list[str] = []
    if not np.isfinite(train_ce):
        reasons.append("non_finite_train_token_ce")
    if args.step in (10000, 20000) and sr1 < 0.05 and train_acc >= 0.80:
        reasons.append("dead_policy")
    delta = lo = hi = None
    if args.step in (20000, 30000):
        if not args.previous_sr:
            raise SystemExit(f"step {args.step} needs --previous-sr")
        delta, lo, hi = _paired_ci(_load(args.previous_sr), sr, args.n_boot, args.seed)
        if hi < 0.0:
            reasons.append("avg_len_ci_entirely_below_0")
    decision = {
        "optimizer_step": args.step,
        "stop": bool(reasons),
        "reasons": reasons,
        "SR1": sr1,
        "avg_seq_len": float(sr["avg_seq_len"]),
        "train_token_ce": train_ce,
        "train_token_acc1": train_acc,
        "dev_token_acc1": float(radar["dev/token_acc1"]),
        "delta_avg_len": delta,
        "delta_avg_len_ci95": None if lo is None else [lo, hi],
        "run_final_1000": args.step == 30000 and not reasons,
    }
    Path(args.out).write_text(json.dumps(decision, indent=2))
    print(json.dumps(decision, indent=2), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
