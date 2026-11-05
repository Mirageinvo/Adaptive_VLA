#!/usr/bin/env python3
"""Paired comparison of two reduced-SR reports on the SAME fixed chain pool.

Asserts chain-by-chain identity (task sequence + initial state), then reports SR1..SR5,
AvgLen, per-chain deltas, paired bootstrap 95% CI of delta AvgLen / delta SR_k, and the
discordant-pair counts (McNemar-style) for SR1.

  python compare_sr_paired.py --a s0_10k.json --b s0_20k.json --label-a s0@10k --label-b s0@20k
"""
from __future__ import annotations

import argparse
import json
import math
from pathlib import Path

import numpy as np

WILSON_Z = 1.959963984540054


def load(p: str) -> dict:
    return json.loads(Path(p).read_text())


def chain_key(c: dict) -> tuple:
    return (tuple(c["sequence"]), tuple(sorted((k, str(v)) for k, v in c["initial_state"].items())))


def sr_vec(scores: np.ndarray) -> np.ndarray:
    return np.array([(scores >= k).mean() for k in range(1, 6)])


def wilson_interval(successes: int, n: int, z: float = WILSON_Z) -> list[float]:
    """Wilson score interval for a binomial proportion. Better than the Wald interval at N=50."""
    if n <= 0:
        return [float("nan"), float("nan")]
    p = successes / n
    z2 = z * z
    den = 1.0 + z2 / n
    center = (p + z2 / (2.0 * n)) / den
    half = z * math.sqrt(p * (1.0 - p) / n + z2 / (4.0 * n * n)) / den
    return [float(max(0.0, center - half)), float(min(1.0, center + half))]


def wilson_by_k(scores: np.ndarray) -> list[dict]:
    n = int(scores.shape[0])
    out = []
    for k in range(1, 6):
        hits = int((scores >= k).sum())
        lo, hi = wilson_interval(hits, n)
        out.append({"k": k, "successes": hits, "n": n, "p": hits / n, "wilson95": [lo, hi]})
    return out


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--a", required=True)
    ap.add_argument("--b", required=True)
    ap.add_argument("--label-a", default="A")
    ap.add_argument("--label-b", default="B")
    ap.add_argument("--n-boot", type=int, default=10000)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", default="")
    ap.add_argument("--branch-a", default="")
    ap.add_argument("--branch-b", default="")
    args = ap.parse_args()

    A, B = load(args.a), load(args.b)
    ca = {c["chain_id"]: c for c in A["chains"]}
    cb = {c["chain_id"]: c for c in B["chains"]}
    common = sorted(set(ca) & set(cb))
    if len(common) != len(ca) or len(common) != len(cb):
        print(f"WARNING: pools differ in size: {len(ca)} vs {len(cb)}; using {len(common)} common ids")
    mism = [i for i in common if chain_key(ca[i]) != chain_key(cb[i])]
    if mism:
        raise SystemExit(f"chain pool mismatch on ids {mism[:10]} — not a paired comparison")

    sa = np.array([ca[i]["score"] for i in common], dtype=float)
    sb = np.array([cb[i]["score"] for i in common], dtype=float)
    n = len(common)
    delta = sb - sa
    per_chain = [
        {
            "chain_id": int(i),
            "score_a": int(sa[j]),
            "score_b": int(sb[j]),
            "delta_score": int(delta[j]),
        }
        for j, i in enumerate(common)
    ]
    rng = np.random.default_rng(args.seed)
    idx = rng.integers(0, n, size=(args.n_boot, n))
    d_len = (sb[idx] - sa[idx]).mean(axis=1)
    d_sr = np.stack([((sb[idx] >= k).mean(axis=1) - (sa[idx] >= k).mean(axis=1)) for k in range(1, 6)], 1)

    def ci(x):
        lo, hi = np.percentile(x, [2.5, 97.5])
        return [float(lo), float(hi)]

    succ_a, succ_b = sa >= 1, sb >= 1
    rep = {
        "label_a": args.label_a, "label_b": args.label_b, "n_chains": n,
        "ckpt_a": A.get("ckpt"), "ckpt_step_a": A.get("ckpt_step"),
        "ckpt_b": B.get("ckpt"), "ckpt_step_b": B.get("ckpt_step"),
        "sr_a": sr_vec(sa).round(4).tolist(), "sr_b": sr_vec(sb).round(4).tolist(),
        "avg_len_a": float(sa.mean()), "avg_len_b": float(sb.mean()),
        "delta_avg_len": float(sb.mean() - sa.mean()), "delta_avg_len_ci95": ci(d_len),
        "delta_sr": (sr_vec(sb) - sr_vec(sa)).round(4).tolist(),
        "delta_sr_ci95": [ci(d_sr[:, k]) for k in range(5)],
        "sr1_discordant": {"a_only": int((succ_a & ~succ_b).sum()), "b_only": int((~succ_a & succ_b).sum())},
        "p_delta_avg_len_le_0": float((d_len <= 0).mean()),
        "n_boot": int(args.n_boot),
        "bootstrap_seed": int(args.seed),
        "chains_improved": int((delta > 0).sum()),
        "chains_worsened": int((delta < 0).sum()),
        "chains_unchanged": int((delta == 0).sum()),
        "frac_delta_nonnegative": float((delta >= 0).mean()),
        "per_chain_delta": per_chain,
        "wilson95_a": wilson_by_k(sa),
        "wilson95_b": wilson_by_k(sb),
        "branch_a": args.branch_a,
        "branch_b": args.branch_b,
        "verdict": None,
    }
    lo, hi = rep["delta_avg_len_ci95"]
    rep["verdict"] = ("B worse than A (CI excludes 0)" if hi < 0 else
                      "B better than A (CI excludes 0)" if lo > 0 else
                      "no significant difference (CI includes 0)")
    print(json.dumps(rep, indent=2))
    if args.out:
        Path(args.out).parent.mkdir(parents=True, exist_ok=True)
        Path(args.out).write_text(json.dumps(rep, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
