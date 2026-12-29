#!/usr/bin/env python3
"""Export last.pt (k_sft weights format) from resume.pt for closed-loop probes."""
from __future__ import annotations

import argparse
import json
import os
import sys

import torch

import calvin_k21_train as kt


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("run_dir", help="e.g. /tmp/.../calvin_sft/flat24_s1")
    ap.add_argument("--out", default="", help="default: <run_dir>/last.pt")
    a = ap.parse_args()
    d = a.run_dir
    resume = os.path.join(d, "resume.pt")
    if not os.path.isfile(resume):
        print(f"missing {resume}", file=sys.stderr)
        return 2
    r = torch.load(resume, map_location="cpu", weights_only=False)
    curve_path = os.path.join(d, "curve.json")
    val_L = float("nan")
    if os.path.isfile(curve_path):
        curve = json.load(open(curve_path))
        if curve:
            val_L = float(curve[-1]["val"]["L"][0])
    out = dict(
        weights=r["weights"],
        update=int(r["u"]),
        val_L=val_L,
        config=r["config"],
        init_hash=r["init_hash"],
        weights_hash=kt.state_hash(r["weights"]),
    )
    path = a.out or os.path.join(d, "last.pt")
    torch.save(out, path + ".tmp")
    os.replace(path + ".tmp", path)
    print(f"wrote {path} update={out['update']} val_L={out['val_L']:.4f} hash={out['weights_hash'][:12]}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
