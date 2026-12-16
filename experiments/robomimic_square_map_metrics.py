"""Descriptive visual routing measures, bootstrapped at demonstration level."""
import argparse
from pathlib import Path
import json

import numpy as np

from robomimic_can_replay import write_json


def metrics(rec, masks=None):
    # P has axes (head, query, camera, y, x). Preserve each head until TV is computed.
    p = rec["prob_24"][:, -16:].astype(np.float64)
    if p.shape[1:3] != (16,2) or not np.isfinite(p).all() or (p < 0).any():
        raise ValueError("Unexpected map layout")
    np.testing.assert_allclose(p.sum((2,3,4)), 1, atol=1e-5)
    i,j = np.triu_indices(16, 1)
    centers = rec["leaves"].mean(1)
    gap = abs(centers[i]-centers[j])
    tv = .5 * abs(p[:,i]-p[:,j]).sum((2,3,4)).mean(0)
    result = dict(tv=float(tv.mean()))
    if np.std(tv)>1e-12 and np.std(gap)>1e-12:
        result["gap_tv_correlation"] = float(np.corrcoef(gap,tv)[0,1])
    for n in (8,20):
        w = rec["leaf_weights"][:n].mean(0)
        m = np.einsum("n,ncyx->cyx",w,p.mean(0))
        result[f"entropy_{n}"] = float(-(m*np.log(m.clip(1e-30))).sum())
        result[f"edge_{n}"] = float(m.sum()-m[:,1:-1,1:-1].sum())
        result[f"wrist_{n}"] = float(m[1].sum())
        if masks is not None:
            if not np.array_equal(masks["images"],rec["images"]):
                raise ValueError("Segmentation is not aligned to the exported RGB")
            for key in ("nut","peg","gripper"):
                coverage = masks[key]
                if (coverage.shape != m.shape or not np.isfinite(coverage).all()
                        or coverage.min()<0 or coverage.max()>1):
                    raise ValueError("Expected fractional token coverage for both cameras")
                if coverage.sum() > 0:
                    mass = (m*coverage).sum()
                    result[f"{key}_mass_{n}"] = float(mass)
                    result[f"{key}_above_uniform_{n}"] = float(mass-coverage.mean())
    return result


def aggregate(records):
    rng = np.random.default_rng(42)
    output = {}
    for key in sorted({key for _,metrics in records for key in metrics}):
        groups = {}
        for demo, values in records:
            if key in values:
                groups.setdefault(demo,[]).append(values[key])
        values = [np.mean(v) for v in groups.values()]
        means = rng.choice(values, (20000,len(values))).mean(1)
        n = sum(map(len,groups.values()))
        output[key] = dict(mean=float(np.mean(values)), demos=len(values), frames=n,
                           excluded=len(records)-n, ci95=np.percentile(means,[2.5,97.5]).tolist())
    return output


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--maps", required=True, type=Path)
    parser.add_argument("--masks", type=Path)
    parser.add_argument("--out", required=True, type=Path)
    a = parser.parse_args()
    src = json.loads((a.maps/"maps.json").read_text())
    records = []
    for row in src["records"]:
        with np.load(a.maps/row["data"]) as rec:
            if a.masks:
                with np.load(a.masks/row["data"]) as masks:
                    values = metrics(rec, masks)
            else:
                values = metrics(rec)
        records.append((row["demo"],values))
    write_json(a.out, dict(weights=src["weights_sha256"], per_frame=records, summary=aggregate(records)))
