#!/usr/bin/env python3
"""Offline Square T/P sensitivity audit on a frozen X07/B02/B03 run.

Run from the Adaptive_VLA repository root with its Square environment.
    python square_tp_audit.py --plan reports/tree_mechanisms/A/seed101/plan.json --out tp_axes.json
Use --repo for a different working directory. No simulator, training, or GPU is used.
The Gaussian perturbation is deterministic per demonstration and start. It is an
offline sensitivity test, separate from the B04 closed-loop intervention.
"""
import argparse
from copy import deepcopy
import hashlib
import json
import math
import os
from pathlib import Path
import sys
import tempfile
from unittest.mock import patch

import numpy as np
import torch


def sha(path):
    h = hashlib.sha256()
    with path.open("rb") as stream:
        for part in iter(lambda: stream.read(1 << 20), b""):
            h.update(part)
    return h.hexdigest()


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def require(ok, message):
    if not ok:
        raise ValueError(message)


def load(plan_path, repo):
    plan = read(plan_path)
    root = plan_path.parent
    exp = repo / "experiments"
    for name in ("tree_mechanisms_probes.py", "tree_mechanisms_cache.py", "k32_operator.py",
                 "k28_geometry.py", "tree_mechanisms.py", "tree_mechanisms_queue.csv"):
        require(sha(exp / name) == plan["code"][name], f"Use the pinned version of {name}")
    sys.path.insert(0, str(exp))
    from tree_mechanisms_probes import ParentDelta
    from tree_mechanisms import OUTPUTS, stages

    require((plan["H"], plan["execute"]) == (20, 8), "Expected Square H=20, R=8")
    plan_digest, queue, verified = sha(plan_path), stages(), {}

    def check(stage):
        if stage in verified:
            return verified[stage]
        path = root / stage / OUTPUTS[stage]
        deps = {s: check(s) for s in queue[stage]["requires"].split()}
        expected = dict(plan_sha256=plan_digest, result_sha256=sha(path), inputs=deps)
        require(read(path.parent / "receipt.json") == expected, f"Invalid receipt for {stage}")
        require(read(path).get("status") == "completed", f"Incomplete {stage}")
        verified[stage] = expected["result_sha256"]
        return verified[stage]

    check("B03")
    cache = read(root / "X07" / OUTPUTS["X07"])
    fit = read(root / "B02" / OUTPUTS["B02"])
    original = read(root / "B03" / OUTPUTS["B03"])
    require(fit["cache_sha256"] == verified["X07"], "B02 uses a different cache")
    info = fit["models"]["conditional"]
    ckpt = root / "B02" / info["checkpoint"]
    require(sha(ckpt) == info["sha256"] == original["basis_sha256"], "B02/B03 checkpoint mismatch")
    shard = cache["shards"]["valid"]
    path = root / "X07" / shard["path"]
    require(sha(path) == shard["sha256"], "Validation cache changed")
    keys = ("h8", "h16", "h24", "iv16", "iv24", "w8", "w16", "w24",
            "dense_y", "dense_arm", "valid", "demo", "start")
    with np.load(path, allow_pickle=False) as z:
        data = {k: z[k] for k in keys}
    n = len(data["demo"])
    require(n == shard["count"] == plan["oracle_val"] and n >= 16, "Unexpected validation size")
    require(len(set(zip(data["demo"], data["start"]))) == n, "Duplicate windows")
    require(np.all(data["valid"][:, :8]), "Truncated execution prefix")
    require(all(len(v) == n and (k == "demo" or np.isfinite(v).all()) for k, v in data.items()),
            "Bad validation rows")
    model = ParentDelta([data[k].shape[-1] for k in ("h8", "h16", "h24")])
    model.load_state_dict(torch.load(ckpt, map_location="cpu", weights_only=True), strict=True)
    provenance = dict(seed=plan["seed"], plan=plan_digest, reports=verified, checkpoint=info["sha256"],
                      validation=shard["sha256"], script=sha(Path(__file__)), torch=str(torch.__version__))
    return model.eval(), data, provenance, original


def stats(values):
    v = np.asarray(values, dtype=np.float64)
    require(v.size and np.isfinite(v).all(), "Nonfinite or missing audit metric")
    return dict(mean=float(v.mean()), p50=float(np.median(v)), p95=float(np.percentile(v, 95)), maximum=float(v.max()))


def rms(x):
    return x.double().square().mean(dim=(1, 2)).sqrt()


def directions(rows, seed):
    n = len(rows)
    yield "B03_diagonal", torch.full((n, 6), 0.1 / math.sqrt(6))
    vectors = []
    for demo, start in rows:
        key = hashlib.sha256(f"tp-audit-v1/{seed}/{demo}/{start}".encode()).digest()
        v = np.random.default_rng(int.from_bytes(key[:8], "little")).standard_normal(6)
        vectors.append(0.1 * v / np.linalg.norm(v))
    yield "gaussian", torch.tensor(np.stack(vectors), dtype=torch.float32)
    for label, axis in zip(("x", "y", "z", "rx", "ry", "rz"), torch.eye(6)):
        for sign in (1, -1):
            yield ("+" if sign > 0 else "-") + label, (axis * (sign * 0.1)).expand(n, -1)


@torch.inference_mode()
def audit(model, data, provenance, original):
    from tree_mechanisms_probes import limited_prefix
    from k32_operator import CLIP
    rows = [(str(d), int(t)) for d, t in zip(data["demo"], data["start"], strict=True)]
    results, gates, derivatives = {}, {}, {}
    reference = deepcopy(model).double()
    controls = {"leaf_fp32": 0.0, "no_inheritance_fp32": 0.0}
    residue = []
    for offset in range(0, len(rows), 16):
        keys = rows[offset:offset + 16]
        b = {k: torch.as_tensor(v[offset:offset + 16]) for k, v in data.items() if k not in ("demo", "start")}
        b64 = {k: v.double() if v.is_floating_point() else v for k, v in b.items()}
        leaf = b["w24"][:, :8].sum(1).argmax(-1)
        idx = torch.arange(len(keys))
        # The final six input channels of each child head are tanh(parent prediction).
        parent = []
        def capture(module, args):
            parent.append(args[0][..., -6:].clone())
        handles = [head.register_forward_pre_hook(capture) for head in model.child_heads]
        try:
            model(b)
        finally:
            for hook in handles:
                hook.remove()
        require(len(parent) == 2, "Unexpected child heads")
        for level, label in enumerate(("root", "mid", "leaf")):
            node = leaf // (4 >> level)
            weights = b["w24"].unflatten(-1, (4 << level, 4 >> level)).sum(-1)
            torch.testing.assert_close(weights, b[("w8", "w16", "w24")[level]], rtol=0, atol=1e-5)
            if level < 2:
                children = 2 * node[:, None] + torch.arange(2)
                g = model.gates[level](b[("h16", "h24")[level]]).sigmoid().squeeze(-1)
                gates.setdefault(label, []).extend(g[idx[:, None], children].mean(-1).tolist())
                u = parent[level][idx, :8, 2 * node]
                derivatives.setdefault(label, []).extend((1 - u.square()).mean((1, 2)).tolist())
            for name, e in directions(keys, provenance["seed"]):
                t, p = model.interventions(b, level, node, e)
                at, ap = model.edited_actions(b, level, node, e)
                for output in (at, ap):
                    torch.testing.assert_close(output[:, :, 6], b["dense_y"][:, :, 6], rtol=0, atol=0)
                    torch.testing.assert_close(output[:, 8:, :6], b["dense_arm"][:, 8:], rtol=0, atol=0)
                if level == 2:
                    error = float((t - p).abs().max())
                    controls["leaf_fp32"] = max(controls["leaf_fp32"], error)
                    if error > 1e-6:
                        torch.testing.assert_close(*reference.interventions(b64, level, node, e.double()),
                                                   rtol=0, atol=1e-10)
                if name == "gaussian":
                    without_t, without_p = model.interventions(b, level, node, e, inherit=False)
                    error = float((without_t - without_p).abs().max())
                    controls["no_inheritance_fp32"] = max(controls["no_inheritance_fp32"], error)
                    if error > 1e-6:
                        torch.testing.assert_close(*reference.interventions(b64, level, node, e.double(), inherit=False),
                                                   rtol=0, atol=1e-10)
                at, ap, base = at[:, :8, :6], ap[:, :8, :6], b["dense_arm"][:, :8]
                diff = rms(at - ap)
                if original is not None and name == "B03_diagonal" and offset == 0:
                    prior = original["levels"][level]
                    require(prior["level"] == level and prior["nodes"] == node.tolist(), "B03 selection differs")
                    residue.append(float((diff - torch.tensor(prior["rms_executed_arm8"])).abs().max()))
                values = dict(raw_tp=rms((t - p)[:, :8]), limited_tp=rms(limited_prefix(t) - limited_prefix(p)),
                              delivered_tp=diff, t_vs_base=rms(at - base), p_vs_base=rms(ap - base),
                              clipped_fraction=((t[:, :8].abs() > CLIP) | (p[:, :8].abs() > CLIP)).float().mean((1, 2)))
                dest = results.setdefault(label, {}).setdefault(name, {})
                for key, val in values.items():
                    dest.setdefault(key, []).extend(val.tolist())
    summary = {}
    for level, by_dir in results.items():
        summary[level] = {}
        for name, vals in by_dir.items():
            d = {k: stats(v) for k, v in vals.items()}
            scale = d["p_vs_base"]["mean"]
            d["relative_to_P"] = d["delivered_tp"]["mean"] / scale if scale > 0 else None
            summary[level][name] = d
    return dict(provenance=provenance, windows=len(rows), demonstrations=len(set(d for d, _ in rows)),
                scope="Offline, first eight arm actions. Diagnostic only. No SR or pilot decision.",
                first16_max_abs_rms_change_vs_B03=dict(zip(results, residue, strict=True)) if original is not None else None,
                numeric_control_max_abs=controls,
                child_gate={k: stats(v) for k, v in gates.items()},
                parent_tanh_derivative={k: stats(v) for k, v in derivatives.items()},
                metrics=summary, row_order=rows, per_window=results)


def train_open_gate(plan, output):
    from tree_mechanisms_cache import load_cache
    import tree_mechanisms_probes as probes

    manifest = read(plan)
    cache = plan.parent / "X07" / "cache_manifest.json"
    train, valid = (load_cache(cache, split) for split in ("train", "valid"))
    constructor = probes.ParentDelta

    def open_model(widths):
        model = constructor(widths)
        with torch.no_grad():
            gate = model.gates[1]
            gate.weight.zero_()
            gate.bias.fill_(32.0)  # sigmoid rounds to one in the float32 operator
            gate.requires_grad_(False)
        return model

    weights = output.with_name(output.stem + ".pt")
    weights.parent.mkdir(parents=True, exist_ok=True)
    if output.exists() or weights.exists():
        raise FileExistsError(f"Use a fresh open-gate output: {output}")
    with patch.object(probes, "ParentDelta", open_model):
        model, history = probes.fit_probe(train, valid, steps=manifest["probe_updates"], device="cpu",
                                          seed=manifest["seed"])
    torch.save(model.state_dict(), weights)
    return model.eval(), dict(updates=manifest["probe_updates"], metrics=history, open_gate="mid_to_leaf",
                              weights=weights.name, weights_sha256=sha(weights))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--plan", required=True, type=Path)
    parser.add_argument("--repo", type=Path, default=Path.cwd())
    parser.add_argument("--out", required=True, type=Path)
    parser.add_argument("--open-gate-control", action="store_true", help="Retrain once with the mid-to-leaf gate fixed to one")
    args = parser.parse_args()
    torch.set_num_threads(1)
    model, data, provenance, original = load(args.plan.resolve(), args.repo.resolve())
    control = None
    if args.open_gate_control:
        model, control = train_open_gate(args.plan.resolve(), args.out)
        original = None
    report = audit(model, data, provenance, original)
    if control is not None:
        report["open_gate_control"] = control
    body = json.dumps(report, allow_nan=False, separators=(",", ":")) + "\n"
    args.out.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=args.out.parent) as tmp:
        candidate = Path(tmp) / "audit.json"
        candidate.write_text(body, encoding="utf-8")
        if args.out.exists():
            require(args.out.read_text(encoding="utf-8") == body, "Refusing to overwrite a different report")
        else:
            os.link(candidate, args.out)
    print("First 16 windows, max absolute RMS change vs B03", report["first16_max_abs_rms_change_vs_B03"])
    print("level  direction      mean RMS(T-P)   mean RMS(P-base)  ratio")
    for level, table in report["metrics"].items():
        for name, metrics in table.items():
            print(f"{level:6} {name:14} {metrics['delivered_tp']['mean']:.6g} "
                  f"{metrics['p_vs_base']['mean']:.6g} {metrics['relative_to_P']}")
    print(args.out)


if __name__ == "__main__":
    main()
