"""Time identical real FM10 dev observations in RAM for each selected policy."""
import argparse
from pathlib import Path
import subprocess
from time import perf_counter_ns

import numpy as np
import torch

from smolvla_eval import check_execution, compatible_env, environment
from smolvla_policy import Policy, load
from smolvla_prepare import R, ROOT, array_hash, digest, immutable, read, sha, sources, write


def save_frames(folder, i, frames, row, result):
    if len(frames) != R:
        raise ValueError("Incomplete timing fragment")
    folder.mkdir(exist_ok=True, parents=True)
    dst = folder / f"{i:02d}.npz"
    values = {}
    def flatten(prefix, raw):
        for key, value in raw.items():
            if isinstance(value, dict):
                flatten(prefix + key + "/", value)
            else:
                values.setdefault(prefix + key, []).append(value)
    for raw in frames:
        flatten("", raw)
    arrays = {k:np.stack(v) for k,v in values.items()}
    if any(x.dtype == object for x in arrays.values()):
        raise ValueError("Missing sensor")
    if not dst.exists():
        np.savez(dst, **arrays)
    immutable(dst.with_suffix(".json"), dict(row=row, state=result["state_sha256"], sha=sha(dst),
              arrays={k:array_hash(v) for k,v in arrays.items()}, plan=result["plan_hashes"][0]))


def frames(folder, i, row):
    dst = folder / f"{i:02d}.npz"
    meta = read(dst.with_suffix(".json"))
    if meta["row"] != row or meta["sha"] != sha(dst):
        raise ValueError("Wrong timing observation")
    batch = [{} for _ in range(R)]
    with np.load(dst, allow_pickle=False) as data:
        for key, array in data.items():
            if array_hash(array) != meta["arrays"][key]:
                raise ValueError("Invalid timing data")
            *keys, name = key.split("/")
            for raw, value in zip(batch, array, strict=True):
                for part in keys:
                    raw = raw.setdefault(part, {})
                raw[name] = value
    return row, batch, meta


def timed(policy, fragment, scenario):
    row, raw, _ = fragment
    policy.reset(row)
    torch.cuda.synchronize()
    begin = perf_counter_ns()
    if scenario == "plan":
        result = policy.plan(raw[0])[:R]
    else:
        result = [policy.act(x) for x in raw]
    torch.cuda.synchronize()
    ms = (perf_counter_ns() - begin) / 1e6
    if policy.calls != 1:
        raise RuntimeError("Expected exactly one plan")
    return ms, np.asarray(result)


def audit(uuid):
    uuid = uuid if uuid.startswith("GPU-") else "GPU-" + uuid
    rows = subprocess.check_output(["nvidia-smi", "-i", uuid, "--query-compute-apps=pid,process_name",
                                    "--format=csv,noheader"], text=True).strip().splitlines()
    if len(rows) != 1:
        raise RuntimeError(f"Need exclusive GPU for timing, observed {rows}")
    return rows


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root", type=Path, default=ROOT)
    p.add_argument("--prepared", type=Path, required=True)
    p.add_argument("--device", default="cuda:0")
    p.add_argument("--frames", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--reports", type=Path, nargs="+", required=True)
    p.add_argument("--checkpoint", type=Path, action="append", default=[])
    a = p.parse_args()
    if a.out.exists():
        p.error("Choose a new timing report")
    torch.cuda.set_device(a.device)
    env = environment(a.device)
    bank = read(a.prepared/"bank.json")
    observations = [frames(a.frames, i, row) for i,row in enumerate(bank["dev"][:80])]
    models, data, audits = [], [], []
    weights = {sha(f):f for f in a.checkpoint}
    actual = sources(a.root, dataset=False)
    for path in a.reports:
        report = read(path)
        sig = report["plan"]["policy"]
        if (report["status"] != "completed" or sig["bank"] != digest(bank)
                or sig["sources"] != digest(actual)
                or not compatible_env(report["plan"]["environment"], env, separate_timing=True)):
            raise ValueError(path)
        native, pre, post = load(a.root, a.device, sig["steps"] or 10)
        direct = None
        if sig["weights"] != actual["policy"]["files"]["model.safetensors"]:
            from smolvla_train import restore
            direct = restore(native, weights[sig["weights"]], a.prepared)
        if (direct.mode if direct else "fm") != sig["architecture"]:
            raise ValueError("Policy mismatch")
        policy = Policy(native, pre, post, direct, sig["depth"])
        if direct is None and native.config.num_steps != sig["steps"]:
            raise ValueError("Restoring FM changed the integration profile")
        execution = check_execution(policy, observations[0][1][0], observations[0][0])
        models.append(policy)
        data.append(dict(policy=sig, report=sha(path), execution=execution, plan=[], ten=[]))
        for scenario in ("plan", "ten"):
            for frag in observations[:20]:
                timed(policy, frag, scenario)
    orders = []
    for r in range(3):
        orders.append([(r+j) % len(models) for j in range(len(models))])
        for j in range(len(models)):
            idx = (r+j) % len(models)
            policy = models[idx]
            for i, frag in enumerate(observations):
                if i % 10 == 0:
                    audits.append(audit(env["uuid"]))
                t, plan = timed(policy, frag, "plan")
                u, ten = timed(policy, frag, "ten")
                np.testing.assert_array_equal(plan, ten)
                if data[idx]["policy"]["steps"] == 10 and policy.direct is None and not data[idx]["policy"].get("adaptation"):
                    if array_hash(policy.last) != frag[2]["plan"]:
                        raise ValueError("Different rollout plan")
                data[idx]["plan"].append(t)
                data[idx]["ten"].append(u)
                if policy.direct is not None:
                    data[idx]["counters"] = policy.direct.counters
    for row in data:
        for k in ("plan", "ten"):
            row[k+"_ms"] = dict(zip(("p50","p95"), np.percentile(row[k], [50,95]).tolist()))
    write(a.out, dict(status="completed", environment=env, processes=audits, results=data,
                      observations=[o[2] for o in observations],
                      observation_sha256=digest([o[2] for o in observations]), orders=orders,
                      warmup_fragments=20, rounds=3,
                      timing_boundary="Preloaded observations in RAM to controller actions on CPU"))


if __name__ == "__main__":
    main()
