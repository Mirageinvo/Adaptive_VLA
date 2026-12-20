"""Time identical real FM10 dev observations in RAM for each selected policy."""
import argparse
from pathlib import Path
import subprocess
from time import perf_counter_ns

import numpy as np
import torch

from smolvla_eval import check_execution, compatible_env, environment, identity as start_identity
from smolvla_policy import Policy, load
from smolvla_prepare import H, R, ROOT, array_hash, digest, immutable, read, sha, sources, write

MAX_COMMAND_ERROR = 0.002
MAX_COMMAND_RMSE = 0.0005
PREFLIGHT_FRAGMENTS = 10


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


def plan_agreement(actual, expected):
    actual, expected = (np.asarray(x, dtype=np.float32) for x in (actual, expected))
    if any(x.shape != (H, 7) or not np.isfinite(x).all() for x in (actual, expected)):
        raise ValueError("Invalid controller plan for parity")
    difference = actual - expected
    result = dict(max_abs=float(np.abs(difference).max()), rmse=float(np.sqrt(np.mean(difference**2))),
                  arm_rmse=float(np.sqrt(np.mean(difference[:, :6]**2))),
                  grip_sign_match=bool(np.array_equal(np.sign(actual[:, -1]), np.sign(expected[:, -1]))))
    if result["max_abs"] > MAX_COMMAND_ERROR or result["rmse"] > MAX_COMMAND_RMSE or not result["grip_sign_match"]:
        raise ValueError(f"Cross-GPU plan parity failed: {result}")
    return result


def policy_preflight(env, report, path, policy, observations, anchor, reference=None, *, export=False):
    reference_env = report["plan"]["environment"]
    same_environment = compatible_env(reference_env, env)
    indices = np.linspace(0, len(observations) - 1, PREFLIGHT_FRAGMENTS, dtype=int).tolist()
    identity = dict(report_sha256=sha(path), observation_sha256=digest([o[2] for o in observations]),
                    indices=indices)
    for i, (start, _, meta) in enumerate(observations):
        baseline, ep = anchor["episodes"][i], report["episodes"][i]
        if (start_identity(ep) != start_identity(baseline) or baseline["state_sha256"] != meta["state"]
                or baseline["plan_hashes"][0] != meta["plan"] or any(ep[k] != v for k, v in start.items())):
            raise ValueError(f"{path}: timing observations and rollout starts differ")
    if not same_environment:
        if export:
            raise ValueError(f"{path}: export reference plans on the rollout GPU")
        if reference is None:
            raise ValueError(f"{path}: export reference plans for this policy on its rollout GPU before cross-GPU timing")
        if (reference["identity"] != identity or not compatible_env(reference_env, reference["environment"])
                or len(reference["plans"]) != len(indices)):
            raise ValueError(f"{path}: parity reference does not match the rollout or timing bank")
    plans, rows = [], []
    for j, i in enumerate(indices):
        row, raw, meta = observations[i]
        execution = check_execution(policy, raw[0], row)
        commands = policy.last
        expected_hash = report["episodes"][i]["plan_hashes"][0]
        if not same_environment:
            expected = np.asarray(reference["plans"][j], dtype=np.float32)
            if array_hash(expected) != expected_hash:
                raise ValueError(f"{path}: reference commands differ from the archived plan hash")
            metrics = plan_agreement(commands, expected)
        else:
            if execution["plan_sha256"] != expected_hash:
                raise ValueError(f"{path}: plan did not reproduce its hash on the rollout GPU")
            metrics = plan_agreement(commands, commands)
            if export:
                plans.append(commands.tolist())
        rows.append(dict(fragment=i, **execution, **metrics))
    preflight = dict(mode="bitwise" if same_environment else "numeric", metrics=rows,
                     max_abs_allowed=MAX_COMMAND_ERROR, rmse_allowed=MAX_COMMAND_RMSE)
    return preflight, dict(identity=identity, environment=env, plans=plans, preflight=rows) if export else None


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root", type=Path, default=ROOT)
    p.add_argument("--prepared", type=Path, required=True)
    p.add_argument("--device", default="cuda:0")
    p.add_argument("--frames", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--reports", type=Path, nargs="+", required=True)
    p.add_argument("--checkpoint", type=Path, action="append", default=[])
    reference = p.add_mutually_exclusive_group()
    reference.add_argument("--write-reference", action="store_true")
    reference.add_argument("--reference-plans", type=Path)
    a = p.parse_args()
    if len(a.reports) > 4:
        p.error("A timing series supports at most four policies including the FM-10 anchor")
    if a.out.exists():
        p.error("Choose a new timing report")
    torch.cuda.set_device(a.device)
    env = environment(a.device)
    bank = read(a.prepared/"bank.json")
    observations = [frames(a.frames, i, row) for i,row in enumerate(bank["dev"][:80])]
    models, data, audits = [], [], []
    bundle = read(a.reference_plans) if a.reference_plans else {}
    references = bundle.get("references", {bundle["identity"]["report_sha256"]: bundle} if "identity" in bundle else {})
    reference_sha = sha(a.reference_plans) if a.reference_plans else None
    exported = {}
    weights = {sha(f):f for f in a.checkpoint}
    actual = sources(a.root, dataset=False)
    for i, path in enumerate(a.reports):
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
        if direct is not None and sig["depth"] not in direct.enabled_depths:
            raise ValueError("The requested depth was not trained")
        policy = Policy(native, pre, post, direct, sig["depth"])
        if direct is None and native.config.num_steps != sig["steps"]:
            raise ValueError("Restoring FM changed the integration profile")
        if i == 0:
            if direct is not None or sig["steps"] != 10 or "adaptation" in sig:
                raise ValueError("Time the native FM-10 anchor first in each series")
            anchor = report
        checksum = sha(path)
        preflight, export = policy_preflight(env, report, path, policy, observations, anchor,
                                             references.get(checksum), export=a.write_reference)
        preflight["reference_sha256"] = reference_sha if preflight["mode"] == "numeric" else None
        if a.write_reference:
            exported[checksum] = export
            continue
        models.append(policy)
        execution = preflight["metrics"][0]
        data.append(dict(policy=sig, report=checksum, execution=execution, preflight=preflight, plan=[], ten=[]))
        for scenario in ("plan", "ten"):
            for frag in observations[:20]:
                timed(policy, frag, scenario)
    if a.write_reference:
        immutable(a.out, next(iter(exported.values())) if len(exported) == 1 else dict(references=exported))
        return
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
                if idx == 0 and data[0]["preflight"]["mode"] == "bitwise":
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
                      fm10_preflight=data[0]["preflight"],
                      observations=[o[2] for o in observations],
                      observation_sha256=digest([o[2] for o in observations]), orders=orders,
                      warmup_fragments=20, rounds=3,
                      timing_boundary="Preloaded observations in RAM to controller actions on CPU"))


if __name__ == "__main__":
    main()
