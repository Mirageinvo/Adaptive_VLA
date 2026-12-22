"""Import complete timing and FLOP reports against frozen study weights."""
from collections import defaultdict
from math import isfinite
from pathlib import Path

from smolvla_prepare import digest, read, sha
from tree_ablation_manifest import freeze_json


JOBS = {"MS_TIME": ("smolvla", "timing"), "MS_COST": ("smolvla", "profile"),
        "SQ_TIME": ("square", "timing"), "SQ_COST": ("square", "profile")}


def positive(number):
    return isinstance(number, (float, int)) and isfinite(number) and number > 0


def check_timing(path, report, suite):
    if suite == "smolvla":
        n = len(report["observations"])
        if n != 80 or report["rounds"] != 3 or report["observation_sha256"] != digest(report["observations"]):
            raise ValueError(f"{path}: incomplete SmolVLA timing observations")
        for row in report["results"]:
            if any(len(row[key]) != 3 * n or not all(map(positive, row[key])) for key in ("plan", "ten")):
                raise ValueError(f"{path}: incomplete timing samples")
            if not row.get("preflight") or not row.get("execution"):
                raise ValueError(f"{path}: missing command and execution preflight")
            yield row["policy"]["weights"], row["policy"]["depth"], row["policy"]
    else:
        frames = {(frame["demo"], frame["start"]) for frame in report["fragments"]}
        rounds = report["setup"]["rounds"]
        if len(frames) != 80 or rounds != 3 or not report.get("audits"):
            raise ValueError(f"{path}: incomplete Square timing setup")
        samples = report["samples"]
        if {row["policy"] for row in samples} != set(report["policies"]):
            raise ValueError(f"{path}: samples and recorded policies differ")
        expected = {(r, *start) for r in range(1, rounds + 1) for start in frames}
        for label, policy in report["policies"].items():
            rows = [row for row in samples if row["policy"] == label]
            if (len(rows) != len(expected) or {(row["round"], row["demo"], row["start"]) for row in rows} != expected
                    or any(not positive(row["plan_ms"]) or not positive(row["eight_calls_ms"]) for row in rows)
                    or label not in report.get("command_probe", {})):
                raise ValueError(f"{path}: incomplete Square timing samples for {label}")
            yield policy["weights_sha256"], policy["depth"], policy.get("contract")


def check_profile(path, report, suite):
    memory, policy = report["vram_bytes"], report["policy"]
    sections = ("model", "decoder") if suite == "smolvla" else ("model",)
    if (report["suite"] != suite or report["section"] not in sections or report["batch"] != 1
            or not positive(report["estimated_flops"]) or not report.get("execution")
            or not positive(memory["peak_allocated"]) or memory["peak_reserved"] < memory["peak_allocated"]
            or not report.get("report_sha256")):
        raise ValueError(f"{path}: incomplete profile")
    weights = policy["weights"] if suite == "smolvla" else report["weights_sha256"]
    depth = policy["depth"] if suite == "smolvla" else policy.get("exit_depth")
    return weights, depth, report["section"], policy


def import_measurements(job, config, output):
    suite, kind = JOBS[job]
    paths = [Path(path) for path in config["reports"]]
    if not paths:
        raise ValueError("Provide the completed reports for the measurement stage")
    locks = [Path(config["selection"])] if suite == "smolvla" else list(map(Path, config["locks"]))
    locked, anchor, labels = {}, None, set()
    if suite == "smolvla":
        selection = read(locks[0])
        anchor = selection["anchor"]
        for label, arm in selection["arms"].items():
            labels.add(label)
            locked.update({(sig["weights"], sig["depth"]): sig for sig in arm["policies"].values()})
        expected_labels = {f"{arm}_{seed}" for arm in ("R", "J4", "T", "F16") for seed in (101, 102)}
    else:
        expected_labels = {f"{arm}_{seed}" for arm in ("S00", "S10", "S01", "S11", "CL", "CU") for seed in (101, 102)}
        bank = None
        for path in locks:
            lock = read(path)
            if lock["suite"] != "square" or (bank is not None and bank != lock["bank_sha256"]):
                raise ValueError("Use weight locks from one Square bank")
            bank = lock["bank_sha256"]
            for label, entry in lock["arms"].items():
                labels.add(label)
                depths = (8, 16, 24) if label.startswith("S00_") else (24,)
                locked.update({(entry["weights_sha256"], d): dict(entry["policy"], exit_depth=d) for d in depths})
    if labels != expected_labels:
        raise ValueError("Measurements require the full frozen roster of study arms")
    controls = {}
    control_paths = list(map(Path, config.get("controls", [])))
    for path in control_paths:
        control = read(path)
        plan = control["plan"]
        if control["status"] != "completed" or not control["episodes"]:
            raise ValueError(f"{path}: incomplete control rollout")
        if suite == "smolvla":
            sig = plan["policy"]
            controls[sig["weights"], sig["depth"]] = sig
        else:
            controls[plan["checkpoint_sha256"], plan.get("exit_depth")] = None
    sections = ("model", "decoder") if suite == "smolvla" and kind == "profile" else ("model",)
    expected = {(*key, section) for key in locked for section in sections}
    seen = set()
    anchors = defaultdict(list)
    for path in paths:
        report = read(path)
        if report["status"] != "completed" or report.get("needs_review"):
            raise ValueError(f"{path}: incomplete or disputed report")
        if kind == "timing":
            rows = [(weights, depth, "model", sig) for weights, depth, sig in check_timing(path, report, suite)]
        else:
            rows = [check_profile(path, report, suite)]
        if anchor and kind == "timing" and (not rows or rows[0][3] != anchor):
            raise ValueError(f"{path}: native FM-10 anchor differs from the selection")
        if anchor and kind == "timing":
            key = (report["environment"]["uuid"], report["observation_sha256"])
            median = report["results"][0]["plan_ms"]["p50"]
            if not positive(median):
                raise ValueError(f"{path}: invalid FM-10 median")
            anchors[key].append(median)
        for weights, depth, section, signature in rows:
            if anchor and signature == anchor:
                continue
            key = (weights, depth, section)
            policy = locked.get((weights, depth))
            if policy is None and (weights, depth) in controls and (suite == "square" or controls[weights, depth] == signature):
                continue
            if (key not in expected or (suite == "smolvla" and signature != policy)
                    or (suite == "square" and "variant_sha256" in policy
                        and (signature is None or any(signature.get(k) != policy[k]
                                                     for k in ("variant_sha256", "parent_feature", "temporal_geometry"))))):
                raise ValueError(f"{path}: weights, exit or variant differs from the study lock")
            seen.add(key)
    missing = expected - seen
    if missing:
        raise ValueError(f"{job}: {len(missing)} frozen weight/depth/section measurements are still missing")
    if any(max(values) / min(values) - 1 > .05 for values in anchors.values()):
        raise ValueError("Native FM-10 median spread exceeds 5% on a common GPU and observation bank")
    receipt = dict(job=job, coverage=[list(key) for key in sorted(seen)],
                   sources=[dict(path=str(path.resolve()), sha256=sha(path)) for path in [*locks, *control_paths, *paths]])
    if output is not None:
        freeze_json(output, receipt)
    return [output, *locks, *control_paths, *paths] if output is not None else []
