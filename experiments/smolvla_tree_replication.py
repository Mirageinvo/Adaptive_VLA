"""Pair seed-102 Joint and Root-only with the archived seed-101 confirmation."""
import argparse
from pathlib import Path

import numpy as np

from smolvla_analyze import contrast, report_name
from smolvla_eval import compatible_env, identity
from smolvla_prepare import digest, immutable, read, sha


def check_report(path, report, selection, bank, anchor, reference_sha):
    plan, rows = report["plan"], report["episodes"]
    policy = plan["policy"]
    if (report["status"] != "completed" or plan["split"] != "confirm" or plan["smoke"]
            or report["target"] != len(bank["confirm"]) or len(rows) != len(bank["confirm"])
            or plan["selection"] != digest(selection) or policy not in selection["policies"]
            or plan["reference_report_sha256"] != reference_sha
            or policy["bank"] != digest(bank)
            or not compatible_env(selection["environment"], plan["environment"])
            or not compatible_env(anchor["plan"]["environment"], plan["environment"])
            or any(policy[k] != anchor["plan"]["policy"][k] for k in ("H", "R", "seed", "sources"))
            or list(map(identity, rows)) != list(map(identity, anchor["episodes"]))):
        raise ValueError(f"{path}: confirmation does not match the frozen policy, reference or observations")
    dev = {tuple(row) for row in selection["dev_states"]}
    if any(type(row["success"]) is not bool or (row["task_id"], row["state_sha256"]) in dev
           or any(row.get(k) != value for k, value in expected.items())
           for row, expected in zip(rows, bank["confirm"], strict=True)):
        raise ValueError(f"{path}: invalid outcome, wrong scene or overlap with dev")
    return policy


def check_budgets(policies):
    """Hold checkpoint identity across exits and the batch schedule across objectives."""
    fields = ("seed", "steps", "warm", "micro", "overfit", "schedule", "applied", "precision", "split", "sources", "recipe")
    for seed, depths in ((101, (6, 16)), (102, (6, 10, 16))):
        joint = policies[f"joint{seed}_6"]
        if any(policies[f"joint{seed}_{depth}"] != dict(joint, depth=depth) for depth in depths):
            raise ValueError(f"Joint seed {seed}: depths are from different checkpoints")
        label = f"root{seed}_6"
        if label not in policies:
            continue
        a, b = joint["adaptation"], policies[label]["adaptation"]
        if (any(a[key] != b[key] for key in fields)
                or any(a["continuation"][key] != b["continuation"][key] for key in ("step", "batches"))):
            raise ValueError(f"Seed {seed}: Joint and Root-only used different training recipes or batch schedules")
    if policies["fm1_30k"] != dict(policies["fm10_30k"], steps=1):
        raise ValueError("FM-1 and FM-10 at 30k do not use the same checkpoint")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for flag in ("--archive", "--joint", "--root-only", "--out"):
        parser.add_argument(flag, type=Path, required=True)
    parser.add_argument("--root-only-101", type=Path)
    args = parser.parse_args()
    arch = args.archive / "confirm_30k"
    bank = read(args.archive / "bank.json")
    anchor_path = arch / "fm10.json"
    anchor = read(anchor_path)
    anchor_sha = sha(anchor_path)
    archived_selection = read(args.archive / "selection_30k.json")
    keys = list(map(identity, anchor["episodes"]))
    if len(keys) != 300 or len({(row[0], row[4]) for row in keys}) != 300:
        raise ValueError("Expected 300 distinct archived start identities")
    paths = dict(fm10=arch / "fm10.json", fm1_30k=arch / "fm1_adapt_30000_466110a95068.json",
                 fm10_4k=arch / "fm10_adapt_4000_764fbecd8e4f.json", fm10_30k=arch / "fm10_adapt_30000_466110a95068.json",
                 joint101_6=arch / "tree6_30000_cdbfb5c6563f.json", joint101_16=arch / "tree16_30000_cdbfb5c6563f.json",
                 joint102_6=args.joint / "confirm/L6.json", joint102_10=args.joint / "confirm/L10.json",
                 joint102_16=args.joint / "confirm/L16.json", root102_6=args.root_only / "confirm/L6.json")
    if args.root_only_101:
        paths["root101_6"] = args.root_only_101 / "confirm/L6.json"
    selections = {"joint102": read(args.joint / "confirm_plan.json"),
                  "root102": read(args.root_only / "confirm_plan.json")}
    if args.root_only_101:
        selections["root101"] = read(args.root_only_101 / "confirm_plan.json")
    observations, policies, signatures = {}, {}, {}
    for label, path in paths.items():
        r = read(path)
        tag = label.split("_", 1)[0]
        selected = selections.get(tag, archived_selection)
        if tag in selections and selected.get("reference_sha256") != anchor_sha:
            raise ValueError(f"{path}: replication selection binds a different reference report")
        p = check_report(path, r, selected, bank, anchor, None if label == "fm10" else anchor_sha)
        if tag not in selections and path.stem != report_name(p, by_step=True):
            raise ValueError(f"{path}: different policy from the named archived control")
        if label.startswith(("joint", "root")):
            tag, depth = label.split("_")
            seed = int(tag[-3:])
            mode = "root_only" if tag.startswith("root") else "joint"
            adaptation = p.get("adaptation", {})
            enabled = [6] if mode == "root_only" else [6, 10, 16]
            if (p["architecture"] != "tree" or p["steps"] is not None or p["depth"] != int(depth)
                    or adaptation.get("seed") != seed or adaptation.get("step") != 30000
                    or adaptation.get("training_objective", "joint") != mode
                    or adaptation.get("enabled_depths", [6, 10, 16]) != enabled):
                raise ValueError(f"{path}: wrong weights or training objective")
        signatures[label] = p
        observations[label] = np.asarray([int(e["success"]) for e in r["episodes"]])
        policies[label] = dict(successes=int(observations[label].sum()), report_sha256=sha(path), weights=p["weights"])
    check_budgets(signatures)
    task = np.asarray([e["task_id"] for e in anchor["episodes"]])
    control = ("fm10", "fm1_30k", "fm10_4k", "fm10_30k", "own_l16")
    pairs, averages = {}, {}
    for label in control:
        differences = []
        for seed in (101, 102):
            left = observations[f"joint{seed}_6"]
            right = observations[f"joint{seed}_16" if label == "own_l16" else label]
            pairs[f"joint{seed}_6:{label}"] = contrast(left, right, task)
            differences.append(left - right)
        per_scene = np.mean(differences, axis=0)
        rng = np.random.default_rng(42)
        boot = sum(rng.choice(per_scene[task == t], (20000, 30)).mean(1) for t in range(10)) * 10
        averages[label] = dict(delta_pp=float(100 * per_scene.mean()), ci95_pp=np.percentile(boot, [2.5, 97.5]).tolist())
    pairs["joint102_6:root102_6"] = contrast(observations["joint102_6"], observations["root102_6"], task)
    if "root101_6" in observations:
        pairs["joint101_6:root101_6"] = contrast(observations["joint101_6"], observations["root101_6"], task)
        scene = (observations["joint101_6"] - observations["root101_6"]
                 + observations["joint102_6"] - observations["root102_6"]) / 2
        rng = np.random.default_rng(42)
        boot = sum(rng.choice(scene[task == t], (20000, 30)).mean(1) for t in range(10)) * 10
        averages["root_only"] = dict(delta_pp=float(100*scene.mean()), ci95_pp=np.percentile(boot,[2.5,97.5]).tolist())
    immutable(args.out, dict(paired=pairs, averaged=averages, policies=policies, scene_bank_sha256=digest(bank)))


if __name__ == "__main__":
    main()
