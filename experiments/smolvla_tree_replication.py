"""Pair seed-102 Joint and Root-only with the archived seed-101 confirmation."""
import argparse
from pathlib import Path

import numpy as np

from smolvla_analyze import contrast
from smolvla_eval import compatible_env, identity
from smolvla_prepare import digest, immutable, read, sha


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for flag in ("--archive", "--joint", "--root-only", "--out"):
        parser.add_argument(flag, type=Path, required=True)
    parser.add_argument("--root-only-101", type=Path)
    args = parser.parse_args()
    arch = args.archive / "confirm_30k"
    bank = read(args.archive / "bank.json")
    anchor = read(arch / "fm10.json")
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
    observations, policies = {}, {}
    for label, path in paths.items():
        r = read(path)
        p = r["plan"]["policy"]
        if (r["status"] != "completed" or r["plan"]["split"] != "confirm" or p["bank"] != digest(bank)
                or list(map(identity, r["episodes"])) != keys
                or not compatible_env(anchor["plan"]["environment"], r["plan"]["environment"])):
            raise ValueError(f"{path}: different confirmed observations")
        if label.startswith(("joint", "root")):
            tag, depth = label.split("_")
            seed = int(tag[-3:])
            mode = "root_only" if tag.startswith("root") else "joint"
            if (p["architecture"] != "tree" or p["depth"] != int(depth) or p["adaptation"]["seed"] != seed
                    or p["adaptation"]["step"] != 30000 or p["adaptation"].get("training_objective", "joint") != mode):
                raise ValueError(f"{path}: wrong weights or training objective")
        observations[label] = np.asarray([int(e["success"]) for e in r["episodes"]])
        policies[label] = dict(successes=int(observations[label].sum()), report_sha256=sha(path), weights=p["weights"])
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
