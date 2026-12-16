"""Square K-34 2 x 2 paired analysis on the reused 55000..55255 bank."""
import argparse
from pathlib import Path

import numpy as np

import k34_model
import k34_train
from robomimic_can_replay import sha256, write_json
from robomimic_square_fresh256 import HEADS, SEEDS, checked_episodes, read, states


def estimates(data):
    tj, to, fj, fo = (data[k] for k in ("tree_joint", "tree_only", "flat_joint", "flat_only"))
    pairs = {"joint_tree_flat": (tj, fj), "only_tree_flat": (to, fo),
             "tree_joint_only": (tj, to), "flat_joint_only": (fj, fo)}
    ids = np.random.default_rng(42).integers(0, len(tj), (20000, len(tj)))
    results = {}
    for key, (a, b) in pairs.items():
        results[key] = dict(wins=int((a > b).sum()), losses=int((a < b).sum()))
    for key, diff in {**{k:a-b for k,(a,b) in pairs.items()},
                      "interaction": (tj-to) - (fj-fo)}.items():
        results.setdefault(key, {}).update(delta_pp=float(100 * diff.mean()),
            ci95_pp=np.percentile(100 * diff[ids].mean(1), [2.5, 97.5]).tolist())
    return results


def analyze(args):
    settings = ("dataset_sha256", "dtype", "seed", "accumulation", "warm_updates", "main_updates",
                "warm_lr", "joint_lr", "joint_lr_floor", "joint_lr_warm", "val_windows", "execute")
    values, provenance = {}, {}
    recipe = versions = bank = base = None
    for name in ("tree_joint", "tree_only", "flat_joint", "flat_only"):
        train, report = getattr(args, name)
        m = read(train)
        result = checked_episodes(report, SEEDS, simulator_versions=versions)
        plan = result["plan"]
        mode = HEADS[name.split("_")[0]]
        parent = read(Path(m["source"]) / "train.json")
        if (m["status"] != "completed" or m["architecture"] != k34_model.ARCH[mode]
                or parent["mode"] != mode or parent["step"] != 16000 or m["source_step"] != 16000
                or parent["weights_sha256"] != m["source_weights_sha256"]
                or sha256(Path(m["source"]) / "train.json") != m["source_train_sha256"]
                or (m["warm_updates"], m["main_updates"], m["step"]) != (500,4000,4500)
                or plan["train_sha256"] != sha256(train) or plan["checkpoint_sha256"] != m["weights_sha256"]
                or plan["exit_depth"] != 24 or plan["policy_mode"] != mode
                or plan["reference_weights_sha256"] != m["source_weights_sha256"]):
            raise ValueError(f"Checkpoint or rollout mismatch for {name}")
        if name.endswith("only"):
            joint = provenance[name.replace("only", "joint")]
            if (m["joint_train_sha256"] != joint["train"] or m["source_train_sha256"] != joint["parent"]
                    or m["depths"] != [24] or not m["loss"].startswith("L24 =")):
                raise ValueError("Wrong control")
        elif m["loss"] != k34_train.LOSS:
            raise ValueError("Wrong joint loss")
        current = [m[k] for k in settings]
        if recipe is None:
            recipe, versions, bank, base = current, plan["simulator_versions"], states(result), parent["base_train_sha256"]
        if current != recipe or bank != states(result) or parent["base_train_sha256"] != base:
            raise ValueError("Different recipe, bank or BAR parent")
        values[name] = np.array([r["success"] for r in result["episodes"]], dtype=int)
        provenance[name] = dict(train=sha256(train), report=sha256(report), parent=m["source_train_sha256"],
                                successes=int(values[name].sum()), weights=m["weights_sha256"])
    return dict(status="completed", policies=provenance, contrasts=estimates(values), draws=20000, seed=42)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("tree-joint", "tree-only", "flat-joint", "flat-only"):
        parser.add_argument("--"+key, type=Path, nargs=2, metavar=("TRAIN_JSON", "ROLLOUT_JSON"), required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    if args.out.exists():
        parser.error("Use a fresh output")
    write_json(args.out, analyze(args))
