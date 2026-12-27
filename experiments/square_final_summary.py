"""Summarize matched training curves and paired Square rollout failures."""
import argparse
import json
from pathlib import Path

from robomimic_can_replay import sha256, write_json
from robomimic_measurements import episodes, start_keys
from square_libero_joint_sr import paired_sr


def matched_training(paths):
    result = {}
    for path in paths:
        manifest = json.loads(path.read_text())
        if manifest["status"] != "completed" or not manifest["full"] or not manifest["matched_readout"]:
            raise ValueError("Use completed full-training manifests")
        seed = str(manifest["seed"])
        tree, flat = (manifest[m] for m in ("parents_attn24", "progressive_flat_attn24"))
        if any(tree[k] != flat[k] for k in ("batch_schedule_sha256", "validation_windows", "dataset_sha256")):
            raise ValueError("Paired training reports used different batches or validation inputs")
        variants = {}
        for name, report in (("tree", tree), ("progressive_flat", flat)):
            variants[name] = dict(initial_validation=report["initial_validation"],
                                  final_validation=report["final_validation"],
                                  training_loss=[dict(step=row["step"], loss=row["loss"])
                                                 for row in report["updates"]])
        result[seed] = dict(source_sha256=sha256(path), variants=variants)
    return result


def discordant_starts(tree, flat, root=None):
    plans, rows = zip(*(episodes(path) for path in (*tree, *flat)), strict=True)
    keys = start_keys(rows[0], True)
    if any(start_keys(arm, True) != keys for arm in rows[1:]):
        raise ValueError("All outcome pairs must share observation fingerprints and physical starts")
    protocol = ("study_bank_sha256", "study_renderer", "horizon", "execute", "exit_depth")
    if any(any(plan[k] != plans[0][k] for k in protocol) for plan in plans[1:]):
        raise ValueError("Outcome pairs used different rollout protocols")
    if any(plans[i]["training_seed"] != plans[i + 2]["training_seed"] for i in range(2)):
        raise ValueError("Outcome pairs must share a training seed")
    records = {}
    for i in range(2):
        arm = dict(tree_wins=[], flat_wins=[])
        for a, b in zip(rows[i], rows[i + 2], strict=True):
            if a["success"] == b["success"]:
                continue
            item = dict(seed=a["seed"], state_sha256=a["state_sha256"],
                        tree={k: a.get(k) for k in ("steps", "first_success_step", "replans", "termination")},
                        flat={k: b.get(k) for k in ("steps", "first_success_step", "replans", "termination")})
            arm["tree_wins" if a["success"] else "flat_wins"].append(item)
        records[str(plans[i]["training_seed"])] = arm
    success = [[row["success"] for row in arm] for arm in rows]
    return dict(paired=paired_sr(success[:2], success[2:], [0] * len(keys)),
                disagreement_by_seed=records,
                inputs={str(p.relative_to(root) if root is not None else p): sha256(p) for p in (*tree, *flat)})


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_subparsers(dest="mode", required=True)
    training = mode.add_parser("training")
    training.add_argument("manifests", nargs="+", type=Path)
    errors = mode.add_parser("errors")
    errors.add_argument("--tree", nargs=2, required=True, type=Path)
    errors.add_argument("--flat", nargs=2, required=True, type=Path)
    for command in (training, errors):
        command.add_argument("--out", required=True, type=Path)
    args = parser.parse_args()
    result = matched_training(args.manifests) if args.mode == "training" else discordant_starts(args.tree, args.flat)
    write_json(args.out, result)


if __name__ == "__main__":
    main()
