"""Summarize matched training curves and paired Square rollout failures."""
import argparse
import json
from pathlib import Path

import numpy as np

from robomimic_can_replay import sha256, write_json
from robomimic_measurements import episodes, start_keys
from square_libero_joint_sr import paired_sr, square, square_panel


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


def depth_interaction(tree16, flat16, tree24, flat24, count):
    low, starts, seeds = square_panel(tree16, flat16)
    high, other_starts, other_seeds = square_panel(tree24, flat24)
    if len(starts) != count or starts != other_starts or seeds != other_seeds:
        raise ValueError("Both depths must use the complete common bank and the same seed order")
    fields = ("study_bank_sha256", "study_renderer", "gpu", "simulator_versions", "horizon", "execute",
              "plan_horizon", "temporal_ensemble", "readout_geometry_sha256",
              "checkpoint_sha256", "pilot_manifest_sha256", "batch_schedule_sha256")
    for (left, _), (right, _) in zip(low, high, strict=True):
        if (left["exit_depth"] != 16 or right["exit_depth"] != 24
                or any(left[k] != right[k] for k in fields)):
            raise ValueError("Matching arms at L16 and L24 must use identical weights and rollout protocols")
    low_outcomes, high_outcomes = (
        np.array([[row["success"] for row in rows] for _, rows in panel], dtype=int)
        for panel in (low, high)
    )
    if not np.isin(low_outcomes, (0, 1)).all() or not np.isin(high_outcomes, (0, 1)).all():
        raise ValueError("Success outcomes must be binary")
    effects16 = low_outcomes[:len(seeds)] - low_outcomes[len(seeds):]
    effects24 = high_outcomes[:len(seeds)] - high_outcomes[len(seeds):]
    interaction = effects16 - effects24
    rng = np.random.default_rng(616)
    boot = np.concatenate([
        interaction[:, rng.integers(count, size=(1000, count))].mean(axis=-1)
        for _ in range(20)
    ], axis=1)

    def summarize(values, samples):
        return dict(delta_pp=float(100 * values.mean()),
                    ci95_pp=np.quantile(100 * samples, [.025, .975]).tolist())

    return dict(role="exploratory", contrast="(Tree - Progressive Flat) L16 minus L24",
                resampling_unit="physical start, shared by both depths, architectures and seeds",
                bootstrap_draws=20000, common_starts=count, seeds=seeds,
                depth_effect_pp={"16": float(100 * effects16.mean()), "24": float(100 * effects24.mean())},
                per_seed={str(seed): summarize(interaction[i], boot[i]) for i, seed in enumerate(seeds)},
                joint=summarize(interaction, boot.mean(axis=0)),
                inputs={str(p): sha256(p) for p in (*tree16, *flat16, *tree24, *flat24)})


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_subparsers(dest="mode", required=True)
    training = mode.add_parser("training")
    training.add_argument("manifests", nargs="+", type=Path)
    errors = mode.add_parser("errors")
    errors.add_argument("--tree", nargs=2, required=True, type=Path)
    errors.add_argument("--flat", nargs=2, required=True, type=Path)
    interaction = mode.add_parser("depth-interaction")
    for name in ("tree16", "flat16", "tree24", "flat24"):
        interaction.add_argument(f"--{name}", nargs="+", required=True, type=Path)
    interaction.add_argument("--count", type=int, default=1024)
    named_depth = mode.add_parser("matched-depth")
    named_depth.add_argument("--tree", nargs="+", required=True, type=Path)
    named_depth.add_argument("--flat", nargs="+", required=True, type=Path)
    named_depth.add_argument("--count", type=int, default=1024)
    for command in (training, errors, interaction, named_depth):
        command.add_argument("--out", required=True, type=Path)
    args = parser.parse_args()
    if args.mode == "training":
        result = matched_training(args.manifests)
    elif args.mode == "errors":
        result = discordant_starts(args.tree, args.flat)
    elif args.mode == "matched-depth":
        result = square(args.tree, args.flat)
        if result["common_starts"] != args.count:
            parser.error("Use the complete registered bank")
    else:
        result = depth_interaction(args.tree16, args.flat16, args.tree24, args.flat24, args.count)
    write_json(args.out, result)


if __name__ == "__main__":
    main()
