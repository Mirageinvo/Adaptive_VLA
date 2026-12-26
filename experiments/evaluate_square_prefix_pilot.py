"""Evaluate Square pilot checkpoints on a frozen development bank."""
import argparse
from pathlib import Path

from robomimic_can_bar_eval import seeded_bank
from robomimic_can_replay import sha256
from robomimic_measurements import episodes, start_keys
from robomimic_square_tree import replay
from robomimic_square_tree_exits import load_trained
from smolvla_prepare import digest, read
import square_prefix_pilot as pilot_ops
from tree_ablation_square import require_renderer


TRAINING_FIELDS = ("step", "warm_updates", "main_updates", "dataset_sha256", "accumulation")


def trial_contract(manifest, model, visual_parent):
    recipe = {key: manifest[key] for key in TRAINING_FIELDS}
    recipe["include_tail_windows"] = manifest.get("include_tail_windows", False)
    schedule = manifest["batch_schedule_sha256"]
    if manifest.get("applied_batch_schedule_sha256", schedule) != schedule:
        raise ValueError("Applied batch schedule differs from the planned schedule")
    return dict(architecture=manifest["architecture"], policy_mode=model.mode,
                parent_feature=manifest.get("parent_feature", "own"),
                temporal_geometry=manifest.get("temporal_geometry", "learned" if model.hierarchical else "uniform"),
                prefix_pilot=getattr(model, "prefix_pilot", None),
                visual_parent_override=visual_parent,
                effective_loss=manifest.get("effective_loss", dict(base=manifest["loss"], prefix_weight=None)),
                training=recipe, batch_schedule_sha256=schedule)


def evaluate(args, *, setup_geometry=None):
    import torch

    bank = read(args.bank)
    renderer = require_renderer(bank)
    audit = read(args.aa)
    if (audit["bank_sha256"] != sha256(args.bank) or len(set(audit["run_ids"])) != 2
            or audit["rollout_plan"]["study_renderer"] != renderer
            or audit["rollout_plan"]["simulator_versions"] != bank["simulator_versions"]
            or audit["count"] != 16):
        raise ValueError("Use the independent A/A audit for this development bank")
    rows = bank["rows"][:args.count]
    if len(rows) != args.count:
        raise ValueError("Development bank is smaller than the requested pilot")
    policy, parent, manifest = load_trained(args)
    if parent["task"] != "square" or torch.cuda.get_device_name(policy.device) != audit["rollout_plan"]["gpu"]:
        raise ValueError("Square pilot requires the GPU model used by A/A")
    intervention = None
    if getattr(args, "parent_intervention", None) is not None:
        from square_parent_permutation import install
        if args.depth != 24 or args.parent_mix is not None or args.visual_parent is not None:
            raise ValueError("Temporal permutation requires L24 and no additional intervention")
        intervention = install(policy.model, args.parent_intervention, args.permutation_id,
                               getattr(args, "parent_order", None), after_expand=getattr(args, "after_expand", False))
        intervention["implementation_sha256"] = sha256(Path(__file__).with_name("square_parent_permutation.py"))
    if args.parent_mix is not None:
        pilot_ops.configure(policy.model, pilot_ops.spec(parent_mix=args.parent_mix))
    if args.visual_parent is not None:
        if not policy.model.hierarchical or not 0 <= args.visual_parent < 1:
            raise ValueError("Visual override requires Tree and a coefficient in [0, 1)")
        policy.model.router.eps = 1 - args.visual_parent
    _, horizon, versions = seeded_bank(rows[0]["seed"], 1, parent["env_metadata"])
    if (horizon != bank["horizon"] or versions != bank["simulator_versions"]
            or digest(parent["env_metadata"]) != bank["environment_sha256"]):
        raise ValueError("Square simulator differs from the development bank")
    trial = trial_contract(manifest, policy.model, args.visual_parent)
    if intervention is not None:
        trial["parent_intervention"] = intervention
    if setup_geometry is not None:
        trial["geometry_intervention"] = setup_geometry(policy, parent, manifest)
    metadata = policy.rollout_metadata
    policy.rollout_metadata = lambda: dict(metadata(), study_bank_sha256=sha256(args.bank),
                                          study_renderer=renderer, training_seed=manifest["seed"],
                                          visual_parent_override=args.visual_parent, square_trial=trial)
    policy.model.exit_depth = args.depth
    snapshot = dict(manifest, manifest=args.run / "train.json")
    replay(policy, parent, snapshot, (rows, horizon, versions, None), args.out)
    _, evaluated = episodes(args.out)
    if start_keys(evaluated, True) != start_keys(rows, True):
        raise ValueError("Pilot did not reproduce the audited starts")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for field in ("run", "bank", "aa", "out"):
        parser.add_argument(f"--{field}", type=Path, required=True)
    parser.add_argument("--dataset", type=Path)
    parser.add_argument("--profile", default="v100")
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--depth", type=int, choices=(8, 16, 24), default=24)
    parser.add_argument("--count", type=int, choices=(32, 64, 256), default=64)
    parser.add_argument("--visual-parent", type=float)
    parser.add_argument("--parent-mix", type=float, nargs=2)
    from square_parent_permutation import ARMS

    parser.add_argument("--parent-intervention", choices=ARMS)
    parser.add_argument("--permutation-id", type=int, default=0)
    parser.add_argument("--parent-order", type=int, nargs=8)
    parser.add_argument("--after-expand", action="store_true")
    evaluate(parser.parse_args())


if __name__ == "__main__":
    main()
