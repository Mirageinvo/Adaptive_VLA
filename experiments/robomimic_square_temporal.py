"""Summarize archived Square intervals or intervene on a frozen K-34 tree."""

import argparse
from contextlib import contextmanager
import json
from pathlib import Path

import numpy as np
import torch

import k21_tree
from robomimic_actions import EXECUTE, HORIZON
from robomimic_can_replay import SQUARE_ROOT, lock_output, sha256, write_json


LEVELS = ("root", "mid", "leaves")
MODES = ("learned", "mean", "uniform")
TRAIN_SAMPLE_SEED = 101


def intervals(leaves):
    """Coarsen one ordered partition, preserving exact nesting."""
    return {name: torch.stack((leaves[..., ::stride, 0], leaves[..., stride - 1::stride, 1]), -1)
            for name, stride in zip(LEVELS, (4, 2, 1))}


def uniform_leaves(device):
    edges = torch.linspace(0, HORIZON, 17, device=device)
    return torch.stack((edges[:-1], edges[1:]), -1)


def leaf_weights(layout):
    ops = k21_tree.build(torch)
    roots, mids, leaves = (layout[name] for name in LEVELS)
    weights = ops["root_weights"](roots)
    weights = ops["split_weights"](weights, roots, mids[:, ::2, 1])
    return ops["split_weights"](weights, mids, leaves[:, ::2, 1])


def describe(leaves):
    leaves = torch.as_tensor(leaves, dtype=torch.float32)
    weights = leaf_weights(intervals(leaves)).numpy().astype(np.float64)
    widths = (leaves[..., 1] - leaves[..., 0]).numpy()
    edges = leaves[:, :-1, 1].numpy()
    effective = 1 / (weights ** 2).sum(-1)
    active = (weights >= .05).sum(-1)
    centers = leaves.mean(-1).numpy()
    overlap = (leaves[..., 1].clamp(max=EXECUTE) - leaves[..., 0].clamp(max=EXECUTE)).numpy()
    near = weights[:, :EXECUTE].mean(1)
    late = weights[:, EXECUTE:].mean(1)
    return dict(frames=len(leaves), leaf_width_mean=widths.mean(0).tolist(),
                boundary_std=edges.std(0).tolist(), mean_boundary_std=float(edges.std(0).mean()),
                mean_boundary_distance_from_uniform=float(np.abs(edges - uniform_leaves("cpu")[:-1, 1].numpy()).mean()),
                boundary_spread_from_mean=float(np.abs(edges - edges.mean(0)).mean()),
                effective_leaves_per_command=effective.mean(0).tolist(), leaves_at_least_5pct_per_command=active.mean(0).tolist(),
                effective_early=float(effective[:, :EXECUTE].mean()), effective_late=float(effective[:, EXECUTE:].mean()),
                early_center_leaf_count=float((centers < EXECUTE).sum(-1).mean()),
                early_leaf_equivalents=float((overlap / widths).sum(-1).mean()),
                early_favoring_leaf_count=float((near > late).sum(-1).mean()),
                early_center_weight_early=float((near * (centers < EXECUTE)).sum(-1).mean()))


def describe_archive(archive):
    if (archive["status"], archive["horizon"], archive["execute"]) != ("completed", HORIZON, EXECUTE):
        raise ValueError("Expected a completed H=20, R=8 Square routing archive")
    result = {"uniform": describe(uniform_leaves("cpu")[None].numpy()), "arms": {}}
    for label, arm in archive["arms"].items():
        rows = arm["rows"]
        leaves = np.asarray([r["nodes"]["leaves"] for r in rows], dtype=np.float32)
        layout = intervals(torch.from_numpy(leaves))
        for level in LEVELS:
            np.testing.assert_array_equal(layout[level].numpy(), [r["nodes"][level] for r in rows])
        weights = leaf_weights(layout).numpy()
        for segment, reference in ((slice(EXECUTE), "near"), (slice(EXECUTE, None), "late")):
            np.testing.assert_allclose(weights[:, segment].mean(1), [r[f"{reference}_leaf_weights"] for r in rows],
                                       atol=1e-6, rtol=1e-6)
        phases = np.asarray([row["phase"] for row in rows])
        result["arms"][label] = dict(overall=describe(leaves), by_phase={
            phase: describe(leaves[phases == phase]) for phase in sorted(set(phases))})
    return result


@contextmanager
def freeze_partition(model, leaves):
    """Change geometry upstream of both Expand stages and the final readout."""
    if leaves is None:
        yield
        return
    if not model.hierarchical or model.exit_depth != 24:
        raise ValueError("The intervention requires the complete K-34 tree")
    if (leaves.shape != (16, 2) or not torch.isfinite(leaves).all()
            or leaves[0, 0] != 0 or leaves[-1, 1] != HORIZON
            or not torch.equal(leaves[1:, 0], leaves[:-1, 1])
            or not (leaves[:, 1] > leaves[:, 0]).all()):
        raise ValueError("Expected a contiguous partition of the full action horizon")
    layout = intervals(leaves)
    children = {4: layout["mid"], 8: layout["leaves"]}

    def root(logits, fixed):
        return layout["root"].expand(logits.shape[0], -1, -1)

    def split(parent, logits, fixed):
        iv = children[parent.shape[1]].expand(parent.shape[0], -1, -1)
        return iv, iv[:, ::2, 1]

    original = model.T
    model.T = dict(original, root=root, split=split)
    try:
        yield
    finally:
        model.T = original


@contextmanager
def freeze_split_ratios(model, ratios):
    """Freeze each parent's fraction while keeping the model's roots."""
    if not model.hierarchical or not hasattr(model, "T"):
        raise ValueError("Fixed split fractions require a hierarchical K-34 policy")
    if (tuple(r.shape for r in ratios) != ((4,), (8,)) or
            any(not torch.isfinite(r).all() or (r < .25).any() or (r > .75).any() for r in ratios)):
        raise ValueError("Expected 4 and 8 fractions within [0.25, 0.75]")
    by_level = dict(zip((4, 8), ratios, strict=True))

    def split(parent, logits, fixed):
        left, right = parent.unbind(-1)
        fraction = by_level[parent.shape[1]].to(parent)
        cut = left + fraction * (right - left)
        children = torch.stack((torch.stack((left, cut), -1), torch.stack((cut, right), -1)), 2)
        return children.flatten(1, 2), cut

    original = model.T
    model.T = dict(original, split=split)
    try:
        yield
    finally:
        model.T = original


def capture(policy, obs):
    saved = []
    hook = policy.model.register_forward_hook(lambda _m, _i, out: saved.append(out["leaves"].detach().cpu()[0]))
    try:
        policy.start_episode()
        actions = np.stack((policy(ob=obs), *policy.pending))
    finally:
        hook.remove()
    if len(saved) != 1 or actions.shape != (EXECUTE, 7):
        raise RuntimeError("Expected one complete Square chunk")
    return actions, saved[0]


def paired_reports(paths, count):
    reports = {mode: json.loads(path.read_text()) for mode, path in paths.items()}
    starts = [[(e["seed"], e["state_sha256"]) for e in r["episodes"]] for r in reports.values()]
    if any(s != starts[0] or len(s) != count for s in starts):
        raise RuntimeError("The temporal variants used different physical starts")
    successes = {m: np.array([int(e["success"]) for e in r["episodes"]]) for m, r in reports.items()}
    indices = np.random.default_rng(101).integers(count, size=(10_000, count))
    comparisons = {}
    for a, b in (("learned", "mean"), ("mean", "uniform"), ("learned", "uniform")):
        d = successes[a] - successes[b]
        comparisons[f"{a}_minus_{b}"] = dict(wins=int((d > 0).sum()), losses=int((d < 0).sum()),
                                                 delta_pp=100 * float(d.mean()),
                                                 ci95_pp=np.percentile(100 * d[indices].mean(1), [2.5, 97.5]).tolist())
    return dict(starts=starts[0], successes={mode: int(s.sum()) for mode, s in successes.items()}, comparisons=comparisons)


def summarize_changes(validation):
    result = {}
    for mode in MODES[1:]:
        rows = [row["changes"][mode] for row in validation]
        result[mode] = dict(
            translation_rmse=float(np.sqrt(np.mean([row["translation_rmse"] ** 2 for row in rows]))),
            rotation_rmse=float(np.sqrt(np.mean([row["rotation_rmse"] ** 2 for row in rows]))),
            gripper_changes=sum(row["gripper_changes"] for row in rows),
            gripper_commands=len(rows) * EXECUTE,
        )
    return result


def evaluate(args, archive):
    import h5py

    from robomimic_square_parent_prior import OBS_KEYS, action_changes
    from robomimic_square_tree import replay, rollout_bank
    from robomimic_square_tree_exits import load_trained

    policy, parent, snapshot = load_trained(args)
    archived_arm = archive["arms"][args.arm]
    if (parent["task"] != "square" or not policy.model.hierarchical or policy.model.exit_depth != 24
            or snapshot["weights_sha256"] != archived_arm["weights_sha256"]
            or parent["dataset_sha256"] != archive["dataset_sha256"] or sha256(args.dataset) != archive["dataset_sha256"]):
        raise ValueError("Expected the exact Square K-34 checkpoint and dataset from the routing archive")
    demo_ids = sorted(parent["episode_splits"]["train"])
    n_train = min(args.train_demos, len(demo_ids))
    train_demos = np.random.default_rng(TRAIN_SAMPLE_SEED).choice(demo_ids, size=n_train, replace=False).tolist()
    val_demos = list(dict.fromkeys(r["demo"] for r in archived_arm["rows"]))[:args.validation_demos]
    if not train_demos or not val_demos or not set(val_demos) <= set(parent["episode_splits"]["valid"]) \
            or set(train_demos) & set(val_demos):
        raise ValueError("Expected disjoint training and archived validation demonstration IDs")

    def obs(demo, step):
        group = source["data"][demo]["obs"]
        return {key: group[key][step] for key in OBS_KEYS}

    with h5py.File(args.dataset, "r") as source:
        train = []
        for demo in train_demos:
            last = len(source["data"][demo]["actions"]) - HORIZON
            if last >= 0:
                train.extend((demo, int(step)) for step in np.linspace(0, last, min(4, last + 1), dtype=int))
        if not train:
            raise ValueError("No complete training windows for the mean geometry")
        mean = torch.stack([capture(policy, obs(demo, step))[1] for demo, step in train]).double().mean(0).float()
        geometry = {"learned": None, "mean": mean.to(policy.device), "uniform": uniform_leaves(policy.device)}
        validation = []
        for row in archived_arm["rows"]:
            demo, step = row["demo"], row["step"]
            if demo not in val_demos:
                continue
            observation = obs(demo, step)
            actions, learned = capture(policy, observation)
            if not validation and not np.array_equal(actions, capture(policy, observation)[0]):
                raise RuntimeError("Learned baseline changed under a repeated observation")
            changes = {}
            for mode in ("mean", "uniform"):
                with freeze_partition(policy.model, geometry[mode]):
                    variant, leaves = capture(policy, observation)
                if not torch.equal(leaves, geometry[mode].cpu()):
                    raise RuntimeError(f"{mode} partition did not reach the leaf decoder")
                changes[mode] = action_changes(actions, variant)
            validation.append(dict(demo=demo, phase=row["phase"], step=step, changes=changes,
                                   archived_leaf_max_abs=float((learned - torch.as_tensor(row["nodes"]["leaves"])).abs().max())))

    if not validation:
        raise RuntimeError("No archived validation frames were compared")
    output = args.out / "offline.json"
    report = dict(arm=args.arm, weights_sha256=snapshot["weights_sha256"], dataset_sha256=parent["dataset_sha256"],
                  archive_sha256=sha256(args.archive), script_sha256=sha256(Path(__file__)),
                  horizon=HORIZON, execute=EXECUTE, train_sample_seed=TRAIN_SAMPLE_SEED,
                  train=[list(row) for row in train], mean_leaves=mean.tolist(), validation=validation,
                  commands=dict(overall=summarize_changes(validation), by_phase={
                      phase: summarize_changes([row for row in validation if row["phase"] == phase])
                      for phase in sorted({row["phase"] for row in validation})}))
    if output.exists() and json.loads(output.read_text()) != report:
        raise RuntimeError("Offline inputs or commands changed since the previous run")
    write_json(output, report)
    print(args.arm, report["commands"]["overall"], flush=True)
    if args.count:
        bank = rollout_bank(parent, None, args.seed_start, args.count)
        paths = {mode: args.out / f"{mode}.json" for mode in MODES}
        snapshot = dict(snapshot, manifest=args.run / "train.json")
        original_metadata = policy.rollout_metadata
        for mode in MODES:
            metadata_payload = dict(temporal_geometry=mode, geometry_report_sha256=sha256(output))
            policy.rollout_metadata = lambda payload=metadata_payload: dict(original_metadata(), **payload)
            with freeze_partition(policy.model, geometry[mode]):
                replay(policy, parent, snapshot, bank, paths[mode])
        write_json(args.out / "paired.json", paired_reports(paths, args.count))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--archive", required=True, type=Path)
    commands = parser.add_subparsers(dest="command", required=True)
    measure = commands.add_parser("describe")
    measure.add_argument("--out", required=True, type=Path)
    run = commands.add_parser("evaluate")
    run.add_argument("--arm", required=True)
    run.add_argument("--run", required=True, type=Path)
    run.add_argument("--dataset", default=SQUARE_ROOT / "full_image.hdf5", type=Path)
    run.add_argument("--out", required=True, type=Path)
    run.add_argument("--device", default="cuda:0")
    run.add_argument("--train-demos", default=24, type=int)
    run.add_argument("--validation-demos", default=20, type=int)
    run.add_argument("--count", default=0, type=int)
    run.add_argument("--seed-start", type=int)
    args = parser.parse_args()
    archive = json.loads(args.archive.read_text())
    if args.command == "describe":
        write_json(args.out, dict(source_sha256=sha256(args.archive), **describe_archive(archive)))
        return
    if (args.count < 0 or bool(args.count) != (args.seed_start is not None)
            or args.train_demos <= 0 or args.validation_demos <= 0 or args.arm not in archive["arms"]):
        parser.error("Choose an archived arm, positive sample budgets and a seed start for rollouts")
    args.profile = "v100"
    with lock_output(args.out / "offline.json"):
        evaluate(args, archive)


if __name__ == "__main__":
    main()
