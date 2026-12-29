"""Summarize matched training curves and paired Square rollout failures."""
import argparse
import json
from pathlib import Path

import numpy as np

from robomimic_can_replay import sha256, write_json
from robomimic_measurements import episodes, start_keys
from square_libero_joint_sr import paired_sr, square, square_panel


def matched_training(paths, trace_dirs=()):
    result = {}
    manifests = [(path, json.loads(path.read_text())) for path in paths]
    baselines = {sha256(path): manifest["seed"] for path, manifest in manifests
                 if not manifest.get("continuation")}
    used_traces = set()
    traces = {}
    for folder in trace_dirs:
        pair = [folder / f"{mode}_trace.json"
                for mode in ("parents_attn24", "progressive_flat_attn24")]
        tree, flat = (json.loads(path.read_text()) for path in pair)
        config = tree["config"]
        baseline = config["start_manifest_sha256"]
        if (flat["config"]["start_manifest_sha256"] != baseline or baseline not in baselines
                or any(trace["config"]["seed"] != baselines[baseline] for trace in (tree, flat))):
            raise ValueError("Explicit traces must match the hash and seed of a supplied starting manifest")
        for trace in (tree, flat):
            start = trace["config"].get("history_start_update", trace["config"].get("start_update", 4500))
            if [row["step"] for row in trace["updates"]] != list(range(start + 1, start + 1 + len(trace["updates"]))):
                raise ValueError("The trace is incomplete or contains nonconsecutive updates")
        if baseline in traces:
            raise ValueError("Supply only one pair of traces for each starting manifest")
        traces[baseline] = (pair, (tree, flat))
    for path, manifest in manifests:
        if manifest["status"] != "completed" or not manifest["full"] or not manifest["matched_readout"]:
            raise ValueError("Use completed full-training manifests")
        seed = str(manifest["seed"])
        tree, flat = (manifest[m] for m in ("parents_attn24", "progressive_flat_attn24"))
        if any(tree[k] != flat[k] for k in ("batch_schedule_sha256", "validation_windows", "dataset_sha256")):
            raise ValueError("Paired training reports used different batches or validation inputs")
        variants = {}
        continuation = manifest.get("continuation")
        trace_pair = None
        if continuation:
            anchor = continuation["start_manifest_sha256"]
            if baselines.get(anchor) != manifest["seed"]:
                raise ValueError("The continuation does not match a supplied starting manifest and seed")
            trace_pair = traces.get(anchor)
            if trace_pair is not None:
                used_traces.add(anchor)
        for i, (name, report) in enumerate((("tree", tree), ("progressive_flat", flat))):
            if continuation:
                arm = ("parents_attn24", "progressive_flat_attn24")[i]
                contract = dict(continuation)
                codes = manifest.get("continuation_code_sha256_by_arm", {})
                if arm in codes:
                    contract["training_code_sha256"] = codes[arm]
                if report.get("continuation", continuation) != contract:
                    raise ValueError("The checkpoint contains mixed continuation contracts")
                step = manifest["updates"]
                validation = {str(step): report["validation"]}
                trace = trace_pair[1][i] if trace_pair else None
                rows = []
                if trace is not None:
                    cycle = str(9000 if step <= 9000 else 18000)
                    if trace.get("stage_contracts", {}).get(cycle, trace["config"]) != contract:
                        raise ValueError("The continuation traces do not match the checkpoint manifest")
                    validation = {key: value for key, value in trace["validation"].items() if int(key) <= step}
                    rows = [row for row in trace["updates"] if row["step"] <= step]
                    start = continuation.get("history_start_update", continuation.get("start_update", 4500))
                    if ([row["step"] for row in rows] != list(range(start + 1, step + 1))
                            or validation.get(str(step)) != report["validation"] or str(start) not in validation):
                        raise ValueError("The trace is incomplete or differs from the published validation")
                variants[name] = dict(validation=validation, updates=rows)
            else:
                variants[name] = dict(initial_validation=report["initial_validation"],
                                      final_validation=report["final_validation"],
                                      training_loss=[dict(step=row["step"], loss=row["loss"])
                                                     for row in report["updates"]])
        entry = dict(source_sha256=sha256(path), variants=variants)
        if continuation:
            entry.update(continuation=continuation, traces_available=trace_pair is not None)
            if trace_pair:
                entry["trace_sha256"] = [sha256(p) for p in trace_pair[0]]
            checkpoints = result.setdefault(seed, {}).setdefault("continuations", {})
            step = str(manifest["updates"])
            if step in checkpoints:
                raise ValueError("Duplicate training checkpoint")
            checkpoints[step] = entry
        else:
            seed_result = result.setdefault(seed, {})
            if "variants" in seed_result:
                raise ValueError("Duplicate baseline training checkpoint")
            seed_result.update(entry)
    if used_traces != traces.keys():
        raise ValueError("An explicit trace pair did not match any supplied continuation checkpoint")
    return result


def training_gain(tree_start, flat_start, tree_end, flat_end, start_pilots, end_pilots, count, end_step=9000):
    if end_step not in (9000, 13500, 18000):
        raise ValueError("Use one of the registered continuation budgets")
    initial, keys, seeds = square_panel(tree_start, flat_start)
    final, other_keys, other_seeds = square_panel(tree_end, flat_end)
    if keys != other_keys or len(keys) != count or seeds != other_seeds:
        raise ValueError("Both training budgets must use the complete common bank and seed order")
    if len(start_pilots) != len(seeds) or len(end_pilots) != len(seeds):
        raise ValueError("Supply the starting and final training manifest for each seed")
    fields = ("study_bank_sha256", "study_renderer", "gpu", "simulator_versions", "horizon",
              "execute", "plan_horizon", "temporal_ensemble", "exit_depth",
              "query_layers", "readout_geometry_sha256")
    for panel, paths, step in ((initial, start_pilots, 4500), (final, end_pilots, end_step)):
        for i, path in enumerate(paths):
            manifest = json.loads(path.read_text())
            manifest_hash = sha256(path)
            if (manifest["status"] != "completed" or not manifest["matched_readout"]
                    or not manifest["full"] or manifest["seed"] != seeds[i] or manifest["updates"] != step):
                raise ValueError(f"{path}: wrong training budget or seed")
            if step != 4500 and manifest["continuation"]["start_manifest_sha256"] != sha256(start_pilots[i]):
                raise ValueError(f"{path}: continuation belongs to another baseline")
            for plan, _ in (panel[i], panel[i + len(seeds)]):
                report = manifest[plan["policy_mode"]]
                if (plan["pilot_manifest_sha256"] != manifest_hash
                        or plan["checkpoint_sha256"] != report["weights_sha256"]
                        or plan["batch_schedule_sha256"] != report["batch_schedule_sha256"]):
                    raise ValueError(f"{path}: rollout differs from the training manifest")
    if any(any(a[k] != b[k] for k in fields) for (a, _), (b, _) in zip(initial, final, strict=True)):
        raise ValueError("The two training budgets use different rollout protocols")
    before, after = (np.asarray([[r["success"] for r in rows] for _, rows in panel])
                     for panel in (initial, final))
    if not np.isin(before, (0, 1)).all() or not np.isin(after, (0, 1)).all():
        raise ValueError("Success outcomes must be binary")
    tree, flat = np.split(after.astype(int) - before.astype(int), 2)
    difference = tree - flat
    rng = np.random.default_rng(616)
    draw_indices = rng.integers(count, size=(20000, count))

    def summary(values):
        draws = values[:, draw_indices].mean(axis=-1)
        def record(rows, samples):
            return dict(delta_pp=float(100 * rows.mean()),
                        ci95_pp=np.quantile(100 * samples, [.025, .975]).tolist(),
                        wins=int((rows > 0).sum()), losses=int((rows < 0).sum()),
                        agreement=float((rows == 0).mean()))
        return dict(joint=record(values, draws.mean(axis=0)),
                    per_seed={str(seed): record(values[i], draws[i]) for i, seed in enumerate(seeds)})

    return dict(role="exploratory", common_starts=count, seeds=seeds, depth=initial[0][0]["exit_depth"],
                resampling_unit="physical start shared by both budgets, architectures and seeds",
                bootstrap_draws=len(draw_indices), updates=[4500, end_step], tree_gain=summary(tree),
                architecture_delta={str(step): summary(values[:len(seeds)].astype(int) - values[len(seeds):].astype(int))
                                    for step, values in ((4500, before), (end_step, after))},
                progressive_flat_gain=summary(flat), difference_in_gain=summary(difference),
                successes={key: dict(tree=values[:len(seeds)].sum(axis=1).tolist(),
                                     progressive_flat=values[len(seeds):].sum(axis=1).tolist())
                           for key, values in (("4500", before), (str(end_step), after))},
                inputs={str(p): sha256(p) for p in (*tree_start, *flat_start, *tree_end, *flat_end,
                                                    *start_pilots, *end_pilots)})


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
    training.add_argument("--trace-dir", action="append", type=Path, default=[])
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
    gain = mode.add_parser("training-gain")
    for name in ("tree-start", "flat-start", "tree-end", "flat-end", "start-pilots", "end-pilots"):
        gain.add_argument(f"--{name}", nargs="+", required=True, type=Path)
    gain.add_argument("--count", type=int, default=64)
    gain.add_argument("--end-step", type=int, choices=(9000, 13500, 18000), default=9000)
    for command in (training, errors, interaction, named_depth, gain):
        command.add_argument("--out", required=True, type=Path)
    args = parser.parse_args()
    if args.mode == "training":
        result = matched_training(args.manifests, args.trace_dir)
    elif args.mode == "errors":
        result = discordant_starts(args.tree, args.flat)
    elif args.mode == "matched-depth":
        result = square(args.tree, args.flat)
        if result["common_starts"] != args.count:
            parser.error("Use the complete registered bank")
    elif args.mode == "training-gain":
        result = training_gain(args.tree_start, args.flat_start, args.tree_end, args.flat_end,
                               args.start_pilots, args.end_pilots, args.count, args.end_step)
    else:
        result = depth_interaction(args.tree16, args.flat16, args.tree24, args.flat24, args.count)
    write_json(args.out, result)


if __name__ == "__main__":
    main()
