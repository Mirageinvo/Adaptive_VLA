"""Compare two architectures on starts shared across models and training seeds."""
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np

from robomimic_can_replay import sha256, write_json
from robomimic_measurements import episodes, start_keys


def paired_sr(tree, flat, strata):
    """Resample starts within tasks, keeping all training seeds and both models together."""
    tree, flat, strata = np.asarray(tree, dtype=int), np.asarray(flat, dtype=int), np.asarray(strata)
    if (tree.ndim != 2 or tree.shape != flat.shape or tree.shape[0] < 2
            or tree.shape[1] != len(strata) or not len(strata)):
        raise ValueError("Expected the same nonempty panel for all seeds and both architectures")
    if not np.isin(tree, (0, 1)).all() or not np.isin(flat, (0, 1)).all():
        raise ValueError("Rollout outcomes must be binary")
    diff = tree - flat
    rng = np.random.default_rng(616)
    runs = np.zeros((len(diff), 20000))
    for group in np.unique(strata):
        idx = np.flatnonzero(strata == group)
        draws = rng.choice(idx, size=(20000, len(idx)), replace=True)
        runs += np.stack([row[draws].sum(axis=-1) for row in diff])
    runs *= 100 / len(strata)

    def report(delta, draws):
        return dict(delta_pp=float(100 * delta.mean()), wins=int((delta > 0).sum()),
                    losses=int((delta < 0).sum()), ci95_pp=np.quantile(draws, [.025, .975]).tolist())

    return dict(common_starts=len(strata), tree_successes=tree.sum(axis=1).tolist(),
                flat_successes=flat.sum(axis=1).tolist(),
                per_seed=[report(values, samples) for values, samples in zip(diff, runs, strict=True)],
                joint=report(diff, runs.mean(axis=0)))


def square_panel(tree, flat):
    n = len(tree)
    if n < 2 or len(flat) != n:
        raise ValueError("Supply matching Tree and Progressive Flat panels with at least two seeds")
    paths = [*tree, *flat]
    reports = [episodes(p) for p in paths]
    expected_modes = ("parents_attn24",) * n + ("progressive_flat_attn24",) * n
    protocol = ("study_bank_sha256", "study_renderer", "gpu", "simulator_versions", "horizon",
                "execute", "plan_horizon", "temporal_ensemble", "exit_depth", "query_layers",
                "readout_geometry_sha256")
    first_plan, first_rows = reports[0]
    keys = start_keys(first_rows, True)
    for (plan, rows), mode in zip(reports, expected_modes, strict=True):
        if plan.get("policy_mode") != mode:
            raise ValueError("Supply Tree reports followed by the matching Progressive Flat reports")
        if (any(plan[k] != first_plan[k] for k in protocol)
                or not plan["matched_readout"] or start_keys(rows, True) != keys):
            raise ValueError("Square requires the same matched geometry, renderer, bank and physical starts")
    for (left, _), (right, _) in zip(reports[:n], reports[n:], strict=True):
        if any(left[k] != right[k]
               for k in ("training_seed", "pilot_manifest_sha256", "batch_schedule_sha256")):
            raise ValueError("Square arm reports do not belong to the same training pair")
    seeds = [r[0]["training_seed"] for r in reports[:n]]
    if len(set(seeds)) != n:
        raise ValueError("Supply different training seeds")
    return reports, keys, seeds


def square(tree, flat):
    reports, keys, seeds = square_panel(tree, flat)
    first_plan, _ = reports[0]
    outcomes = [[row["success"] for row in rows] for _, rows in reports]
    return dict(seeds=seeds, depth=first_plan["exit_depth"],
                inputs={str(p): sha256(p) for p in (*tree, *flat)},
                **paired_sr(outcomes[:len(seeds)], outcomes[len(seeds):], np.zeros(len(keys))))


def libero(tree, flat, starts_limit=None, *, depth=16):
    if depth not in (8, 16, 24):
        raise ValueError("LIBERO depth must be 8, 16 or 24")
    roots = (tree, flat)
    plans = [json.loads((root / "plan.json").read_text()) for root in roots]
    fields = ("starts", "source_plan_sha1", "archive_contract", "bar_revision", "n_envs", "env_seed", "bounds")
    if (any(plans[0][f] != plans[1][f] for f in fields)
            or any(plans[0]["bank"][k] != plans[1]["bank"][k] for k in ("bank_id", "files"))
            or ({k: v for k, v in plans[0]["setup"].items() if k != "ckpt"}
                != {k: v for k, v in plans[1]["setup"].items() if k != "ckpt"})):
        raise ValueError("LIBERO plans do not use the same frozen starts or rollout protocol")
    outcomes, tasks, inputs, blocks = [[], [], [], []], [], {}, []
    dirs = [(root, f"{mode}_s{seed}_d{depth}", plan) for root, mode, plan in
            zip(roots, ("parents_attn24", "flat_attn24"), plans, strict=True) for seed in (0, 1)]
    hashes = {root: hashlib.sha1((root / "plan.json").read_bytes()).hexdigest() for root in roots}
    for task, starts in sorted(plans[0]["starts"].items(), key=lambda x: int(x[0])):
        for start in starts:
            if starts_limit is not None and len(tasks) >= starts_limit:
                break
            paths = [root / "rollouts" / arm / f"t{task}_i{start}.json" for root, arm, _ in dirs]
            if not all(p.is_file() for p in paths):
                continue
            checks = ("init_state_id", "init_hash", "init_hash_full", "rollout_seed")
            baseline = plans[0]["baseline"][f"{task}:{start}"]["episodes"]
            expected = [tuple(r[k] for k in checks) for r in baseline]
            for i, (p, (root, arm, plan)) in enumerate(zip(paths, dirs, strict=True)):
                raw = p.read_bytes()
                data = json.loads(raw)
                joint, info = data["joint"], plan["arms"][arm]["spec"]
                if (joint["label"] != arm or joint["k34_depth"] != depth
                        or joint["k34_plan_sha1"] != hashes[root]
                        or joint["k34_ckpt_sha1"] != info["ckpt_sha1"]
                        or joint["k34_source_sha1"] != info["source"]["ckpt_sha1"]
                        or len(expected) != plan["n_envs"]
                        or [tuple(r[k] for k in checks) for r in data["episodes"]] != expected):
                    raise ValueError(f"LIBERO archived protocol mismatch in {p}")
                outcomes[i].extend(r["success"] for r in data["episodes"])
                inputs[str(p)] = hashlib.sha256(raw).hexdigest()
            blocks.append([int(task), start])
            tasks.extend([int(task)] * len(expected))
    if starts_limit is not None and len(tasks) != starts_limit:
        raise ValueError(f"Expected {starts_limit} common starts, found {len(tasks)}")
    return dict(seeds=[0, 1], depth=depth, blocks=blocks, inputs=inputs,
                plan_sha256={str(root): sha256(root / "plan.json") for root in roots},
                **paired_sr(outcomes[:2], outcomes[2:], tasks))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("suite", choices=("square", "libero"))
    parser.add_argument("--tree", type=Path, nargs="+", required=True)
    parser.add_argument("--flat", type=Path, nargs="+", required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--starts-limit", type=int)
    parser.add_argument("--depth", type=int, choices=(8, 16, 24), help="LIBERO exit depth (default: 16)")
    args = parser.parse_args()
    if args.suite == "libero" and len(args.tree) == len(args.flat) == 1:
        if args.starts_limit is not None and (args.starts_limit < 5 or args.starts_limit % 5):
            parser.error("Choose a positive limit in complete five-episode LIBERO blocks")
        result = libero(args.tree[0], args.flat[0], args.starts_limit, depth=args.depth or 16)
    elif (args.suite == "square" and len(args.tree) == len(args.flat) == 2
          and args.starts_limit is None and args.depth is None):
        result = square(args.tree, args.flat)
    else:
        parser.error("Supply one LIBERO rollout root or two Square rollout reports per architecture")
    write_json(args.out, result)


if __name__ == "__main__":
    main()
