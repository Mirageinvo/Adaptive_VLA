"""Pin Robomimic checkpoints before evaluation and export matched-scene results."""
import argparse
import csv
import hashlib
import json
from pathlib import Path

import numpy as np

from k34_model import ARCH as EXIT_ARCHITECTURES
from robomimic_actions import DIM, EXECUTE, HORIZON, action_spec
from robomimic_can_replay import sha256, write_json
from robomimic_tasks import TASKS, camera_keys, task_from_env


def read(path):
    return json.loads(path.read_text())


def named(values, convert=Path):
    items = {}
    for value in values:
        name, sep, path = value.partition("=")
        if not sep or not name or not path or name in items:
            raise ValueError(f"Expected a unique label=value, received {value}")
        items[name] = convert(path)
    return items


def linked_parent(path, manifest, field, prefix):
    parent_path = Path(manifest[field]) / "train.json"
    parent = read(parent_path)
    weights = parent if "weights_sha256" in parent else parent["best"]
    if (parent["status"] != "completed" or sha256(parent_path) != manifest.get(f"{prefix}_train_sha256")
            or weights["weights_sha256"] != manifest.get(f"{prefix}_weights_sha256")
            or parent.get("dataset_sha256") != manifest.get("dataset_sha256")):
        raise ValueError(f"{path}: signed {prefix} checkpoint does not match")
    return parent_path, parent


def training_identity(path, manifest):
    architecture = manifest.get("architecture")
    task = manifest.get("task")
    mode = manifest.get("mode")
    if architecture in EXIT_ARCHITECTURES.values():
        derived_mode = next(name for name, arch in EXIT_ARCHITECTURES.items() if arch == architecture)
        if mode is not None and mode != derived_mode:
            raise ValueError(f"{path}: K-34 architecture disagrees with mode")
        mode = derived_mode
        if task is None:
            parent_path, parent = linked_parent(path, manifest, "source", "source")
            if parent.get("mode") != mode or parent["step"] != manifest["source_step"]:
                raise ValueError(f"{path}: K-34 architecture or step disagrees with the source")
            task, _ = training_identity(parent_path, parent)
    elif task is None and "base_run" in manifest:
        parent_path, parent = linked_parent(path, manifest, "base_run", "base")
        task = parent.get("task")
        if task is not None and task_from_env(parent["env_metadata"]) != task:
            raise ValueError(f"{parent_path}: task and environment disagree")
    if task not in TASKS:
        raise ValueError(f"{path}: no verified Robomimic task")
    return task, mode or "fullbar"


def checkpoint(path, manifest=None):
    m = read(path) if manifest is None else manifest
    if m["status"] != "completed":
        raise ValueError(f"{path}: incomplete checkpoint")
    weights = m if "weights_sha256" in m else m["best"]
    if sha256(path.parent / weights["weights"]) != weights["weights_sha256"]:
        raise ValueError(f"{path}: weights changed")
    task, mode = training_identity(path, m)
    return dict(manifest=str(path.resolve()), train_sha256=sha256(path),
                weights_sha256=weights["weights_sha256"], step=m.get("step", weights.get("step")),
                seed=m["seed"], task=task, mode=m.get("architecture", mode))


def policy_contract(plan):
    spec = action_spec(plan)
    mode = plan.get("policy_mode", "fullbar")
    contract = dict(architecture=plan.get("architecture", "fullbar" if mode == "fullbar" else "k26"),
                    policy_mode=mode, exit_depth=plan.get("exit_depth"), execute=plan.get("execute", spec.execute),
                    plan_horizon=plan.get("plan_horizon", spec.horizon),
                    temporal_ensemble=plan.get("temporal_ensemble", False))
    if spec.action_dim != DIM:
        contract["action_dim"] = spec.action_dim
    fields = ("parent_feature", "temporal_geometry", "variant_sha256")
    variant = {key: plan[key] for key in fields if key in plan} if any(
        key in plan for key in ("parent_feature", "variant_sha256")) else {}
    if variant and (set(variant) != set(fields) or variant["parent_feature"] not in ("own", "level_mean")
                    or variant["temporal_geometry"] not in ("learned", "uniform")):
        raise ValueError("Incomplete or invalid mechanism policy identity")
    contract.update(variant)
    return contract


def freeze_arm(path, exit_depth):
    m = read(path)
    entry = checkpoint(path, m)
    arch = m.get("architecture", "")
    contract = policy_contract(dict(m, policy_mode=m.get("policy_mode", m.get("mode", "fullbar"))))
    if arch in EXIT_ARCHITECTURES.values():
        if exit_depth is None or exit_depth not in m.get("depths", (8, 16, 24)):
            raise ValueError(f"{path}: select a trained K-34 exit with --exit-depth LABEL=DEPTH")
        _, mode = training_identity(path, m)
        contract.update(exit_depth=exit_depth, policy_mode=mode,
                        execute=m.get("execute", EXECUTE), plan_horizon=HORIZON)
    elif exit_depth is not None:
        raise ValueError(f"{path}: this policy does not have selectable exits")
    return dict(entry, policy=contract, episode_horizon=TASKS[entry["task"]].horizon)


def verify_square_recipe(seed, tree, flat, tree_parent, flat_parent):
    for depth, (tree_run, flat_run) in enumerate(((tree_parent, flat_parent), (tree, flat))):
        tree_m, flat_m = (read(run / "train.json") for run in (tree_run, flat_run))
        expected = 4500 if depth else 16000
        for run, manifest, mode in ((tree_run, tree_m, "parents_attn24"), (flat_run, flat_m, "flat_attn24")):
            if (manifest.get("seed") != seed or manifest.get("step") != expected
                    or training_identity(run / "train.json", manifest) != ("square", mode)
                    or (depth and (manifest["warm_updates"], manifest["main_updates"]) != (500, 4000))):
                raise ValueError(f"Expected Square seed {seed}, {mode}, {expected} updates")
        keys = ("dataset_sha256", "dtype", "accumulation")
        if depth:
            keys += ("loss", "warm_lr", "joint_lr", "joint_lr_warm", "joint_lr_floor", "val_windows")
        else:
            keys += ("lr", "window_counts", "valid_windows")
        if any(tree_m[key] != flat_m[key] for key in keys):
            raise ValueError(f"Square seed {seed}: Tree and Flat used different training recipes")


def episodes(path, *, allow_partial=False):
    r = read(path)
    rows, p = r["episodes"], r["plan"]
    seeds = [e["seed"] for e in rows]
    states = [e["state_sha256"] for e in rows]
    incomplete = allow_partial and r["status"] == "incomplete"
    planned = p["seeds"][:len(rows)] if incomplete else p["seeds"]
    if (not (r["status"] == "completed" or incomplete) or (not rows and not incomplete)
            or planned != seeds or len(set(seeds)) != len(rows)
            or len(set(states)) != len(rows) or any(e["success"] not in (0, 1) for e in rows)):
        raise ValueError(f"{path}: incomplete or invalid rollout")
    if any("first_success_step" in row and row["first_success_step"] != (row["steps"] if row["success"] else None)
           for row in rows):
        raise ValueError(f"{path}: first success disagrees with the terminal outcome")
    return p, rows


def freeze(args):
    paths, exits = named(args.arm), named(args.exit_depth, int)
    if not exits.keys() <= paths.keys():
        raise ValueError("Unknown arm in --exit-depth")
    arms = {key: freeze_arm(path, exits.get(key)) for key, path in paths.items()}
    averages = named(getattr(args, "named_seed_average", []), lambda spec: spec.split(","))
    for pair in args.pair:
        left, sep, right = pair.partition(":")
        if not sep or left == right or left not in arms or right not in arms:
            raise ValueError(f"Unknown or invalid frozen contrast {pair}")
    for name, comparisons in averages.items():
        if len(comparisons) < 2 or len(set(comparisons)) != len(comparisons) or not set(comparisons) <= set(args.pair):
            raise ValueError(f"{name}: seed averages require distinct contrasts already in the plan")
        seeds = [arms[pair.split(":")[0]]["seed"] for pair in comparisons]
        if len(set(seeds)) != len(seeds):
            raise ValueError(f"{name}: seed average repeats a training seed")
    parents = named(getattr(args, "parent", []), str)
    manifests = {name: read(path) for name, path in paths.items()} if parents else {}
    for child, parent in parents.items():
        m = manifests[child]
        prefix = "source" if arms[child]["policy"]["exit_depth"] is not None else "base"
        if (m.get(f"{prefix}_train_sha256") != arms[parent]["train_sha256"]
                or m.get(f"{prefix}_weights_sha256") != arms[parent]["weights_sha256"]
                or m.get("dataset_sha256") != manifests[parent].get("dataset_sha256")):
            raise ValueError(f"{child}: training parent differs from {parent}")
    if len({a["task"] for a in arms.values()}) != 1 or args.count <= 0:
        raise ValueError("Freeze a nonempty bank for a single task")
    seeds = list(range(args.seed_start, args.seed_start + args.count))
    exclusions = {}
    for path in args.exclude:
        previous, rows = episodes(path, allow_partial=True)
        if set(seeds).intersection(previous["seeds"]):
            raise ValueError(f"Frozen seeds overlap {path}")
        exclusions[str(path.resolve())] = dict(sha256=sha256(path), states=[e["state_sha256"] for e in rows])
    plan = dict(arms=arms, seeds=seeds, exclusions=exclusions, bootstrap_draws=20000,
                bootstrap_seed=42, primary_pair=args.pair)
    if averages:
        plan["seed_averages"] = averages
    if parents:
        plan["parents"] = parents
        inputs = []
        for name in arms.keys() - parents.keys():
            m = manifests[name]
            task = task_from_env(m["env_metadata"])
            if task != m["task"]:
                raise ValueError(f"{name}: declared task and environment differ")
            inputs.append(dict(task=task, dataset_sha256=m["dataset_sha256"], env_metadata=m["env_metadata"],
                               cameras=camera_keys(task), image_size=m["image_size"]))
        if not inputs or any(item != inputs[0] for item in inputs):
            raise ValueError("Root checkpoints must share the controller and observations")
        protocol = inputs[0]
        payload = json.dumps(protocol, sort_keys=True, separators=(",", ":")).encode()
        plan["protocol_sha256"] = hashlib.sha256(payload).hexdigest()
        plan["protocol"] = json.loads(payload)
    if args.out.is_file() and getattr(args, "check_existing", False):
        if read(args.out) != plan:
            raise ValueError("Requested checkpoint, bank, or contrasts differ from the frozen plan")
        return
    if args.out.exists():
        raise ValueError("Use a fresh frozen plan")
    write_json(args.out, plan)


def verify_rollout_contract(path, p, entry):
    if p["train_sha256"] != entry["train_sha256"] or p["checkpoint_sha256"] != entry["weights_sha256"]:
        raise ValueError(f"{path}: checkpoint differs from pinned entry")
    if (policy_contract(p) != entry["policy"] or p["horizon"] != entry["episode_horizon"]
            or p.get("task", entry["task"]) != entry["task"]):
        raise ValueError(f"{path}: rollout policy differs from the frozen architecture, exit or execution settings")


def verify_rollout(path, frozen, label, reference=None):
    entry = frozen["arms"][label]
    p, rows = episodes(path)
    if (p["seeds"] != frozen["seeds"] or any(
            set(r["state_sha256"] for r in rows).intersection(exclusion["states"])
            for exclusion in frozen["exclusions"].values())):
        raise ValueError(f"{path}: differs from frozen bank or overlaps an earlier bank")
    verify_rollout_contract(path, p, entry)
    if frozen.get("parents") and entry["task"] == "tool_hang" and any("first_success_step" not in row for row in rows):
        raise ValueError(f"{path}: Tool Hang confirmation requires first_success_step")
    if frozen.get("protocol") and any(not {"rgb_sha256", "proprio_sha256"} <= row.keys() for row in rows):
        raise ValueError(f"{path}: the frozen protocol requires initial observation fingerprints")
    if reference is not None:
        prior, prior_rows = episodes(reference)
        if (p["reference_report_sha256"] != sha256(reference) or signature(p) != signature(prior)
                or start_keys(rows, bool(frozen.get("protocol"))) != start_keys(prior_rows, bool(frozen.get("protocol")))):
            raise ValueError(f"{path}: rollout is from another reference or simulator protocol")
    return p, rows


def verify(args):
    verify_rollout(args.report, read(args.plan), args.label, args.reference)


def signature(plan):
    return [plan.get(k, default) for k, default in (
        ("simulator_versions", None), ("horizon", None), ("plan_horizon", 20),
        ("execute", 8), ("temporal_ensemble", False),
    )]


def start_keys(rows, observations=False):
    fields = ("seed", "state_sha256")
    if observations:
        fields += ("rgb_sha256", "proprio_sha256")
    return [tuple(row[key] for key in fields) for row in rows]


def summarize_diff(diff, ids):
    return dict(delta_pp=100 * float(np.mean(diff)), wins=int(np.count_nonzero(diff > 0)),
                losses=int(np.count_nonzero(diff < 0)),
                ci95_pp=np.percentile(100 * diff[ids].mean(1), [2.5, 97.5]).tolist())


def save_csv(path, rows):
    if rows:
        with path.open("w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=list(dict.fromkeys(k for row in rows for k in row)))
            w.writeheader()
            w.writerows(rows)


def timing(path, weights, depth):
    report = read(path)
    if report["status"] != "completed":
        raise ValueError(f"{path}: timing incomplete")
    if report.get("weights_sha256") == weights and depth is not None:
        v = report["latency_ms"][str(depth)]
    else:
        entries = [name for name, a in report.get("policies", {}).items() if a.get("weights_sha256") == weights and a.get("depth") == depth]
        if len(entries) != 1:
            raise ValueError(f"{path}: timing has different weights or needs a depth")
        v = report["latency_ms"][entries[0]]["plan_ms"]
    return dict(latency_p50_ms=v["p50"], latency_p95_ms=v["p95"],
                latency_gpu=report.get("gpu") or report["setup"]["gpu"],
                latency_sha256=sha256(path))


def analyze(args):
    paths, times = named(args.arm), named(args.timing)
    frozen = read(args.plan) if args.plan else None
    pinned = {name: checkpoint(path) for name, path in named(args.train).items()}
    if frozen:
        if pinned or paths.keys() != frozen["arms"].keys():
            raise ValueError("Report labels must match the frozen plan")
        pinned = frozen["arms"]
        if any("policy" not in entry or "episode_horizon" not in entry for entry in pinned.values()):
            raise ValueError("The frozen plan predates policy pinning. Freeze the intended configuration before inspecting confirmation.")
        if "seed_averages" in frozen and args.pair and args.pair != frozen["primary_pair"]:
            raise ValueError("Requested contrasts differ from the frozen plan")
    if not set(pinned).issubset(paths) or not set(times).issubset(paths):
        raise ValueError("Unknown arm")
    data, inventory, records = {}, [], []
    at700 = {}
    bank = protocol = None
    for label, path in paths.items():
        parent = frozen.get("parents", {}).get(label) if frozen else None
        p, rows = (verify_rollout(path, frozen, label, paths[parent] if parent else None)
                   if frozen else episodes(path))
        keys = start_keys(rows, bool(frozen and frozen.get("protocol")))
        if bank is None:
            bank, protocol = keys, signature(p)
        if bank != keys or protocol != signature(p):
            raise ValueError(f"{path}: starts or simulator protocol differ")
        weights = p["checkpoint_sha256"]
        entry = pinned.get(label, {})
        if entry and (p["train_sha256"] != entry["train_sha256"] or weights != entry["weights_sha256"]):
            raise ValueError(f"{path}: checkpoint differs from pinned entry")
        data[label] = np.array([r["success"] for r in rows], dtype=int)
        row = dict(arm=label, step=entry.get("step"), seed=entry.get("seed"), mode=p.get("policy_mode", "fullbar"),
                   depth=p.get("exit_depth"), successes=int(data[label].sum()), episodes=len(rows),
                   sr=100 * float(data[label].mean()), report=str(path), report_sha256=sha256(path),
                   train_sha256=p["train_sha256"], weights_sha256=weights)
        if label in times:
            row.update(timing(times[label], weights, row["depth"]))
        if all("lift_progress" in episode for episode in rows):
            phases = [episode["lift_progress"] for episode in rows]
            row.update(grasped_episodes=sum(v["first_grasp_step"] is not None for v in phases),
                       median_max_cube_rise_m=float(np.median([v["max_cube_rise_m"] for v in phases])),
                       max_cube_rise_m=max(v["max_cube_rise_m"] for v in phases))
        if entry.get("task") == "tool_hang" and p["horizon"] == 800:
            at700[label] = np.array([bool(e["success"]) and e["steps"] <= 700 for e in rows], dtype=int)
            row.update(successes_at_700=int(at700[label].sum()), sr_at_700=100 * float(at700[label].mean()))
        inventory.append(row)
        records.extend(dict(arm=label, task=entry.get("task"), training_seed=row["seed"],
                            checkpoint_step=row["step"], depth=row["depth"],
                            model_calls=len(r.get("chunk_ms", [])),
                            timeout=not r["success"] and r.get("steps") == p["horizon"], **r) for r in rows)
    protocol = frozen or {}
    draws = np.random.default_rng(protocol.get("bootstrap_seed", 42)).integers(
        0, len(bank), (protocol.get("bootstrap_draws", 20000), len(bank)))
    pairs = []
    requested = args.pair or (frozen or {}).get("primary_pair") or [
        f"{name}:{next(iter(paths))}" for name in list(paths)[1:]
    ]
    for spec in requested:
        left, right = spec.split(":")
        a, b = data[left], data[right]
        pairs.append(dict(contrast=spec, n=len(bank), sr_left_pp=100 * a.mean(), sr_right_pp=100 * b.mean(),
                          both_success=int((a & b).sum()), both_failure=int(((1 - a) & (1 - b)).sum()),
                          **summarize_diff(a - b, draws)))
        if left in at700 and right in at700:
            a, b = at700[left], at700[right]
            pairs.append(dict(contrast=f"{spec} @700", n=len(bank), sr_left_pp=100 * a.mean(),
                              sr_right_pp=100 * b.mean(), both_success=int((a & b).sum()),
                              both_failure=int(((1 - a) & (1 - b)).sum()), **summarize_diff(a - b, draws)))
    if args.interaction:
        a, b, c, d = (data[key] for key in args.interaction)
        pairs.append(dict(contrast=" - ".join(("joint gain tree", "joint gain flat")),
                          **summarize_diff((a - b) - (c - d), draws)))
    averages = named(getattr(args, "named_seed_average", []), lambda spec: spec.split(","))
    if args.seed_average:
        averages["mean over training seeds"] = args.seed_average
    if "seed_averages" in protocol:
        if averages and averages != protocol["seed_averages"]:
            raise ValueError("Requested seed averages differ from the frozen plan")
        averages = protocol["seed_averages"]
    for name, comparisons in averages.items():
        diff = []
        for spec in comparisons:
            a, b = spec.split(":")
            diff.append(data[a] - data[b])
        # Each resample keeps all training seeds together for each physical scene.
        pairs.append(dict(contrast=name, **summarize_diff(np.mean(diff, axis=0), draws)))
    args.out.mkdir(parents=True, exist_ok=False)
    if args.plan:
        (args.out / "plan.json").write_bytes(args.plan.read_bytes())
    save_csv(args.out / "inventory.csv", inventory)
    save_csv(args.out / "paired.csv", pairs)
    (args.out / "episodes.jsonl").write_text("".join(json.dumps(r, sort_keys=True) + "\n" for r in records))
    if times:
        write_json(args.out / "latency.json", {a: read(path) for a, path in times.items()})
    lines = ["# Robomimic paired measurements", "", "| Policy | Successes | SR | Plan p50 | Plan p95 |",
             "|---|---:|---:|---:|---:|"]
    lines.extend(f'| {r["arm"]} | {r["successes"]}/{r["episodes"]} | {r["sr"]:.2f}% | '
                 f'{r.get("latency_p50_ms", "—")} | {r.get("latency_p95_ms", "—")} |' for r in inventory)
    if at700:
        lines.extend(("", "| Tool Hang policy | SR@700 | SR@800 |", "|---|---:|---:|"))
        lines.extend(f'| {r["arm"]} | {r["sr_at_700"]:.2f}% | {r["sr"]:.2f}% |'
                     for r in inventory if r["arm"] in at700)
    if any("grasped_episodes" in r for r in inventory):
        lines.extend(("", "| Lift policy | Grasped episodes | Median max rise (m) | Max rise (m) |",
                      "|---|---:|---:|---:|"))
        lines.extend(f'| {r["arm"]} | {r["grasped_episodes"]}/{r["episodes"]} | '
                     f'{r["median_max_cube_rise_m"]:.4f} | {r["max_cube_rise_m"]:.4f} |'
                     for r in inventory if "grasped_episodes" in r)
    lines.extend(("", "| Contrast | ΔSR (pp) | 95% paired CI | W/L |", "|---|---:|---:|---:|"))
    lines.extend(f'| {r["contrast"]} | {r["delta_pp"]:+.2f} | [{r["ci95_pp"][0]:+.2f}, '
                 f'{r["ci95_pp"][1]:+.2f}] | {r["wins"]}/{r["losses"]} |' for r in pairs)
    (args.out / "results.md").write_text("\n".join(lines) + "\n")
    if args.plot:
        from matplotlib import pyplot as plt
        fig, ax = plt.subplots(figsize=(8, max(2.5, .5 * len(inventory))))
        labels = [r["arm"] for r in inventory]
        ax.barh(labels, [r["sr"] for r in inventory])
        ax.set(xlim=(0, 100), xlabel="Success rate (%)")
        ax.invert_yaxis()
        fig.savefig(args.out / "success_rate.png", dpi=180, bbox_inches="tight")
        plt.close(fig)
        timed = [r for r in inventory if "latency_p50_ms" in r]
        if timed:
            fig, ax = plt.subplots(figsize=(8, 5))
            for r in timed:
                x, y = r["latency_p50_ms"], r["sr"]
                ax.scatter(x, y)
                ax.annotate(r["arm"], (x, y), xytext=(4, 5), textcoords="offset points")
            ax.set(xlabel="Median plan latency (ms)", ylabel="Success rate (%)", ylim=(0, 105))
            fig.savefig(args.out / "success_latency.png", dpi=180, bbox_inches="tight")
            plt.close(fig)
        curves = {}
        for r in inventory:
            if r["step"] is not None:
                curves.setdefault((r["mode"], r["seed"], r["depth"]), []).append((r["step"], r["sr"]))
        if any(len(values) > 1 for values in curves.values()):
            fig, ax = plt.subplots(figsize=(8, 5))
            for (mode, seed, depth), values in curves.items():
                ax.plot(*zip(*sorted(values)), marker="o", label=f"{mode}, seed {seed}, depth {depth}")
            ax.set(xlabel="Optimizer updates", ylabel="Success rate (%)", ylim=(0, 105))
            ax.legend()
            fig.savefig(args.out / "success_training.png", dpi=180, bbox_inches="tight")
            plt.close(fig)


def select(args):
    candidates = []
    protocol = bank = None
    for step in args.steps:
        run = args.run / "checkpoints" / f"step_{step:06d}"
        m = read(run / "train.json")
        p, rows = episodes(run / args.report)
        keys = [(e["seed"], e["state_sha256"]) for e in rows]
        if bank is None:
            bank, protocol = keys, signature(p)
        if (bank != keys or protocol != signature(p) or m["step"] != step or m["status"] != "completed"
                or p["train_sha256"] != sha256(run / "train.json") or p["checkpoint_sha256"] != m["weights_sha256"]):
            raise ValueError(f"{run}: selection grid is not comparable")
        candidates.append((-sum(r["success"] for r in rows), m["valid_loss"], step, run))
    selected = min(candidates)[-1]
    checkpoint(selected / "train.json")
    print(selected)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    modes = parser.add_subparsers(required=True)
    freeze_cli = modes.add_parser("freeze")
    freeze_cli.set_defaults(run_command=freeze)
    freeze_cli.add_argument("--seed-start", type=int, required=True)
    freeze_cli.add_argument("--count", type=int, default=256)
    freeze_cli.add_argument("--exclude", type=Path, action="append", default=[])
    freeze_cli.add_argument("--exit-depth", action="append", default=[], metavar="LABEL=DEPTH")
    freeze_cli.add_argument("--parent", action="append", default=[], metavar="CHILD=PARENT")
    freeze_cli.add_argument("--check-existing", action="store_true")
    verification = modes.add_parser("verify")
    verification.set_defaults(run_command=verify)
    verification.add_argument("--plan", type=Path, required=True)
    verification.add_argument("--report", type=Path, required=True)
    verification.add_argument("--label", required=True)
    verification.add_argument("--reference", type=Path)
    analysis = modes.add_parser("analyze")
    analysis.set_defaults(run_command=analyze)
    analysis.add_argument("--train", action="append", default=[])
    analysis.add_argument("--timing", action="append", default=[])
    analysis.add_argument("--plan", type=Path)
    analysis.add_argument("--interaction", nargs=4)
    analysis.add_argument("--seed-average", nargs="+")
    for cli in (analysis, freeze_cli):
        cli.add_argument("--named-seed-average", action="append", default=[], metavar="NAME=LEFT:RIGHT,...")
    analysis.add_argument("--plot", action="store_true")
    for cli in (analysis, freeze_cli):
        cli.add_argument("--arm", action="append", required=True)
        cli.add_argument("--pair", action="append", default=[])
        cli.add_argument("--out", type=Path, required=True)
    selection = modes.add_parser("select")
    selection.set_defaults(run_command=select)
    selection.add_argument("--run", type=Path, required=True)
    selection.add_argument("--steps", type=int, nargs="+", required=True)
    selection.add_argument("--report", default="replay_dev32.json")
    args = parser.parse_args()
    args.run_command(args)
