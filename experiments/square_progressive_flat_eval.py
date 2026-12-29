"""Closed-loop rollout and paired A/A audit for the matched Square comparison."""
import argparse
from collections import Counter
import hashlib
import json
from pathlib import Path
from types import SimpleNamespace
from uuid import uuid4

import numpy as np
import torch

import k34_model
import k34_progressive_flat
from robomimic_can_bar_eval import restore_trainable, seeded_bank
from robomimic_can_replay import sha256, write_json
from robomimic_measurements import episodes, start_keys, summarize_diff
from robomimic_square_tree import TreePolicy, replay
from robomimic_square_tree_exits import source_hashes
from smolvla_prepare import digest, read
from square_progressive_flat_pilot import new_policy
from tree_ablation_manifest import freeze_json
from tree_ablation_square import require_renderer


ARMS = ("parents_attn24", k34_progressive_flat.MODE)
AA_FIELDS = ("first_plan_sha256", "success", "first_success_step", "replans", "termination")


class MatchedPolicy(TreePolicy):
    record_mechanism_plans = True

    def start_episode(self):
        self.first_plan_sha256 = None
        super().start_episode()

    def plan_chunk(self, inputs, state):
        commands = super().plan_chunk(inputs, state)
        if self.first_plan_sha256 is None:
            self.first_plan_sha256 = hashlib.sha256(np.ascontiguousarray(commands).tobytes()).hexdigest()
        return commands

    def counter_problems(self):
        # Both paired architectures run the same query counts and routing
        # schedule, with one insertion at each of the two expansion points.
        if self.model.mode not in ARMS:
            raise ValueError("Expected a matched Square architecture")
        return k34_model.counters_problems("parents_attn24", self.model.counters, self.model.exit_depth)

    def rollout_metadata(self):
        mode = self.model.mode
        return dict(super().rollout_metadata(),
                    architecture=k34_model.ARCH.get(mode, "k34_progressive_flat_exits"),
                    exit_depth=self.model.exit_depth, temporal_geometry="uniform", visual_parent=0.,
                    query_layers=sum(k34_model.expected_counters("parents_attn24", self.model.exit_depth)["active"]))


def load_matched_policy(args, mode, *, policy_type=MatchedPolicy):
    manifest = args.pilot / "pilot.json"
    contract = read(manifest)
    if contract["status"] != "completed" or not contract["matched_readout"]:
        raise ValueError("Use a completed matched comparison")
    fields = ("bar_weights_sha256", "dataset_sha256", "batch_schedule_sha256",
              "validation_windows", "query_layers", "readout_geometry_sha256")
    if any(contract[ARMS[0]][f] != contract[ARMS[1]][f] for f in fields):
        raise ValueError("The two training arms have different contracts")
    report = contract[mode]
    weights = args.pilot / f"{mode}.pt"
    if (not report["joint_exit_parity"] or not report["reload_parity"]
            or sha256(weights) != report["weights_sha256"]
            or sha256(args.base / "bar_weights.pt") != report["bar_weights_sha256"]):
        raise ValueError("The trained weights or BAR source differ from the pilot")
    sources = {**source_hashes(), "k34_progressive_flat.py": sha256(Path(k34_progressive_flat.__file__))}
    if any(contract["implementation_sha256"].get(k) != v for k, v in sources.items()):
        raise ValueError("Use the model sources recorded by the pilot")
    options = SimpleNamespace(**vars(args))
    options.seed, options.matched_readout = contract["seed"], True
    builder = k34_model.build
    if mode == k34_progressive_flat.MODE:
        model_type = k34_progressive_flat.build(torch)
        builder = lambda _: {"make": lambda _mode, *a, **kw: model_type(*a, matched_readout=True, **kw)}
    policy, parent = new_policy(options, mode, builder, policy_type=policy_type)
    if report["dataset_sha256"] != parent["dataset_sha256"]:
        raise ValueError("The BAR data contract differs from the pilot")
    restore_trainable(policy.model, weights)
    policy.model.eval()
    return policy, parent, report, manifest, contract


def compare_aa(first, second):
    a, left = episodes(first)
    b, right = episodes(second)
    a, b = dict(a), dict(b)
    identifiers = [p.pop("aa_run_id") for p in (a, b)]
    if (a != b or len(set(identifiers)) != 2 or len(left) != len(right)
            or start_keys(left, True) != start_keys(right, True)
            or any(not row.get("first_plan_sha256") for row in left + right)
            or any(x[k] != y[k] for x, y in zip(left, right, strict=True) for k in AA_FIELDS)):
        raise ValueError("A/A differs in metadata, initial observations, first commands or outcomes")
    return dict(plan=a, count=len(left), run_ids=identifiers, reports=[sha256(first), sha256(second)])


def reuse_audit_prefix(audit_path, checked, mode, depth, rows, policy, path):
    """Use one audited replicate as a paired prefix on the same device."""
    if path.exists() or len(rows) < checked["count"]:
        return
    paths = [audit_path.parent / f"{mode}_L{depth}_{replica}.json" for replica in ("a", "b")]
    if not all(p.is_file() for p in paths):
        return
    if compare_aa(*paths) != checked:
        raise ValueError("The A/A rollout files changed after the audit")
    plan, prefix = episodes(paths[0])
    if (plan["device"] != str(policy.device)
            or start_keys(prefix, True) != start_keys(rows[:len(prefix)], True)):
        return
    plan = dict(plan, seeds=[row["seed"] for row in rows])
    del plan["aa_run_id"]
    write_json(path, dict(status="incomplete", plan=plan, episodes=prefix,
                          prefix_sha256=sha256(paths[0])))


def phase_cases(paths, bank, bank_hash, pilot_hash, depth, count):
    panels = {}
    keys = start_keys(bank, True)
    candidates = {}
    for mode, path in zip(ARMS, paths, strict=True):
        plan, rows = episodes(path)
        if (plan["policy_mode"] != mode or plan["study_bank_sha256"] != bank_hash
                or plan["pilot_manifest_sha256"] != pilot_hash or plan["exit_depth"] != depth
                or start_keys(rows, True) != keys):
            raise ValueError("Phase analysis requires completed matching reports on the entire registered bank")
        panels[mode] = rows
    a, b = (panels[mode] for mode in ARMS)
    rng = np.random.default_rng(616)
    for left, right, label in ((a, b, "tree_win"), (b, a, "progressive_flat_win")):
        options = [i for i, (hit, miss) in enumerate(zip(left, right, strict=True))
                   if hit["success"] and not miss["success"]]
        for i in rng.choice(options, size=min(len(options), count), replace=False):
            candidates[int(i)] = label
    if not candidates:
        raise ValueError("Phase analysis requires discordant outcomes")
    indices = sorted(candidates)
    return [bank[i] for i in indices], {str(bank[i]["seed"]): candidates[i] for i in indices}, {
        mode: [panel[i] for i in indices] for mode, panel in panels.items()}


def evaluate(args):
    bank = read(args.bank)
    bank_hash = sha256(args.bank)
    renderer = require_renderer(bank)
    rows = bank["rows"][:args.count]
    if len(rows) != args.count:
        raise ValueError("Not enough frozen starts for the requested count")
    phase = args.phase_references
    if phase:
        pilot_hash = sha256(args.pilot / "pilot.json")
        rows, case_labels, archived = phase_cases(phase, bank["rows"], bank_hash, pilot_hash, args.depths[0], args.count)
        phase_counts = {mode: {} for mode in ARMS}
        contact_counts = {mode: {} for mode in ARMS}
    audit = read(args.aa) if args.aa else None
    if audit and (audit["bank_sha256"] != bank_hash or audit["pilot_sha256"] != sha256(args.pilot / "pilot.json")):
        raise ValueError("Use the A/A audit for this pair and bank")
    replicates = ("a", "b") if args.audit else ("sr",)
    for replica in replicates:
        for mode in args.arms:
            policy, parent, report, manifest, contract = load_matched_policy(args, mode)
            gpu = torch.cuda.get_device_name(policy.device)
            _, horizon, versions = seeded_bank(rows[0]["seed"], 1, parent["env_metadata"])
            if (horizon != bank["horizon"] or versions != bank["simulator_versions"]
                    or digest(parent["env_metadata"]) != bank["environment_sha256"]):
                raise ValueError("Square simulator differs from the frozen bank")
            base_metadata = policy.rollout_metadata
            for depth in args.depths:
                if audit:
                    checked = audit["arms"][mode][str(depth)]
                    if (checked["count"] < 16 or len(set(checked["run_ids"])) != 2
                            or checked["plan"]["gpu"] != gpu
                            or checked["plan"]["study_renderer"] != renderer
                            or checked["plan"]["simulator_versions"] != versions
                            or checked["plan"]["checkpoint_sha256"] != report["weights_sha256"]):
                        raise ValueError("Expected a 16-start A/A audit of this arm, exit and GPU model")
                policy.model.exit_depth = depth
                path = args.out / f"{mode}_L{depth}_{replica}.json"
                meta = dict(study_bank_sha256=bank_hash, study_renderer=renderer, training_seed=contract["seed"],
                            pilot_manifest_sha256=sha256(manifest), matched_readout=True,
                            batch_schedule_sha256=report["batch_schedule_sha256"],
                            readout_geometry_sha256=report["readout_geometry_sha256"])
                if args.audit:
                    meta["aa_run_id"] = read(path)["plan"]["aa_run_id"] if path.exists() else uuid4().hex
                if phase:
                    policy.record_square_progress = True
                    meta["square_progress_reference_sha256"] = [sha256(p) for p in phase]
                policy.rollout_metadata = lambda: dict(base_metadata(), **meta)
                if audit:
                    reuse_audit_prefix(args.aa, checked, mode, depth, rows, policy, path)
                replay(policy, parent, dict(report, manifest=manifest), (rows, horizon, versions, None), path)
                _, result = episodes(path)
                if start_keys(result, True) != start_keys(rows, True):
                    raise ValueError("The rollout did not reproduce the frozen starts")
                if phase:
                    from robomimic_square_progress import contact_failure_stage, failure_stage

                    stages = Counter()
                    contact_stages = Counter()
                    for row, reference in zip(result, archived[mode], strict=True):
                        if any(row[key] != reference[key] for key in AA_FIELDS):
                            raise ValueError(f"Phase replay differs from the archived rollout at seed {row['seed']}")
                        stages[failure_stage(row["square_progress"], row["success"])] += 1
                        if "contact_v2" in row["square_progress"]:
                            contact_stages[contact_failure_stage(row["square_progress"], row["success"])] += 1
                    phase_counts[mode] = dict(stages)
                    contact_counts[mode] = dict(contact_stages)
                print(mode, f"L{depth}", replica, len(result), sum(row["success"] for row in result), flush=True)
            del policy, base_metadata
            torch.cuda.empty_cache()
    if phase:
        freeze_json(args.out / "phase_summary.json", dict(
            role="retrospective sample of discordant outcomes, not an estimate of population stage frequencies",
            depth=args.depths[0], bank_sha256=bank_hash, training_seed=contract["seed"],
            archive_sha256=[sha256(p) for p in phase], case_labels=case_labels, stages=phase_counts,
            contact_v2_stages=contact_counts))
    elif args.audit:
        results = {mode: {str(depth): compare_aa(args.out / f"{mode}_L{depth}_a.json",
                                                args.out / f"{mode}_L{depth}_b.json")
                          for depth in args.depths} for mode in args.arms}
        freeze_json(args.out / "aa.json", dict(bank_sha256=bank_hash, pilot_sha256=sha256(args.pilot / "pilot.json"),
                                              arms=results))
    elif set(args.arms) == set(ARMS):
        rng = np.random.default_rng(615)
        samples = rng.integers(args.count, size=(20000, args.count))
        results = {}
        for depth in args.depths:
            paths = [args.out / f"{mode}_L{depth}_sr.json" for mode in ARMS]
            left, right = [episodes(path)[1] for path in paths]
            if start_keys(left, True) != start_keys(right, True):
                raise ValueError("The two arms used different initial observations")
            diff = np.array([int(a["success"]) - int(b["success"]) for a, b in zip(left, right, strict=True)])
            results[str(depth)] = dict(tree_successes=sum(r["success"] for r in left),
                                       progressive_flat_successes=sum(r["success"] for r in right),
                                       tree_minus_progressive_flat=summarize_diff(diff, samples),
                                       reports=[sha256(path) for path in paths])
        freeze_json(args.out / "summary.json", dict(bank_sha256=bank_hash, count=args.count, depths=results))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("pilot", "base", "bank", "out"):
        parser.add_argument(f"--{key}", type=Path, required=True)
    run = parser.add_mutually_exclusive_group(required=True)
    run.add_argument("--audit", action="store_true")
    run.add_argument("--aa", type=Path)
    run.add_argument("--phase-references", nargs=2, type=Path, metavar=("TREE", "PROGRESSIVE_FLAT"))
    parser.add_argument("--count", type=int, default=16)
    parser.add_argument("--depths", type=int, choices=k34_model.EXITS, nargs="+", default=k34_model.EXITS)
    parser.add_argument("--arms", choices=ARMS, nargs="+", default=ARMS)
    parser.add_argument("--device", default="cuda:0")
    args = parser.parse_args()
    args.profile = "v100"
    if args.count < 1:
        parser.error("Use at least one frozen start")
    if args.phase_references and (len(args.depths) != 1 or args.arms != ARMS):
        parser.error("For phase replay select exactly one depth and the default pair of arms")
    evaluate(args)


if __name__ == "__main__":
    main()
