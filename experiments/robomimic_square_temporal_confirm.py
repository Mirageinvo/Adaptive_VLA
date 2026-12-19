"""Pair Square temporal interventions on the existing two-seed confirm bank."""

import argparse
import json
from pathlib import Path
from unittest.mock import patch

import numpy as np
import torch

from robomimic_can_bar_eval import evaluation_plan
from robomimic_can_bar_train import checkpoint_sr
from robomimic_can_replay import lock_output, sha256, write_json
from robomimic_measurements import episodes, policy_contract, signature, start_keys, summarize_diff, verify_rollout
from robomimic_square_temporal import MODES, freeze_partition, uniform_leaves
from robomimic_square_tree import rollout_bank
from robomimic_square_tree_exits import load_trained


ARMS = ("tree101", "tree102")
SEEDS = list(range(60000, 60256))
PAIRS = (("learned", "mean"), ("mean", "uniform"), ("learned", "uniform"))
BOOTSTRAP_SEED, BOOTSTRAP_DRAWS = 42, 20_000


def read(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def freeze(args):
    orig_plan = args.confirm / "plan.json"
    original = read(orig_plan)
    if original["seeds"] != SEEDS or original["protocol"]["task"] != "square":
        raise ValueError("Expected the Square confirm bank 60000–60255")
    protocol, common_rows = verify_rollout(args.confirm / "bar16.json", original, "bar16")
    starts = start_keys(common_rows, observations=True)
    if len(starts) != len(SEEDS):
        raise ValueError("The baseline has incomplete paired start fingerprints")
    arms = {}
    train_windows = None
    for arm in ARMS:
        entry = original["arms"][arm]
        learned = args.confirm / arm / "depth_24.json"
        reference = args.confirm / f"{original['parents'][arm]}.json"
        learned_plan, rows = verify_rollout(learned, original, arm, reference)
        manifest = Path(entry["manifest"])
        offline_path = args.offline / arm / "offline.json"
        offline = read(offline_path)
        if (start_keys(rows, observations=True) != starts or signature(learned_plan) != signature(protocol)
                or sha256(manifest) != entry["train_sha256"] or entry["step"] != 4500
                or offline["arm"] != arm or offline["weights_sha256"] != entry["weights_sha256"]
                or offline["dataset_sha256"] != original["protocol"]["dataset_sha256"]
                or offline["execute"] != 8 or offline["horizon"] != 20 or len(offline["train"]) != 96
                or len(offline["validation"]) != 60
                or any(r["archived_leaf_max_abs"] != 0 for r in offline["validation"])):
            raise ValueError(f"{arm}: weights, offline geometry or protocol differ from the verified Square run")
        if train_windows is not None and offline["train"] != train_windows:
            raise ValueError("The two mean partitions use different training observations")
        train_windows = offline["train"]
        arms[arm] = dict(entry=entry, learned=dict(path=str(learned.resolve()), sha256=sha256(learned)),
                         offline=dict(path=str(offline_path.resolve()), sha256=sha256(offline_path)))
    plan = dict(arms=arms, starts=[list(start) for start in starts], protocol=original["protocol"],
                confirm_sha256=sha256(orig_plan), simulator_versions=protocol["simulator_versions"],
                comparisons=[list(pair) for pair in PAIRS], bootstrap_seed=BOOTSTRAP_SEED, bootstrap_draws=BOOTSTRAP_DRAWS,
                sources={path.name: sha256(path) for path in (Path(__file__), Path(__file__).with_name("robomimic_square_temporal.py"))})
    path = args.out / "plan.json"
    if path.exists() and read(path) != plan:
        raise ValueError("Frozen plan changed")
    write_json(path, plan)
    print(f"Frozen {len(starts)} common starts, {len(arms)} training seeds", flush=True)


def check_file(entry):
    path = Path(entry["path"])
    if sha256(path) != entry["sha256"]:
        raise ValueError(f"Pinned artifact changed: {path}")
    return path


def as_bank(starts):
    return [dict(seed=seed, state_sha256=state) for seed, state, _, _ in starts]


def evaluate(args):
    plan_path = args.out / "plan.json"
    plan = read(plan_path)
    if any(sha256(Path(__file__).with_name(name)) != expected for name, expected in plan["sources"].items()):
        raise ValueError("Frozen runner sources changed")
    arm = plan["arms"][args.arm]
    entry, starts = arm["entry"], plan["starts"]
    learned_path = check_file(arm["learned"])
    offline = read(check_file(arm["offline"]))
    old_plan, learned = episodes(learned_path)
    args.run = Path(entry["manifest"]).parent
    policy, parent, snapshot = load_trained(args)
    _, horizon, versions, _ = rollout_bank(parent, learned_path, None, len(starts))
    if (horizon != entry["episode_horizon"] or versions != plan["simulator_versions"]
            or parent["env_metadata"] != plan["protocol"]["env_metadata"]
            or snapshot["weights_sha256"] != entry["weights_sha256"]
            or sha256(args.run / "train.json") != entry["train_sha256"]
            or policy_contract(dict(policy.rollout_metadata(), execute=policy.execute,
                                    temporal_ensemble=policy.temporal_ensemble)) != entry["policy"]):
        raise ValueError("The running policy or controller differs from the archived Learned policy")
    modes = {"mean": torch.as_tensor(offline["mean_leaves"], device=policy.device),
             "uniform": uniform_leaves(policy.device)}
    out = args.out / args.arm
    current = evaluation_plan(as_bank(starts), horizon, policy.device, torch.cuda.get_device_name(policy.device),
                              snapshot["weights_sha256"], args.run / "train.json", None, versions)
    if current["gpu"] != old_plan["gpu"]:
        raise ValueError("Reuse requires the original A100 model")
    # The archive has no action hashes. Check repeatability of the stock path and
    # exact archived terminal results on one success and one failure before reuse.
    indices = sorted(next(i for i, e in enumerate(learned) if bool(e["success"]) == outcome)
                     for outcome in (True, False))
    checked_actions = 0
    original_plan_chunk = policy.plan_chunk

    def repeat_first(inputs, state):
        nonlocal checked_actions
        actions = original_plan_chunk(inputs, state)
        if not policy.chunk_ms:
            np.testing.assert_array_equal(actions, original_plan_chunk(inputs, state))
            checked_actions += 1
        return actions

    preflight = dict(current, seeds=[starts[i][0] for i in indices], temporal_preflight_sha256=sha256(plan_path))
    preflight_path = out / "learned_preflight.json"
    with lock_output(preflight_path), patch.object(policy, "plan_chunk", repeat_first):
        preflight_report = checkpoint_sr(policy, parent["env_metadata"], as_bank([starts[i] for i in indices]),
                                         preflight, preflight_path, False)
    replayed = preflight_report["episodes"]
    archived = [learned[i] for i in indices]
    terminal = ("success", "steps", "first_success_step", "total_reward")
    if start_keys(replayed, observations=True) != start_keys(archived, observations=True):
        raise RuntimeError("Learned preflight differs from the archived start observations")
    differences = [dict(seed=a["seed"], fields={key: [b[key], a[key]] for key in terminal if a[key] != b[key]})
                   for a, b in zip(replayed, archived)]
    exact = not any(item["fields"] for item in differences)
    write_json(out / "learned_reuse.json", dict(report=arm["learned"], preflight_sha256=sha256(preflight_path),
                                                 seeds=preflight["seeds"], exact_terminal_match=exact,
                                                 differences=differences, archived_actions_available=False))
    print(f"{args.arm}: checked {checked_actions} repeated first plans. "
          f"{'Reusing 256 Learned rows' if exact else 'Replaying Learned after terminal differences'}. {differences}", flush=True)
    for mode, geometry in (modes if exact else {"learned": None, **modes}).items():
        report_path = out / f"{mode}.json"
        mode_plan = dict(current, temporal_geometry=mode, temporal_plan_sha256=sha256(plan_path),
                         geometry_report_sha256=arm["offline"]["sha256"], learned_report_sha256=arm["learned"]["sha256"])
        with lock_output(report_path), freeze_partition(policy.model, geometry):
            result = checkpoint_sr(policy, parent["env_metadata"], as_bank(starts), mode_plan, report_path, False)
        if start_keys(result["episodes"], observations=True) != [tuple(s) for s in starts]:
            raise RuntimeError(f"{mode}: observed different simulator starts")


def analyze(args):
    path = args.out / "plan.json"
    plan = read(path)
    starts = [tuple(s) for s in plan["starts"]]
    data, per_seed = {}, {}
    draws = np.random.default_rng(plan["bootstrap_seed"]).integers(len(starts), size=(plan["bootstrap_draws"], len(starts)))
    for label, arm in plan["arms"].items():
        out = args.out / label
        reuse = read(out / "learned_reuse.json")
        if reuse["report"] != arm["learned"] or reuse["preflight_sha256"] != sha256(out / "learned_preflight.json"):
            raise ValueError(f"{label}: invalid Learned reuse preflight")
        data[label] = {}
        for mode in MODES:
            reused = mode == "learned" and reuse["exact_terminal_match"]
            report = check_file(arm["learned"]) if reused else out / f"{mode}.json"
            p, rows = episodes(report)
            if (start_keys(rows, observations=True) != starts or policy_contract(p) != arm["entry"]["policy"]
                    or p["simulator_versions"] != plan["simulator_versions"] or p["horizon"] != arm["entry"]["episode_horizon"]
                    or p["checkpoint_sha256"] != arm["entry"]["weights_sha256"] or p["train_sha256"] != arm["entry"]["train_sha256"]
                    or not reused and (p["temporal_geometry"] != mode or p["temporal_plan_sha256"] != sha256(path)
                                       or p["geometry_report_sha256"] != arm["offline"]["sha256"])):
                raise ValueError(f"{report}: does not match the frozen temporal experiment")
            data[label][mode] = np.array([row["success"] for row in rows], dtype=int)
        outcomes = data[label]
        per_seed[label] = dict(successes={m: int(v.sum()) for m, v in outcomes.items()}, comparisons={
            f"{a}_minus_{b}": summarize_diff(outcomes[a] - outcomes[b], draws) for a, b in plan["comparisons"]})
    averages = {}
    for a, b in plan["comparisons"]:
        diff = np.stack([outcomes[a] - outcomes[b] for outcomes in data.values()])
        result = summarize_diff(diff.mean(0), draws)
        result.update(scene_wins=result.pop("wins"), scene_losses=result.pop("losses"),
                      wins=int((diff > 0).sum()), losses=int((diff < 0).sum()))
        averages[f"{a}_minus_{b}"] = result
    write_json(args.out / "paired.json", dict(scenes=len(starts), per_seed=per_seed, seed_average=averages,
               mean_sr_pp={m: 100 * float(np.mean([v[m] for v in data.values()])) for m in MODES}))


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out", required=True, type=Path)
    subs = p.add_subparsers(dest="command", required=True)
    f = subs.add_parser("freeze")
    f.add_argument("--confirm", required=True, type=Path)
    f.add_argument("--offline", required=True, type=Path)
    r = subs.add_parser("evaluate")
    r.add_argument("--arm", required=True, choices=ARMS)
    r.add_argument("--device", default="cuda:0")
    subs.add_parser("analyze")
    args = p.parse_args()
    args.profile = "v100"
    if args.command == "evaluate":
        with lock_output(args.out / args.arm / "queue"):
            evaluate(args)
    else:
        with lock_output(args.out / "plan.json"):
            (freeze if args.command == "freeze" else analyze)(args)


if __name__ == "__main__":
    main()
