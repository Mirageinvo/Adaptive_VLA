"""Compare archived and repeated Square outcomes and test same-run determinism."""

import argparse
import json
from pathlib import Path
from unittest.mock import patch

import numpy as np

from robomimic_can_replay import lock_output, sha256, write_json
from robomimic_measurements import episodes, policy_contract, signature, start_keys, summarize_diff


ARMS = ("tree101", "tree102")
IDENTITY = ("seed", "state_sha256", "rgb_sha256", "proprio_sha256")
TERMINAL = ("success", "steps", "first_success_step", "total_reward")


def read(path):
    return json.loads(path.read_text())


def paths(args, arm):
    return args.archive / arm / "depth_24.json", args.repeat / arm / "learned.json"


def compare(args):
    output, differences, bank = {}, [], None
    for arm in ARMS:
        old_path, new_path = paths(args, arm)
        (old_plan, old), (new_plan, new) = map(episodes, (old_path, new_path))
        keys = start_keys(old, observations=True)
        if (len(keys) != 256 or keys != start_keys(new, observations=True)
                or (bank is not None and bank != keys) or signature(old_plan) != signature(new_plan)
                or policy_contract(old_plan) != policy_contract(new_plan)
                or any(old_plan[k] != new_plan[k] for k in ("checkpoint_sha256", "train_sha256"))):
            raise ValueError(f"{arm}: different start fingerprints, policy or simulator contract")
        bank = keys
        diff = np.array([int(b["success"]) - int(a["success"]) for a, b in zip(old, new)])
        differences.append(diff)
        draws = np.random.default_rng(42).integers(len(keys), size=(20_000, len(keys)))
        terminal = [{"seed": a["seed"], **{k: [a[k], b[k]] for k in TERMINAL if a[k] != b[k]}}
                    for a, b in zip(old, new)]
        output[arm] = dict(archived_successes=sum(x["success"] for x in old),
                           repeated_successes=sum(x["success"] for x in new),
                           terminal_differences=sum(len(x) > 1 for x in terminal),
                           step_differences=sum("steps" in x for x in terminal),
                           **summarize_diff(diff, draws),
                           archive_sha256=sha256(old_path), repeat_sha256=sha256(new_path),
                           metadata_differences={k: [old_plan.get(k), new_plan.get(k)]
                                                 for k in old_plan.keys() | new_plan.keys()
                                                 if old_plan.get(k) != new_plan.get(k)},
                           command_hashes_available=[all("action_sha256" in e for e in rows) for rows in (old, new)],
                           episodes=terminal)
    report = dict(scenes=len(bank), arms=output,
                  seed_average=summarize_diff(np.stack(differences).mean(0), draws))
    write_json(args.out, report)
    print({k: {x: r[x] for x in ("wins", "losses", "delta_pp", "step_differences")} for k, r in output.items()}, flush=True)


def smoke(args):
    from robomimic.utils import env_utils, obs_utils
    from robomimic_can_bar_eval import observation_fingerprint, seeded_bank
    from robomimic_can_bc_eval import rollout, seeded_scene
    from robomimic_square_parent_prior import array_sha
    from robomimic_square_tree_exits import load_trained
    from robomimic_tasks import camera_keys, proprio_keys

    archive_path, repeat_path = paths(args, args.arm)
    plan = read(args.archive / "plan.json")
    entry = plan["arms"][args.arm]
    args.run = Path(entry["manifest"]).parent
    args.profile = "v100"
    policy, parent, train = load_trained(args)
    stored, archived = episodes(archive_path)
    repeat_plan, repeated = episodes(repeat_path)
    _, horizon, versions = seeded_bank(60000, args.count, parent["env_metadata"])
    if (versions != stored["simulator_versions"] or horizon != stored["horizon"] or
            parent["env_metadata"] != plan["protocol"]["env_metadata"] or
            train["weights_sha256"] != stored["checkpoint_sha256"] or
            sha256(args.run / "train.json") != stored["train_sha256"] or
            policy_contract(dict(policy.rollout_metadata(), execute=policy.execute,
                                 temporal_ensemble=policy.temporal_ensemble)) != policy_contract(stored) or
            start_keys(archived, True) != start_keys(repeated, True) or signature(stored) != signature(repeat_plan)):
        raise ValueError("Current Learned does not reproduce the frozen policy contract")

    cameras, proprio = camera_keys("square"), proprio_keys("square")
    obs_utils.initialize_obs_modality_mapping_from_dict({"low_dim": list(proprio), "rgb": list(cameras)})

    def environment():
        env = env_utils.create_env_from_metadata(env_meta=parent["env_metadata"], render=False,
                                                render_offscreen=False, use_image_obs=True)
        env.postprocess_visual_obs = False
        return env

    original = policy.plan_chunk
    results = []
    for expected, earlier in zip(archived[:args.count], repeated[:args.count]):
        rollouts = []
        for _ in range(2):
            actions = []

            def record(inputs, state):
                plan_actions = original(inputs, state)
                actions.append(plan_actions.copy())
                return plan_actions

            with seeded_scene(environment, expected["seed"]) as (env, observation, state):
                ids = dict(seed=expected["seed"], state_sha256=state,
                           **observation_fingerprint(observation, cameras, proprio))
                if any(ids[k] != expected[k] for k in IDENTITY):
                    raise RuntimeError(f"Different start fingerprints for seed {expected['seed']}")
                with patch.object(policy, "plan_chunk", record):
                    result = rollout(policy, env, observation, horizon)
            rollouts.append(dict(**result, plan_hashes=[array_sha(x) for x in actions],
                                 first_plan=actions[0].tolist()))
        a, b = rollouts
        results.append(dict(seed=expected["seed"], first_plan_match=a["plan_hashes"][0] == b["plan_hashes"][0],
                            all_plans_match=a["plan_hashes"] == b["plan_hashes"],
                            outcome_match=all(a[k] == b[k] for k in ("success", "steps", "total_reward")),
                            archive={k: expected[k] for k in TERMINAL}, earlier_repeat={k: earlier[k] for k in TERMINAL},
                            repeats=rollouts))
        print(args.arm, results[-1]["seed"], results[-1]["first_plan_match"],
              results[-1]["all_plans_match"], results[-1]["outcome_match"], flush=True)
    write_json(args.out, dict(arm=args.arm, weights=train["weights_sha256"], device=args.device,
                             dtype=str(policy.dtype), simulator_versions=versions, rows=results))


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--archive", required=True, type=Path)
    p.add_argument("--repeat", required=True, type=Path)
    p.add_argument("--out", required=True, type=Path)
    sub = p.add_subparsers(dest="stage", required=True)
    sub.add_parser("compare")
    s = sub.add_parser("smoke")
    s.add_argument("--arm", choices=ARMS, required=True)
    s.add_argument("--device", default="cuda:0")
    s.add_argument("--count", type=int, default=3)
    args = p.parse_args()
    if args.stage == "smoke" and not 1 <= args.count <= 256:
        p.error("Use 1–256 paired starts")
    with lock_output(args.out):
        if args.stage == "compare":
            compare(args)
        else:
            smoke(args)


if __name__ == "__main__":
    main()
