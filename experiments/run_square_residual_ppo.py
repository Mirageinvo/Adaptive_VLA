"""Train bounded Square PPO corrections over a frozen K-34 policy and evaluate on held-out starts."""
import argparse
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
import torch

from robomimic_can_bar_eval import observation_fingerprint, seeded_bank
from robomimic_can_bc_eval import seeded_scene
from robomimic_can_replay import lock_output, sha256, write_json
from robomimic_measurements import freeze_arm
from robomimic_square_tree_exits import load_trained
from robomimic_tasks import camera_keys, proprio_keys
from smolvla_prepare import digest, read
from smolvla_train import atomic_torch
from square_residual_ppo import N8, ResidualActorCritic, clipped_loss, correction_profiles, edited_plan
from square_selfroll_parity import checked_readout
from tree_ablation_square import TREE_ARCHITECTURE, require_renderer


MODES = ("frozen", "time", "leaf", "hierarchical")
BATCH_EPISODES, EPOCHS, MINIBATCH = 4, 4, 32
GAMMA, LEARNING_RATE = .99, 3e-4
CAMERAS, PROPRIO = camera_keys("square"), proprio_keys("square")


def validate_banks(training, evaluation, exclusions):
    for bank in (training, evaluation):
        if bank["suite"] != "square" or not bank["rows"] or require_renderer(bank) is None:
            raise ValueError("Use a frozen Square sensor bank with a recorded renderer")
        for key in ("seed", "state_sha256"):
            if len({r[key] for r in bank["rows"]}) != len(bank["rows"]):
                raise ValueError(f"Duplicate {key} in a PPO bank")
    for key in ("seed", "state_sha256"):
        eval_ids = {r[key] for r in evaluation["rows"]}
        if eval_ids.intersection(r[key] for bank in (training, *exclusions) for r in bank["rows"]):
            raise ValueError(f"Held-out PPO start overlaps an existing bank by {key}")
    metadata = ("renderer", "horizon", "simulator_versions", "environment_sha256")
    if any(training[k] != evaluation[k] for k in metadata):
        raise ValueError("Train and evaluation banks use different simulators or renderers")


@torch.no_grad()
def play(policy, create_env, row, limit, actor, mode, generator, *, train=False):
    trajectory = []
    original = policy.plan_chunk
    valid = torch.ones((1, N8), device=policy.device, dtype=torch.bool)

    def plan(inputs, state):
        commands = original(inputs, state)
        evidence = checked_readout(policy, inputs, state, commands, all_levels=True)
        base = evidence["base"]
        context = torch.cat((torch.as_tensor(state, device=policy.device).float().flatten(),
                             base[0, :N8].float().flatten()))[None]
        profiles = correction_profiles(evidence, mode)
        distribution, value = actor(context, profiles)
        normal = distribution.base_dist
        sample = normal.loc
        if train:
            noise = torch.randn(sample.shape, dtype=sample.dtype, device=sample.device, generator=generator)
            sample = sample + normal.scale * noise
            trajectory.append(tuple(t[0].detach().cpu() for t in
                                    (context, profiles, sample, distribution.log_prob(sample), value)))
        return edited_plan(base, profiles, sample, valid)[0].cpu().numpy()

    patch_plan = plan if actor is not None else original
    with seeded_scene(create_env, row["seed"]) as (env, obs, state):
        if state != row["state_sha256"] or any(
                row[k] != v for k, v in observation_fingerprint(obs, CAMERAS, PROPRIO).items()):
            raise ValueError(f"Square start {row['seed']} differs from the locked bank")
        policy.start_episode()
        with patch.object(policy, "plan_chunk", patch_plan):
            for steps in range(1, limit + 1):
                obs, _, done, _ = env.step(policy(ob=obs))
                success = bool(env.is_success()["task"])
                if done or success:
                    break
    if train and len(trajectory) != (steps + N8 - 1) // N8:
        raise ValueError("Square PPO did not make one decision for each executed chunk")
    return dict(seed=row["seed"], success=success, steps=steps, done=bool(done)), trajectory


def update(actor, optimizer, samples, device, rng):
    context, profile, action, logp, values, returns = [
        torch.stack(column).to(device) for column in zip(*samples, strict=True)]
    advantage = returns - values
    advantage = (advantage - advantage.mean()) / advantage.std(unbiased=False).clamp_min(1e-8)
    for _ in range(EPOCHS):
        indices = torch.as_tensor(rng.permutation(len(samples)), device=device)
        for idx in indices.split(MINIBATCH):
            distribution, value = actor(context[idx], profile[idx])
            pg, vf = clipped_loss(distribution, value, action[idx], logp[idx], advantage[idx], returns[idx])
            optimizer.zero_grad(set_to_none=True)
            (pg + .5 * vf).backward()
            torch.nn.utils.clip_grad_norm_(actor.parameters(), 1., error_if_nonfinite=True)
            optimizer.step()
    return dict(decisions=len(samples), return_mean=float(returns.mean()))


def summarize(rows, base):
    if base is None:
        return {}
    reference = base["evaluation"]
    if [r["seed"] for r in rows] != [r["seed"] for r in reference]:
        raise ValueError("Frozen and corrected evaluations use different scene orders")
    return dict(wins=sum(r["success"] and not b["success"] for r, b in zip(rows, reference, strict=True)),
                losses=sum(b["success"] and not r["success"] for r, b in zip(rows, reference, strict=True)),
                baseline_successes=sum(r["success"] for r in reference))


def run(args):
    from robomimic.utils import env_utils, obs_utils

    training, evaluation = map(read, (args.train_bank, args.eval_bank))
    validate_banks(training, evaluation, [read(path) for path in args.exclude_bank])
    arm = freeze_arm(args.run / "train.json", 24)
    policy, parent, trained = load_trained(SimpleNamespace(run=args.run, device=args.device, profile="v100"))
    _, horizon, versions = seeded_bank(evaluation["rows"][0]["seed"], 1, parent["env_metadata"])
    if (trained["architecture"] != TREE_ARCHITECTURE or policy.execute != N8 or policy.temporal_ensemble
            or (horizon, versions, digest(parent["env_metadata"])) !=
            (evaluation["horizon"], evaluation["simulator_versions"], evaluation["environment_sha256"])):
        raise ValueError("Square PPO requires the frozen eight-command K-34 policy and simulator")
    policy.model.requires_grad_(False).eval()
    policy.model.exit_depth = 24
    obs_utils.initialize_obs_modality_mapping_from_dict({"rgb": list(CAMERAS), "low_dim": list(PROPRIO)})

    def create_env():
        env = env_utils.create_env_from_metadata(env_meta=parent["env_metadata"], render=False,
                                                render_offscreen=False, use_image_obs=True)
        env.postprocess_visual_obs = False
        return env

    source = Path(__file__)
    contract = dict(policy=arm, train_bank=sha256(args.train_bank), eval_bank=sha256(args.eval_bank),
                    excluded=[sha256(f) for f in args.exclude_bank], budget=args.budget, mode=args.mode,
                    seed=args.seed, renderer=evaluation["renderer"], gpu=torch.cuda.get_device_name(policy.device),
                    sources={name: sha256(source.with_name(name)) for name in
                             (source.name, "square_residual_ppo.py", "square_selfroll_parity.py",
                              "square_selfroll_operator.py", "tree_mechanisms_cache.py")})
    base = read(args.baseline) if args.baseline else None
    if base is not None:
        shared = ("policy", "eval_bank", "seed", "gpu", "renderer", "sources")
        if (base["status"] != "completed" or base["contract"]["mode"] != "frozen"
                or any(base["contract"][k] != contract[k] for k in shared)):
            raise ValueError("Frozen baseline differs from the PPO evaluation contract")
        contract["baseline_sha256"] = sha256(args.baseline)
    output, checkpoint = args.out / "ppo_pilot.json", args.out / "resume.pt"
    with lock_output(output):
        train_and_evaluate(args, policy, create_env, training["rows"], evaluation["rows"], horizon,
                           contract, base, output, checkpoint)


def train_and_evaluate(args, policy, create_env, train_rows, eval_rows, horizon, contract, base, output, checkpoint):
    if output.is_file():
        existing = read(output)
        if existing["contract"] != contract:
            raise ValueError("Existing Square PPO output has a different contract")
        if existing["status"] == "completed":
            return
    actor = optimizer = None
    progress = dict(contract=contract, physical_steps=0, episodes=[], updates=[])
    if args.mode != "frozen":
        torch.manual_seed(args.seed)
        actor = ResidualActorCritic(len(policy.center) + N8 * 7).to(policy.device)
        optimizer = torch.optim.AdamW(actor.parameters(), lr=LEARNING_RATE, weight_decay=0.)
        if checkpoint.is_file():
            saved = torch.load(checkpoint, map_location=policy.device, weights_only=True)
            progress = saved["progress"]
            if progress["contract"] != contract or sum(r["steps"] for r in progress["episodes"]) != progress["physical_steps"]:
                raise ValueError("Square PPO checkpoint differs from the requested run")
            actor.load_state_dict(saved["actor"])
            optimizer.load_state_dict(saved["optimizer"])

    def record(evaluated):
        status = "completed" if len(evaluated) == len(eval_rows) else "incomplete"
        paired = summarize(evaluated, base) if status == "completed" else {}
        write_json(output, dict(progress, status=status, evaluation=evaluated, paired=paired,
                                successes=sum(e["success"] for e in evaluated),
                                checkpoint_sha256=sha256(checkpoint) if checkpoint.is_file() else None))

    while progress["physical_steps"] < args.budget:
        buffer = []
        for _ in range(BATCH_EPISODES):
            remaining = args.budget - progress["physical_steps"]
            if not remaining:
                break
            index = len(progress["episodes"])
            row = train_rows[index % len(train_rows)]
            generator = torch.Generator(device=policy.device).manual_seed((args.seed << 32) + index)
            episode, trajectory = play(policy, create_env, row, min(horizon, remaining), actor, args.mode,
                                       generator, train=True)
            episode["budget_truncated"] = remaining < horizon and not (episode["done"] or episode["success"])
            progress["episodes"].append(episode)
            progress["physical_steps"] += episode["steps"]
            for i, sample in enumerate(trajectory):
                reward = float(episode["success"]) * GAMMA ** (len(trajectory) - i - 1)
                buffer.append((*sample, torch.tensor(reward)))
        stats = update(actor, optimizer, buffer, policy.device,
                       np.random.default_rng([args.seed, len(progress["updates"])]))
        progress["updates"].append(dict(stats, physical_steps=progress["physical_steps"]))
        atomic_torch(checkpoint, dict(progress=progress, actor=actor.state_dict(), optimizer=optimizer.state_dict()))
        record([])
        print(progress["physical_steps"], "/", args.budget, "physical steps", flush=True)

    evaluated = read(output)["evaluation"] if output.is_file() else []
    if [e["seed"] for e in evaluated] != [r["seed"] for r in eval_rows[:len(evaluated)]]:
        raise ValueError("Existing Square PPO evaluation is not a bank prefix")
    for row in eval_rows[len(evaluated):]:
        result, _ = play(policy, create_env, row, horizon, actor, args.mode, None)
        evaluated.append(result)
        record(evaluated)
        print(len(evaluated), "/", len(eval_rows), "evaluation starts", flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for arg in ("run", "train-bank", "eval-bank", "out"):
        p.add_argument(f"--{arg}", type=Path, required=True)
    p.add_argument("--exclude-bank", type=Path, action="append", required=True)
    p.add_argument("--baseline", type=Path)
    p.add_argument("--device", required=True)
    p.add_argument("--mode", choices=MODES, required=True)
    p.add_argument("--seed", type=int, choices=(101, 102), required=True)
    p.add_argument("--budget", type=int, default=32000)
    args = p.parse_args()
    if args.mode == "frozen":
        args.budget = 0
    elif args.budget <= 0 or args.baseline is None:
        p.error("PPO requires a positive physical-step budget and a completed frozen baseline")
    run(args)
