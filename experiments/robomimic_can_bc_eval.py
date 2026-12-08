#!/usr/bin/env python3
"""Evaluate a saved Can/PH policy on a fixed bank of fresh simulator starts."""

import argparse
from contextlib import contextmanager
import hashlib
from importlib import metadata
import json
from pathlib import Path
import random
import time

import numpy as np

from robomimic_can_replay import REPORTS, lock_output, robosuite_version, sha256, write_json


def start_scene(checkpoint, seed):
    from robomimic.utils.file_utils import env_from_checkpoint

    return seeded_scene(lambda: env_from_checkpoint(ckpt_dict=checkpoint)[0], seed)


@contextmanager
def seeded_scene(create_env, seed):
    random.seed(seed)
    np.random.seed(seed)
    env = create_env()
    try:
        env.base_env.rng = np.random.default_rng(seed)
        observation = env.reset()
        state = np.ascontiguousarray(env.get_state()["states"], dtype="<f8")
        signature = hashlib.sha256(state.tobytes()).hexdigest()
        yield env, observation, signature
    finally:
        env.base_env.close()


def rollout(policy, env, observation, horizon):
    policy.start_episode()
    reward_sum = 0.0
    for step in range(1, horizon + 1):
        action = policy(ob=observation)
        observation, reward, done, _ = env.step(action)
        reward_sum += float(reward)
        success = bool(env.is_success()["task"])
        if success or done:
            break
    return dict(success=success, steps=step, total_reward=reward_sum)


def read_report(path, plan):
    if not path.exists():
        return dict(status="incomplete", plan=plan, episodes=[])
    report = json.loads(path.read_text(encoding="utf-8"))
    seeds = [row["seed"] for row in report["episodes"]]
    signatures = {row["state_sha256"] for row in report["episodes"]}
    if report["plan"] != plan or seeds != plan["seeds"][:len(seeds)] or len(signatures) != len(seeds):
        raise SystemExit(f"{path}: existing results belong to a different or invalid evaluation")
    return report


def evaluate(args):
    import torch
    from robomimic.utils.file_utils import policy_from_checkpoint

    device = torch.device(args.device)
    if device.type == "cuda":
        if not torch.cuda.is_available():
            raise SystemExit("CUDA is unavailable in the robomimic environment")
        index = device.index if device.index is not None else torch.cuda.current_device()
        device = torch.device("cuda", index)
        torch.cuda.set_device(device)
    torch.set_num_threads(2)

    digest = sha256(args.checkpoint)
    policy, checkpoint = policy_from_checkpoint(ckpt_path=str(args.checkpoint), device=device)
    env_meta = checkpoint["env_metadata"]
    if env_meta["env_name"] != "PickPlaceCan" or checkpoint["algo_name"] != "bc":
        raise SystemExit("Expected a PickPlaceCan BC checkpoint")
    packages = {name: metadata.version(name) for name in ("robomimic", "robosuite", "mujoco", "torch")}
    if packages["robosuite"] != robosuite_version(env_meta):
        raise SystemExit("The installed robosuite version must match the checkpoint environment")
    seeds = list(range(args.seed_start, args.seed_start + args.count))
    gpu = torch.cuda.get_device_name(device) if device.type == "cuda" else None
    plan = dict(checkpoint=str(args.checkpoint.resolve()), checkpoint_sha256=digest, seeds=seeds,
                horizon=args.horizon, device=str(device), gpu=gpu, packages=packages)
    report = read_report(args.out, plan)
    report["env_metadata"] = env_meta
    episodes = report["episodes"]
    signatures = {row["state_sha256"] for row in episodes}
    if not episodes:
        with start_scene(checkpoint, seeds[0]) as (_, _, first_signature):
            pass
        with start_scene(checkpoint, seeds[0]) as (_, _, repeat_signature):
            if repeat_signature != first_signature:
                raise RuntimeError("The first seed produced different physics states in fresh environments")
        print(f"Seed {seeds[0]} matched in two fresh environments", flush=True)
        write_json(args.out, report)

    successes = sum(row["success"] for row in episodes)
    with torch.no_grad():
        for seed in seeds[len(episodes):]:
            started = time.monotonic()
            torch.manual_seed(seed)
            with start_scene(checkpoint, seed) as (env, observation, signature):
                if signature in signatures:
                    raise RuntimeError(f"Seed {seed} duplicated an earlier initial physics state")
                result = rollout(policy, env, observation, args.horizon)
            signatures.add(signature)
            successes += result["success"]
            episodes.append(dict(seed=seed, state_sha256=signature, seconds=time.monotonic() - started, **result))
            write_json(args.out, report)
            print(f"{len(episodes)}/{len(seeds)} seed={seed} success={int(result['success'])} "
                  f"steps={result['steps']} successes={successes}", flush=True)

    report.update(status="completed", successes=successes, success_rate=successes / len(seeds))
    write_json(args.out, report)
    print(f"BC {successes}/{len(seeds)}, SR {report['success_rate']:.1%}. Saved {args.out}", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", required=True, type=Path)
    parser.add_argument("--out", type=Path, default=REPORTS / "bc_rnn_epoch50_dev50.json")
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--seed-start", type=int, default=51000)
    parser.add_argument("--count", type=int, default=50)
    parser.add_argument("--horizon", type=int, default=400)
    args = parser.parse_args()
    if args.count < 1 or args.horizon < 1 or not 0 <= args.seed_start <= 2**32 - args.count:
        parser.error("Expected a positive count and horizon, with seeds in the uint32 range")
    if args.out.resolve() == args.checkpoint.resolve():
        parser.error("The checkpoint and report must use separate paths")
    with lock_output(args.out):
        evaluate(args)


if __name__ == "__main__":
    main()
