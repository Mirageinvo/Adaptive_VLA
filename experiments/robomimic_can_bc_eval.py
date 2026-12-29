#!/usr/bin/env python3
"""Evaluate a saved Can/PH or Square/PH BC policy on fixed simulator starts."""

import argparse
from contextlib import contextmanager
import hashlib
from importlib import metadata
import json
from pathlib import Path
import random
import time

import numpy as np

from robomimic_can_bc import RESIZE, RGB_KEYS, RGB_SIZE, resize_rgb
from robomimic_can_replay import REPORTS, SQUARE_REPORTS, TASK_ENVS, lock_output, robosuite_version, sha256, write_json


def start_scene(checkpoint, seed, raw_rgb=False):
    from robomimic.utils.file_utils import env_from_checkpoint

    def make_env():
        env, _ = env_from_checkpoint(ckpt_dict=checkpoint)
        if raw_rgb:
            env.postprocess_visual_obs = False
        return env

    return seeded_scene(make_env, seed)


def resized_observation(ob):
    from robomimic.utils.obs_utils import process_obs

    adapted = dict(ob)
    for key in RGB_KEYS:
        adapted[key] = process_obs(resize_rgb(ob[key]), obs_key=key)
    return adapted


class ResizedPolicy:
    def __init__(self, policy):
        self.policy = policy

    def start_episode(self):
        self.policy.start_episode()

    def __call__(self, ob):
        action = self.policy(ob=resized_observation(ob))
        if action.shape != (7,) or not np.isfinite(action).all():
            raise RuntimeError("Visual BC produced an invalid action")
        return action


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


def rollout(policy, env, observation, horizon, *, after_step=None, after_action=None, record_termination=False):
    policy.start_episode()
    reward_sum = 0.0
    for step in range(1, horizon + 1):
        action = policy(ob=observation)
        observation, reward, done, _ = env.step(action)
        if after_step is not None:
            after_step(step)
        if after_action is not None:
            after_action(step, action)
        reward_sum += float(reward)
        success = bool(env.is_success()["task"])
        if success or done:
            break
    result = dict(success=success, steps=step, total_reward=reward_sum)
    if record_termination:
        result["termination"] = "success" if success else "environment_done" if done else "horizon"
    return result


def read_report(path, plan, *, default_plan_fields=None):
    if not path.exists():
        return dict(status="incomplete", plan=plan, episodes=[])
    report = json.loads(path.read_text(encoding="utf-8"))
    if default_plan_fields is not None:
        report["plan"] = {**default_plan_fields, **report["plan"]}
    seeds = [row["seed"] for row in report["episodes"]]
    signatures = {row["state_sha256"] for row in report["episodes"]}
    if report["plan"] != plan or seeds != plan["seeds"][:len(seeds)] or len(signatures) != len(seeds):
        raise SystemExit(f"{path}: existing results belong to a different or invalid evaluation")
    return report


def reference_starts(path, manifest, count, horizon, packages, env_meta):
    payload = path.read_bytes()
    report = json.loads(payload)
    plan, rows = report["plan"], report["episodes"]
    try:
        train_payload = manifest.read_bytes()
    except OSError as exc:
        raise SystemExit(f"{manifest}: cannot read the exact BAR train.json; use --reference-train if needed") from exc
    train_sha = hashlib.sha256(train_payload).hexdigest()
    if plan.get("train_sha256") != train_sha:
        raise SystemExit(f"{manifest}: training manifest SHA-256 does not match the BAR reference")
    train = json.loads(train_payload)
    if train["env_metadata"] != env_meta:
        raise SystemExit("BC and the reference BAR use different simulator settings")
    seeds = [row["seed"] for row in rows]
    if (report["status"] != "completed" or count > len(rows) or plan["seeds"] != seeds
            or len(set(seeds)) != len(seeds) or len({row["state_sha256"] for row in rows}) != len(rows)
            or horizon > plan["horizon"]
            or any(packages[name] != plan["simulator_versions"].get(name)
                   for name in ("robomimic", "robosuite", "mujoco"))):
        raise SystemExit(f"{path}: expected a completed, comparable BAR rollout")
    states = {row["seed"]: row["state_sha256"] for row in rows[:count]}
    return states, hashlib.sha256(payload).hexdigest(), train_sha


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
    checkpoint = torch.load(args.checkpoint, map_location="cpu", weights_only=True)
    env_meta = checkpoint["env_metadata"]
    if env_meta["env_name"] != TASK_ENVS[args.task] or checkpoint["algo_name"] != "bc":
        raise SystemExit(f"Expected a {TASK_ENVS[args.task]} BC checkpoint")
    name = json.loads(checkpoint["config"])["experiment"]["name"]
    gmm_name = f"{args.task}_bc_rnn_gmm"
    resized = name in (gmm_name, f"{gmm_name}_smoke")
    if resized:
        shapes = checkpoint["shape_metadata"]["all_shapes"]
        if any(tuple(shapes[key]) != (3, RGB_SIZE, RGB_SIZE) for key in RGB_KEYS):
            raise SystemExit("The GMM checkpoint must use 84 x 84 RGB inputs for both cameras")
    packages = {name: metadata.version(name) for name in ("robomimic", "robosuite", "mujoco", "torch")}
    if packages["robosuite"] != robosuite_version(env_meta):
        raise SystemExit("The installed robosuite version must match the checkpoint environment")
    seeds = list(range(args.seed_start, args.seed_start + args.count))
    states = {}
    if args.reference is not None:
        manifest = args.reference_train or args.reference.with_name("train.json")
        states, reference_sha, reference_train_sha = reference_starts(
            args.reference, manifest, args.count, args.horizon, packages, env_meta,
        )
        seeds = list(states)
    gpu = torch.cuda.get_device_name(device) if device.type == "cuda" else None
    plan = dict(checkpoint=str(args.checkpoint.resolve()), checkpoint_sha256=digest, seeds=seeds,
                horizon=args.horizon, device=str(device), gpu=gpu, packages=packages)
    if args.reference is not None:
        plan["reference_report_sha256"] = reference_sha
        plan["reference_train_sha256"] = reference_train_sha
    if resized:
        plan["rgb_resize"] = dict(size=RGB_SIZE, method=RESIZE, pillow=metadata.version("pillow"))
    legacy = {"reference_train_sha256": reference_train_sha} if args.reference is not None else None
    report = read_report(args.out, plan, default_plan_fields=legacy)
    report["env_metadata"] = env_meta
    episodes = report["episodes"]
    if states and any(row["state_sha256"] != states[row["seed"]] for row in episodes):
        raise SystemExit("An existing BC rollout starts from a different physical state")
    policy, checkpoint = policy_from_checkpoint(ckpt_dict=checkpoint, device=device)
    if resized:
        policy = ResizedPolicy(policy)
    signatures = {row["state_sha256"] for row in episodes}
    if not episodes:
        with start_scene(checkpoint, seeds[0], raw_rgb=resized) as (_, _, first_signature):
            pass
        with start_scene(checkpoint, seeds[0], raw_rgb=resized) as (_, _, repeat_signature):
            if repeat_signature != first_signature:
                raise RuntimeError("The first seed produced different physics states in fresh environments")
        print(f"Seed {seeds[0]} matched in two fresh environments", flush=True)
        write_json(args.out, report)

    successes = sum(row["success"] for row in episodes)
    with torch.no_grad():
        for seed in seeds[len(episodes):]:
            started = time.monotonic()
            torch.manual_seed(seed)
            with start_scene(checkpoint, seed, raw_rgb=resized) as (env, observation, signature):
                if states and signature != states[seed]:
                    raise RuntimeError(f"Seed {seed} does not reproduce the BAR initial state")
                if signature in signatures:
                    raise RuntimeError(f"Seed {seed} duplicated an earlier initial physics state")
                if resized:
                    torch.manual_seed(seed)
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
    parser.add_argument("--task", choices=("can", "square"), default="can")
    parser.add_argument("--checkpoint", required=True, type=Path)
    parser.add_argument("--out", type=Path)
    parser.add_argument("--device", default="cuda:0")
    bank = parser.add_mutually_exclusive_group()
    bank.add_argument("--seed-start", type=int)
    bank.add_argument("--reference", type=Path, help="Use and verify the physical starts of a completed BAR report")
    parser.add_argument("--reference-train", type=Path,
                        help="Exact BAR train.json for --reference, defaults to the sibling train.json")
    parser.add_argument("--count", type=int, default=50)
    parser.add_argument("--horizon", type=int, default=400)
    args = parser.parse_args()
    if args.reference_train is not None and args.reference is None:
        parser.error("--reference-train requires --reference")
    if args.seed_start is None:
        args.seed_start = 51000 if args.task == "can" else 54000
    if args.out is None:
        args.out = (REPORTS / "bc_rnn_epoch50_dev50.json" if args.task == "can" else
                    SQUARE_REPORTS / "bc_rnn_eval.json")
    if args.count < 1 or args.horizon < 1 or not 0 <= args.seed_start <= 2**32 - args.count:
        parser.error("Expected a positive count and horizon, with seeds in the uint32 range")
    protected = {p.resolve() for p in (args.checkpoint, args.reference) if p is not None}
    if args.reference is not None:
        protected.add((args.reference_train or args.reference.with_name("train.json")).resolve())
    if args.out.resolve() in protected:
        parser.error("Use a separate path for the evaluation report")
    with lock_output(args.out):
        evaluate(args)


if __name__ == "__main__":
    main()
