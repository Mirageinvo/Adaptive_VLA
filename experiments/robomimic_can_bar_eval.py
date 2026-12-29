#!/usr/bin/env python3
"""Evaluate a trained Can BAR with the same initial states as the BC baseline."""

import argparse
from collections import deque
import hashlib
from importlib import metadata
import json
import os
from pathlib import Path
import sys
import time

import numpy as np

from robomimic_tasks import TASKS, camera_keys, proprio_keys, task_from_env
from robomimic_actions import DEFAULT_ACTION_SPEC, EXECUTE, action_spec, check_codec_spec
from robomimic_bar_fitcheck import (
    CODEC, DEFAULT_ORIENTATION_ENCODING, DEFAULT_STATE_PROMPT_FORMAT, POSITION_OFFSET, bar_inputs, bar_model,
    bar_processor, bar_prompt, checked_tokens, decoded_actions, observation_state, runtime, snapshot_file_hashes,
)
from robomimic_can_bc_eval import read_report, rollout, seeded_scene
from robomimic_can_codec_eval import codec_weight_hashes
from robomimic_can_replay import PROPRIO, REPORTS, lock_output, robosuite_version, sha256, write_json


class ChunkPolicy:
    def __init__(self, model, processor, codec, train, device, dtype, *, execute=None, temporal_ensemble=False):
        self.spec = action_spec(train)
        if execute is None:
            execute = self.spec.execute
        if not 1 <= execute <= self.spec.horizon:
            raise ValueError(f"Expected between 1 and {self.spec.horizon} executed actions per prediction")
        self.model, self.processor, self.codec = model, processor, codec
        self.device, self.dtype = device, dtype
        self.execute = execute
        self.temporal_ensemble = temporal_ensemble
        self.task = train.get("task", "can")
        self.embodiment = train["embodiment"]
        self.orientation_encoding = train.get("orientation_encoding", DEFAULT_ORIENTATION_ENCODING)
        self.state_prompt_format = train.get("state_prompt_format", DEFAULT_STATE_PROMPT_FORMAT)
        self.center = np.asarray(train["state_center"], dtype=np.float32)
        self.scale = np.asarray(train["state_scale"], dtype=np.float32)
        self.image_size = train["image_size"]

    def start_episode(self):
        self.pending = deque()
        self.chunk_ms = []
        self.previous_plans = deque()
        self.step = 0

    def __call__(self, ob):
        if not self.pending:
            import torch
            from PIL import Image

            start = time.perf_counter()
            state = observation_state(self.task, ob, self.orientation_encoding)
            frames = [np.asarray(ob[key]) for key in camera_keys(self.task)]
            if any(frame.shape != (self.image_size, self.image_size, 3) or frame.dtype != np.uint8 for frame in frames):
                raise ValueError("BAR expects raw RGB frames in the same format as the training HDF5")
            prompts = [bar_prompt(self.task, state, self.center, self.scale,
                                  state_prompt_format=self.state_prompt_format)]
            images = [[Image.fromarray(frame) for frame in frames]]
            inputs = bar_inputs(self.processor, prompts, images, self.device, self.dtype)
            with torch.no_grad():
                actions = self.plan_chunk(inputs, state)
            if len(actions) < self.execute:
                raise RuntimeError("The policy returned fewer actions than the execution length")
            self.pending.extend(self.ensemble_prefix(actions) if self.temporal_ensemble else actions[:self.execute])
            self.chunk_ms.append((time.perf_counter() - start) * 1000)
        self.step += 1
        return self.pending.popleft()

    def plan_chunk(self, inputs, state):
        return self.predict_chunk(inputs)

    def rollout_metadata(self):
        return {"action_spec": self.spec.as_dict()}

    def ensemble_prefix(self, actions):
        """Average arm commands from plans covering the same step; use the newest gripper command."""
        while self.previous_plans and self.previous_plans[0][0] + len(self.previous_plans[0][1]) <= self.step:
            self.previous_plans.popleft()
        prefix = actions[:self.execute].copy()
        axes = self.spec.arm_axes
        counts = np.ones(self.execute, dtype=prefix.dtype)
        for start, plan in self.previous_plans:
            offset = self.step - start
            overlap = min(self.execute, len(plan) - offset)
            prefix[:overlap, axes] += plan[offset:offset + overlap, axes]
            counts[:overlap] += 1
        prefix[:, axes] /= counts[:, None]
        self.previous_plans.append((self.step, actions))
        return prefix

    def predict_chunk(self, inputs):
        import torch

        with torch.autocast("cuda", dtype=self.dtype):
            tokens = self.model.generate(**inputs, position_offset=POSITION_OFFSET, do_sample=False,
                                         check_finite_logits=True)
        labels = checked_tokens(tokens.cpu().numpy(), 1, self.spec)
        return decoded_actions(self.codec, labels, self.embodiment, self.spec)[0]


def restore_trainable(model, checkpoint, *, include_frozen=()):
    import torch

    parameters = {name: value for name, value in model.named_parameters() if value.requires_grad or name in include_frozen}
    weights = torch.load(checkpoint, map_location="cpu", weights_only=True)
    if weights.keys() != parameters.keys():
        raise SystemExit("BAR checkpoint trainable parameter names do not match the model")
    with torch.no_grad():
        for name, parameter in parameters.items():
            if parameter.shape != weights[name].shape:
                raise SystemExit(f"BAR checkpoint parameter shape changed for {name}")
            parameter.copy_(weights[name])


def reference_environment(reference, env_meta):
    import torch

    plan = reference["plan"]
    packages = {name: metadata.version(name) for name in ("robomimic", "robosuite", "mujoco")}
    differences = [f"{name}: BC={plan['packages'].get(name)}, BAR={version}"
                   for name, version in packages.items() if plan["packages"].get(name) != version]
    if differences:
        raise SystemExit("Simulator versions differ: " + ", ".join(differences))

    bc_env = reference.get("env_metadata")
    if bc_env is None:
        checkpoint = Path(plan["checkpoint"])
        if not checkpoint.is_file() or sha256(checkpoint) != plan["checkpoint_sha256"]:
            raise SystemExit(f"{checkpoint}: the original BC checkpoint is required to verify this bank's environment")
        bc_env = torch.load(checkpoint, map_location="cpu", weights_only=True)["env_metadata"]
    if json.dumps(bc_env, sort_keys=True) != json.dumps(env_meta, sort_keys=True):
        raise SystemExit("BAR and BC use different environment metadata")
    return packages


def reference_bank(path, count, env_meta):
    reference = json.loads(path.read_text(encoding="utf-8"))
    seeds, rows = reference["plan"]["seeds"], reference["episodes"]
    if (reference.get("status") != "completed" or seeds != [row["seed"] for row in rows]
            or len({row["state_sha256"] for row in rows}) != len(rows) or count > len(rows)):
        raise SystemExit(f"{path}: expected a completed BC comparison bank with at least {count} scenes")
    return rows[:count], reference["plan"]["horizon"], reference_environment(reference, env_meta)


def seeded_bank(seed_start, count, env_meta):
    packages = {name: metadata.version(name) for name in ("robomimic", "robosuite", "mujoco")}
    if packages["robosuite"] != robosuite_version(env_meta):
        raise SystemExit("The installed robosuite version must match the checkpoint environment")
    return [dict(seed=seed) for seed in range(seed_start, seed_start + count)], TASKS[task_from_env(env_meta)].horizon, packages


def checked_bar_run(run, *, vlm_snapshot=None, codec_snapshot=None):
    train_path = run / "train.json"
    train = json.loads(train_path.read_text(encoding="utf-8"))
    if train.get("status") != "completed":
        raise SystemExit(f"{train_path}: BAR training is incomplete")
    task = train.get("task", "can")
    if task not in TASKS or action_spec(train).action_dim != TASKS[task].action_dim:
        raise SystemExit(f"{train_path}: BAR action width does not match the task")
    weights = run / train["best"]["weights"]
    vlm_path = vlm_snapshot if vlm_snapshot is not None else Path(train["vlm"]["snapshot"])
    codec_path = codec_snapshot if codec_snapshot is not None else Path(train["codec"]["snapshot"])
    vlm_files = train["vlm"].get("files_sha256")
    if not vlm_files:
        raise SystemExit(f"{train_path}: vlm.files_sha256 was not recorded at training time. "
                         "The original VLM snapshot checksums are required to verify this checkpoint.")
    if snapshot_file_hashes(vlm_path) != vlm_files:
        raise SystemExit("The frozen VLM snapshot must match the weights, processor and tokenizer recorded in training")
    if (sha256(weights) != train["best"]["weights_sha256"]
            or sha256(codec_path / "config.json") != train["codec"]["config_sha256"]
            or codec_weight_hashes(codec_path) != train["codec_weights_sha256"]):
        raise SystemExit("A checkpoint or base model changed after BAR training")
    check_codec_spec(codec_path, train["embodiment"], action_spec(train))
    return train, weights


def load_bar_models(args, train, weights):
    import torch

    torch.set_num_threads(2)
    device, dtype, backend = runtime(args, torch)
    if backend != train["backend"] or str(dtype) != train["dtype"]:
        raise SystemExit("Use the attention backend and precision recorded in the BAR checkpoint")
    sys.path.insert(0, str(CODEC))
    from actioncodec import ActionCodec

    vlm_path, codec_path = Path(train["vlm"]["snapshot"]), Path(train["codec"]["snapshot"])
    processor = bar_processor(vlm_path)
    model = bar_model(vlm_path, device, dtype, backend, action_hidden_size=train.get("action_hidden_size"),
                      train_vision_projector=train.get("train_vision_projector", False), spec=action_spec(train))
    restore_trainable(model, weights)
    model.eval()
    codec = ActionCodec.from_pretrained(str(codec_path)).to(device=device, dtype=torch.float32).eval()
    return model, processor, codec, device, dtype


def evaluation_plan(bank, horizon, device, gpu, weights_sha, train_path, bc_sha, simulator_versions):
    return dict(seeds=[row["seed"] for row in bank], horizon=horizon, device=str(device), gpu=gpu,
                checkpoint_sha256=weights_sha, train_sha256=sha256(train_path), bc_report_sha256=bc_sha,
                simulator_versions=simulator_versions)


def observation_fingerprint(observation, cameras, proprio=PROPRIO):
    def digest(keys):
        value = hashlib.sha256()
        for key in keys:
            array = np.ascontiguousarray(observation[key])
            value.update(str((key, array.shape, array.dtype.str)).encode())
            value.update(array.tobytes())
        return value.hexdigest()

    return dict(rgb_sha256=digest(cameras), proprio_sha256=digest(proprio))


class LiftProgress:
    def __init__(self, env):
        self.task = env.base_env
        self.initial_height = self.cube_height()
        self.max_height = self.initial_height
        self.first_grasp_step = None

    def cube_height(self):
        return float(self.task.sim.data.body_xpos[self.task.cube_body_id, 2])

    def step(self, index):
        self.max_height = max(self.max_height, self.cube_height())
        if self.first_grasp_step is None and self.task._check_grasp(
            gripper=self.task.robots[0].gripper, object_geoms=self.task.cube,
        ):
            self.first_grasp_step = index

    def summary(self):
        table_height = float(self.task.model.mujoco_arena.table_offset[2])
        return dict(first_grasp_step=self.first_grasp_step,
                    max_cube_rise_m=self.max_height - self.initial_height,
                    max_cube_height_above_table_m=self.max_height - table_height)


def evaluate_policy(policy, env_metadata, bank, plan, out, compare_bc):
    from robomimic.utils import env_utils, obs_utils

    task = task_from_env(env_metadata)
    cameras = camera_keys(task)
    proprio = proprio_keys(task)
    obs_utils.initialize_obs_modality_mapping_from_dict({"low_dim": list(proprio), "rgb": list(cameras)})

    def make_env():
        env = env_utils.create_env_from_metadata(env_meta=env_metadata, render=False,
                                                render_offscreen=False, use_image_obs=True)
        env.postprocess_visual_obs = False
        return env

    plan = dict(plan, **policy.rollout_metadata(), execute=policy.execute, temporal_ensemble=policy.temporal_ensemble)
    if task == "transport":
        from robomimic_transport_anchor_replay import CARRY_DISTANCE_M, TransportProgress

        plan["transport_carry_distance_m"] = CARRY_DISTANCE_M
        plan["mujoco_gl"] = os.environ.get("MUJOCO_GL")
    frame_root = os.environ.get("ROBOMIMIC_START_RGB_BANK")
    frame_bank = None
    if frame_root:
        if task != "lift":
            raise ValueError("Archived first-frame matching is currently defined for Lift")
        from robomimic_start_frames import StartFrames
        frame_bank = StartFrames(frame_root)
        plan["start_rgb_bank_sha256"] = frame_bank.sha256
    legacy = {"execute": EXECUTE, "temporal_ensemble": False}
    if "action_spec" in plan:
        legacy["action_spec"] = DEFAULT_ACTION_SPEC.as_dict()
    report = read_report(out, plan, default_plan_fields=legacy)
    rows = report["episodes"]
    for previous, reference in zip(rows, bank):
        if any(key in reference and previous.get(key) != reference[key]
               for key in ("state_sha256", "rgb_sha256", "proprio_sha256")):
            raise SystemExit("An existing BAR replay starts from a different physical or sensor state")
    signatures = {row["state_sha256"] for row in rows}
    write_json(out, report)
    for reference in bank[len(rows):]:
        seed = reference["seed"]
        episode_started = time.perf_counter()
        audit = {}
        with seeded_scene(make_env, seed) as (env, obs, signature):
            if "state_sha256" in reference and signature != reference["state_sha256"]:
                raise RuntimeError(f"Seed {seed} does not reproduce the stored BC initial state")
            if signature in signatures:
                raise RuntimeError(f"Seed {seed} duplicated an earlier initial physics state")
            if frame_bank is not None:
                obs, audit["reset_rgb_drift"] = frame_bank.match(seed, obs, signature, cameras, proprio,
                                                                 observation_fingerprint)
            observation = observation_fingerprint(obs, cameras, proprio)
            if any(key in reference and value != reference[key] for key, value in observation.items()):
                raise RuntimeError(f"Seed {seed} does not reproduce the frozen sensor inputs")
            if task == "lift":
                progress = LiftProgress(env)
                result = rollout(policy, env, obs, plan["horizon"], after_step=progress.step)
                result["lift_progress"] = progress.summary()
            elif task == "transport":
                progress = TransportProgress(env.base_env)
                result = rollout(policy, env, obs, plan["horizon"], after_step=progress.step)
                result["transport_progress"] = progress.phases
            elif task == "square" and getattr(policy, "record_square_progress", False):
                from robomimic_square_progress import SquareProgress

                progress = SquareProgress(env)
                result = rollout(policy, env, obs, plan["horizon"], after_action=progress.step,
                                 record_termination=True)
                result["square_progress"] = progress.summary()
            else:
                result = rollout(policy, env, obs, plan["horizon"], record_termination=getattr(policy, "record_mechanism_plans", False))
        signatures.add(signature)
        episode = dict(seed=seed, state_sha256=signature, chunk_ms=policy.chunk_ms,
                       first_success_step=result["steps"] if result["success"] else None,
                       seconds=time.perf_counter() - episode_started, **audit, **observation, **result)
        if getattr(policy, "record_mechanism_plans", False):
            episode.update(first_plan_sha256=policy.first_plan_sha256, replans=len(policy.chunk_ms))
        trace = getattr(policy, "geometry_donor_trace", None)
        if trace is not None:
            if len(trace) != len(policy.chunk_ms):
                raise RuntimeError("Expected one geometry donor per recorded plan")
            episode["geometry_donors"] = trace
        if "success" in reference:
            episode["bc_success"] = reference["success"]
        rows.append(episode)
        write_json(out, report)
        print(f"{len(rows)}/{len(bank)} seed={seed} success={int(result['success'])} "
              f"steps={result['steps']} successes={sum(row['success'] for row in rows)}", flush=True)

    successes = sum(row["success"] for row in rows)
    latency = [ms for row in rows for ms in row["chunk_ms"]]
    report.update(status="completed", successes=successes, success_rate=successes / len(bank),
                  model_calls=len(latency),
                  chunk_ms_p50=float(np.median(latency)), chunk_ms_p95=float(np.percentile(latency, 95)))
    if task == "lift" and all("lift_progress" in row for row in rows):
        phases = [row["lift_progress"] for row in rows]
        report["lift_progress"] = dict(
            grasped_episodes=sum(p["first_grasp_step"] is not None for p in phases),
            median_max_cube_rise_m=float(np.median([p["max_cube_rise_m"] for p in phases])),
            max_cube_rise_m=max(p["max_cube_rise_m"] for p in phases),
        )
    if task == "transport":
        events = ("payload_grasp", "payload_carry", "trash", "payload")
        report["transport_progress"] = {
            event: sum(row["transport_progress"][event] is not None for row in rows) for event in events
        }
    if task == "tool_hang" and plan["horizon"] == 800:
        by_horizon = {limit: sum(row["success"] and row["steps"] <= limit for row in rows) for limit in (700, 800)}
        report["success_by_horizon"] = {limit: dict(successes=count, success_rate=count / len(bank))
                                        for limit, count in by_horizon.items()}
    if compare_bc:
        report.update(bc_successes=sum(row["bc_success"] for row in rows),
                      wins=sum(row["success"] and not row["bc_success"] for row in rows),
                      losses=sum(row["bc_success"] and not row["success"] for row in rows))
    write_json(out, report)
    print(f"BAR {successes}/{len(bank)}, SR {report['success_rate']:.1%}. Saved {out}", flush=True)
    return report


def evaluate(args):
    import torch

    train, weights = checked_bar_run(args.run)
    if args.execute is not None and not 1 <= args.execute <= action_spec(train).horizon:
        raise SystemExit("--execute must be within the action plan horizon recorded in training")
    if args.out.resolve() == weights.resolve():
        raise SystemExit("Use a separate output path for the BAR evaluation report")
    if args.seed_start is None:
        bank, horizon, simulator_versions = reference_bank(args.bc_report, args.count, train["env_metadata"])
        bc_sha = sha256(args.bc_report)
    else:
        bank, horizon, simulator_versions = seeded_bank(args.seed_start, args.count, train["env_metadata"])
        bc_sha = None
    if args.max_steps is not None:
        horizon = min(horizon, args.max_steps)

    model, processor, codec, device, dtype = load_bar_models(args, train, weights)
    policy = ChunkPolicy(model, processor, codec, train, device, dtype, execute=args.execute,
                         temporal_ensemble=args.temporal_ensemble)
    plan = evaluation_plan(bank, horizon, device, torch.cuda.get_device_name(device),
                           train["best"]["weights_sha256"], args.run / "train.json", bc_sha,
                           simulator_versions)
    evaluate_policy(policy, train["env_metadata"], bank, plan, args.out,
                    compare_bc=bc_sha is not None and args.max_steps is None)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", required=True, type=Path)
    bank = parser.add_mutually_exclusive_group()
    bank.add_argument("--bc-report", type=Path, default=REPORTS / "bc_rnn_epoch50_dev50.json")
    bank.add_argument("--seed-start", type=int, help="Evaluate fresh starts without a BC comparison report")
    parser.add_argument("--out", required=True, type=Path)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--count", type=int, default=50)
    parser.add_argument("--execute", type=int,
                        help="Commands to execute before replanning. Defaults to the training setting.")
    parser.add_argument("--temporal-ensemble", action="store_true",
                        help="Average overlapping arm predictions while keeping the newest gripper commands")
    parser.add_argument("--max-steps", type=int, help="Limit episode length for a rollout smoke")
    args = parser.parse_args()
    args.profile = "v100"
    if not args.device.startswith("cuda:") or args.count < 1 or (args.max_steps is not None and args.max_steps < 1):
        parser.error("Expected an explicit CUDA device and positive rollout settings")
    if args.seed_start is not None and not 0 <= args.seed_start <= 2**32 - args.count:
        parser.error("Rollout seeds must fit in the uint32 range")
    if args.out.resolve() in {args.bc_report.resolve(), (args.run / "train.json").resolve(),
                              (args.run / "bar_weights.pt").resolve(), (args.run / "labels.npz").resolve()}:
        parser.error("Use a separate output path for the BAR evaluation report")
    with lock_output(args.out):
        evaluate(args)


if __name__ == "__main__":
    main()
