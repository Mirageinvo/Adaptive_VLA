#!/usr/bin/env python3
"""Probe the last K-26 leaf visual prior on a frozen Robomimic Square tree."""

import argparse
from collections import deque
import hashlib
import json
import math
from pathlib import Path

import numpy as np
import torch

import k26_attention
from robomimic_actions import EXECUTE
from robomimic_can_bc_eval import seeded_scene
from robomimic_can_replay import CAMERAS, PROPRIO, SQUARE_ROOT, lock_output, sha256, write_json
from robomimic_square_latency import observation_bank
from robomimic_square_tree import checked_tree_run, load_tree_policy, rollout_bank


MODES = ("own", "uniform", "swapped")
PARENT_PERMUTATION = (4, 5, 6, 7, 0, 1, 2, 3)
SIZES = (4, 8, 16)
N_UPPER = sum(SIZES[:-1])
OBS_KEYS = (*PROPRIO, *(f"{name}_image" for name in CAMERAS))


def array_sha(*values):
    digest = hashlib.sha256()
    for value in values:
        array = np.ascontiguousarray(value)
        digest.update(str((array.shape, array.dtype.str)).encode())
        digest.update(array.tobytes())
    return digest.hexdigest()


def route_leaves(ops, scores, valid, eps, mode):
    stock = ops["tree_probs"](scores, valid, SIZES, eps)
    mid = stock["logP"][:, :, SIZES[0]:N_UPPER]
    perm = torch.tensor(PARENT_PERMUTATION, device=scores.device)
    own, swapped = mid.exp(), mid.index_select(2, perm).exp()
    parent_tv = (own - swapped).abs().sum(-1).mean() / 2
    if mode == "own":
        probs = stock["P"]
    else:
        mask = valid[:, None, None, :]
        uniform = ops["log_uniform"](valid, scores.dtype)
        if mode == "uniform":
            prior = uniform
        elif mode == "swapped":
            other = mid.index_select(2, perm).repeat_interleave(2, dim=2)
            prior = torch.logaddexp(other + math.log1p(-eps), uniform + math.log(eps))
        else:
            raise ValueError(f"Unknown leaf prior {mode}")
        leaf_logits = (scores[:, :, N_UPPER:] + prior).masked_fill(~mask, -torch.inf)
        probs = torch.cat((stock["P"][:, :, :N_UPPER], leaf_logits.log_softmax(-1).exp()), dim=2)
    leaf_tv = (probs[:, :, N_UPPER:] - stock["P"][:, :, N_UPPER:]).abs().sum(-1).mean((0, 1)) / 2
    return probs, parent_tv, leaf_tv


class PriorProbe:
    def __init__(self, policy):
        self.policy = policy
        self.ops = k26_attention.build(torch)

    @torch.no_grad()
    def chunk(self, observation, mode):
        model = self.policy.model
        router = model.router
        forward = router.forward
        traces = {}
        calls = 0

        def route(ha, keys, values, valid, sizes, hierarchical, collect=False, keep_maps=False):
            nonlocal calls
            calls += 1
            last = calls == len(k26_attention.AFTER)
            stock, info = forward(ha, keys, values, valid, sizes, hierarchical,
                                  collect=collect, keep_maps=keep_maps or last)
            if not last:
                return stock, info
            if sizes != SIZES or not hierarchical or not 0 < router.eps < 1:
                raise RuntimeError("Expected a K-26 tree at the final visual router")
            with torch.autocast(ha.device.type, enabled=False):
                scores = info["maps"]["S"].to(ha.device)
                probs, parent_tv, leaf_tv = route_leaves(self.ops, scores, valid, router.eps, mode)
                if mode != "own":
                    ctx = self.ops["weighted_context"](probs, values)
            upper = probs[:, :, :N_UPPER].cpu()
            if not torch.equal(upper, info["maps"]["P"][:, :, :N_UPPER]):
                raise RuntimeError("Leaf prior intervention changed the upper visual maps")
            traces.update(parent_tv=float(parent_tv), leaf_tv=leaf_tv.cpu().numpy(),
                          upper_maps_sha256=array_sha(upper.numpy()))
            if mode != "own":
                patched = ha + router.gamma * router.Wo(ctx).to(ha.dtype)
                stock = torch.cat((stock[:, :N_UPPER], patched[:, N_UPPER:]), dim=1)
            return stock, info

        def geometry(_module, _args, out):
            weights = out["weights"][0, :EXECUTE].float().cpu().numpy()
            traces["geometry_sha256"] = array_sha(*(out[k].float().cpu().numpy() for k in
                                                    ("root", "mid", "leaves", "weights")))
            traces["weighted_leaf_tv"] = float(weights.mean(0) @ traces.pop("leaf_tv"))

        router.forward = route
        hook = model.register_forward_hook(geometry)
        try:
            self.policy.start_episode()
            first = self.policy(ob=observation)
            actions = np.stack((first, *self.policy.pending))
        finally:
            hook.remove()
            router.forward = forward
        self.policy.pending.clear()
        if calls != len(k26_attention.AFTER) or actions.shape != (EXECUTE, 7):
            raise RuntimeError("The probe did not produce one complete Square chunk")
        return actions, traces


def action_changes(own, other):
    delta = own - other
    return dict(translation_rmse=float(np.sqrt(np.mean(delta[:, :3] ** 2))),
                rotation_rmse=float(np.sqrt(np.mean(delta[:, 3:6] ** 2))),
                gripper_changes=int(np.count_nonzero(own[:, 6] != other[:, 6])))


def compare_chunks(chunks):
    own, geometry = chunks["own"]
    result = {}
    for mode, (actions, metrics) in chunks.items():
        if geometry["geometry_sha256"] != metrics["geometry_sha256"]:
            raise RuntimeError("Leaf prior intervention changed the already constructed tree geometry")
        if geometry["upper_maps_sha256"] != metrics["upper_maps_sha256"]:
            raise RuntimeError("Leaf prior intervention changed the root or intermediate maps")
        result[mode] = dict(metrics, **action_changes(own, actions))
    return result


def state_sha(env):
    return array_sha(env.base_env.sim.get_state().flatten())


def relative_nut(env):
    raw = env.base_env
    nut = raw.obj_body_id[raw.nuts[0].name]
    pos = raw.sim.data.body_xpos
    return pos[nut] - pos[raw.peg1_body_id]


def fork_prefix(policy, env, observation, horizon, lift_height, fork_xy_max=None):
    start_z = relative_nut(env)[2]
    elevated = deque(maxlen=EXECUTE)
    commands = []
    policy.start_episode()
    for step in range(1, horizon + 1):
        action = policy(ob=observation)
        commands.append(action.copy())
        observation, _, done, _ = env.step(action)
        if done or env.is_success()["task"]:
            break
        offset = relative_nut(env)
        elevated.append(offset[2] - start_z >= lift_height)
        if (step % EXECUTE == 0 and step <= horizon - EXECUTE and all(elevated)
                and (fork_xy_max is None or np.linalg.norm(offset[:2]) <= fork_xy_max)):
            fork_observation = {key: np.array(observation[key], copy=True) for key in OBS_KEYS}
            return commands, state_sha(env), fork_observation
    return None


def replay_branch(probe, make_env, start, prefix, mode, horizon):
    commands, fork_state, fork_observation = prefix
    with seeded_scene(make_env, start["seed"]) as (env, observation, signature):
        if signature != start["state_sha256"]:
            raise RuntimeError("The rollout initial state differs from the pinned reference")
        for action in commands:
            observation, _, done, _ = env.step(action)
            if done or env.is_success()["task"]:
                raise RuntimeError("The replayed prefix ended before the intervention")
        if state_sha(env) != fork_state or any(
            not np.array_equal(observation[key], fork_observation[key]) for key in PROPRIO
        ):
            raise RuntimeError("The replayed prefix differs in simulator state or proprioception")

        # Offscreen RGB can differ by one intensity level on identical physics.
        # Feed every mode the same captured observation at the intervention.
        camera_difference = {}
        for camera in CAMERAS:
            key = f"{camera}_image"
            current, captured = observation[key], fork_observation[key]
            if current.shape != captured.shape or current.dtype != captured.dtype:
                raise RuntimeError("The replayed prefix camera format differs")
            delta = np.subtract(current, captured, dtype=np.float32)
            camera_difference[camera] = float(np.abs(delta).max())
        actions, metrics = probe.chunk(fork_observation, mode)
        probe.policy.step = len(commands) + EXECUTE
        states, positions = [], [relative_nut(env).tolist()]
        for step in range(len(commands) + 1, horizon + 1):
            i = step - len(commands) - 1
            action = actions[i] if i < EXECUTE else probe.policy(ob=observation)
            observation, _, done, _ = env.step(action)
            states.append(state_sha(env))
            positions.append(relative_nut(env).tolist())
            success = bool(env.is_success()["task"])
            if success or done:
                break
    return actions, metrics, dict(success=success, steps=step, states=states, nut_minus_peg_m=positions,
                                  fork_render_max_abs=camera_difference)


def episode(probe, make_env, start, horizon, lift_height, fork_xy_max=None):
    with seeded_scene(make_env, start["seed"]) as (env, observation, signature):
        if signature != start["state_sha256"]:
            raise RuntimeError("The rollout initial state differs from the pinned reference")
        prefix = fork_prefix(probe.policy, env, observation, horizon, lift_height, fork_xy_max)
    if prefix is None:
        return dict(start, fork_reached=False)
    rows = {mode: replay_branch(probe, make_env, start, prefix, mode, horizon) for mode in MODES}
    diff = compare_chunks({mode: row[:2] for mode, row in rows.items()})
    stock = rows["own"][2]["states"]
    fork_step = len(prefix[0])
    fork_xy_m = float(np.linalg.norm(rows["own"][2]["nut_minus_peg_m"][0][:2]))
    branches = {}
    for mode, (actions, _, branch) in rows.items():
        divergence = next((fork_step + i for i, (x, y) in enumerate(zip(stock, branch["states"]), 1) if x != y), None)
        xy = np.asarray(branch["nut_minus_peg_m"][1:EXECUTE + 1])[:, :2]
        branches[mode] = dict(branch, **diff[mode], first_state_divergence=divergence, actions=actions.tolist(),
                              intervention_steps=len(xy), min_xy_first_chunk_m=float(np.linalg.norm(xy, axis=1).min()))
    return dict(start, fork_reached=True, fork_step=fork_step, fork_xy_m=fork_xy_m, fork_state_sha256=prefix[1],
                fork_observation_sha256=array_sha(*(prefix[2][key] for key in OBS_KEYS)), branches=branches)


def summarize(report):
    forks = [e["branches"] for e in report["episodes"] if e["fork_reached"]]
    pairs = {}
    for mode in MODES[1:]:
        diff = [int(x["own"]["success"]) - int(x[mode]["success"]) for x in forks]
        wins, losses = diff.count(1), diff.count(-1)
        pairs[f"own_minus_{mode}"] = dict(wins=wins, losses=losses,
                                           delta_sr=(wins - losses) / len(forks) if forks else None)
    report.update(starts=len(report["episodes"]), forks=len(forks),
                  successes={mode: sum(x[mode]["success"] for x in forks) for mode in MODES},
                  comparisons=pairs)
    if report["offline"] and "offline_summary" not in report:
        report["offline_summary"] = {
            mode: {key: dict(zip(("median", "p95"), np.percentile(
                [row["modes"][mode][key] for row in report["offline"]], (50, 95),
            ).tolist())) for key in ("parent_tv", "weighted_leaf_tv", "translation_rmse",
                                      "rotation_rmse", "gripper_changes")}
            for mode in MODES
        }


def evaluate(args):
    snapshot, base, weights = checked_tree_run(args.run)
    reference = args.reference or args.run / "replay_dev32.json"
    ref_plan = json.loads(reference.read_text(encoding="utf-8"))["plan"]
    train_path = args.run / "train.json"
    if (snapshot["mode"] != "parents_attn24" or ref_plan["checkpoint_sha256"] != snapshot["weights_sha256"]
            or ref_plan["train_sha256"] != sha256(train_path)):
        raise SystemExit("Use a completed reference rollout of the exact Square tree checkpoint")
    protected = {p.resolve() for p in (reference, train_path, weights, base / "train.json", args.dataset)}
    if args.out.resolve() in protected:
        raise SystemExit("Use a separate intervention report")
    torch.set_num_threads(2)
    torch.cuda.set_device(args.device)
    policy, parent = load_tree_policy(args, snapshot, base, weights)
    if parent["task"] != "square":
        raise SystemExit("The lift trigger is defined only for NutAssemblySquare")
    bank, horizon, versions, _ = rollout_bank(parent, reference, None, max(1, args.count))
    bank = bank[:args.count]
    plan = dict(run=str(args.run.resolve()), weights_sha256=snapshot["weights_sha256"],
                train_sha256=sha256(train_path), reference_sha256=sha256(reference), starts=bank,
                horizon=horizon, execute=EXECUTE, dataset_sha256=parent["dataset_sha256"],
                device=args.device, gpu=torch.cuda.get_device_name(args.device), simulator_versions=versions,
                offline_frames=args.offline_frames, lift_height_m=args.lift_height,
                lift_steps=EXECUTE, fork_xy_max_m=args.fork_xy_max, parent_permutation=list(PARENT_PERMUTATION),
                probe_sha256=sha256(Path(__file__)))
    probe = PriorProbe(policy)
    if args.out.exists():
        report = json.loads(args.out.read_text(encoding="utf-8"))
        if report["plan"] != plan or any(
            any(e[k] != start[k] for k in ("seed", "state_sha256"))
            for e, start in zip(report["episodes"], bank, strict=False)
        ) or len(report["episodes"]) > len(bank):
            raise SystemExit("Existing probe report belongs to a different plan")
    else:
        report = dict(status="incomplete", plan=plan, offline=[], episodes=[])
        write_json(args.out, report)
    if args.offline_frames and not report["offline"]:
        frames = observation_bank(args.dataset, parent)
        indexes = np.linspace(0, len(frames) - 1, args.offline_frames, dtype=int)
        for i in indexes:
            demo, t, observations = frames[i]
            ob = observations[0]
            policy.start_episode()
            native = np.stack((policy(ob=ob), *policy.pending))
            plans = {mode: probe.chunk(ob, mode) for mode in MODES}
            if not np.array_equal(native, plans["own"][0]):
                raise RuntimeError("The unmodified prior differs from the stock policy")
            report["offline"].append(dict(demo=demo, start=t, modes=compare_chunks(plans)))
        summarize(report)
        write_json(args.out, report)
        print(f"Completed {len(report['offline'])} matched offline observations", flush=True)

    if len(report["episodes"]) < len(bank):
        from robomimic.utils import env_utils, obs_utils

        obs_utils.initialize_obs_modality_mapping_from_dict({
            "low_dim": list(PROPRIO), "rgb": [f"{name}_image" for name in CAMERAS],
        })

        def make_env():
            env = env_utils.create_env_from_metadata(env_meta=parent["env_metadata"], render=False,
                                                    render_offscreen=False, use_image_obs=True)
            env.postprocess_visual_obs = False
            return env

        for start in bank[len(report["episodes"]):]:
            row = episode(probe, make_env, start, horizon, args.lift_height, args.fork_xy_max)
            report["episodes"].append(row)
            summarize(report)
            write_json(args.out, report)
            print(f"{report['starts']}/{len(bank)} starts, {report['forks']} forks, "
                  f"{report['successes']} successes", flush=True)
    summarize(report)
    report["status"] = "completed"
    write_json(args.out, report)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", required=True, type=Path)
    parser.add_argument("--reference", type=Path)
    parser.add_argument("--dataset", type=Path, default=SQUARE_ROOT / "full_image.hdf5")
    parser.add_argument("--out", required=True, type=Path)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--offline-frames", type=int, default=80)
    parser.add_argument("--count", type=int, default=0)
    parser.add_argument("--lift-height", type=float, default=0.03)
    parser.add_argument("--fork-xy-max", type=float,
                        help="Wait for the lifted nut to be within this XY distance of the peg, in meters (requires --count)")
    args = parser.parse_args()
    args.profile = "v100"
    if args.fork_xy_max is not None and args.count < 1:
        parser.error("--fork-xy-max requires --count greater than zero")
    if (not args.device.startswith("cuda:") or not 0 <= args.offline_frames <= 80 or args.count < 0
            or not (args.offline_frames or args.count) or not math.isfinite(args.lift_height) or args.lift_height <= 0
            or (args.fork_xy_max is not None and (not math.isfinite(args.fork_xy_max) or args.fork_xy_max <= 0))):
        parser.error("Use CUDA, positive lift height and at least one offline observation or rollout start")
    with lock_output(args.out):
        evaluate(args)


if __name__ == "__main__":
    main()
