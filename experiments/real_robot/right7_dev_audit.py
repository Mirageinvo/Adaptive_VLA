"""Evaluate verified 7D BAR and the three Tree exits on one frozen dev bank over real loopback RPC."""

from argparse import ArgumentParser
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from hashlib import sha256
import json
from pathlib import Path
import secrets
from time import monotonic_ns

import grpc
import h5py
import numpy as np
import torch

from .data import MODEL_CONTRACT, Windows, observation_stamps_ns, sha256_file, write_new_json
from .grip_refit import GRIP_SCHEMA, install_observer, verify_contract
from .observe import Observation, validate_plan
from .offline import ReplayPolicy, joint_errors, timing_summary
from .piper_control import Controller, Limits, warm_projector
from .piper_execution_audit import direction_class
from .piper_execution_optimizer import verify_stoppable
from .piper_feasibility import reconstruct_velocities
from .piper_grip_audit import PrematureWidthAudit, grip_crossing
from .piper_rpc import OPTIONS, PolicyClient, PolicyService, rpc
from .piper_trajectory import MotionRejected
from .protocol import EXECUTE, HORIZON, MODEL_CAMERAS, SCHEMA_VERSION


MAX_PLAN_AGE_NS = 500_000_000
MOTION_RAD = .01


def percentiles(values):
    return dict(zip(("p50", "p95"), np.percentile(values, [50, 95]).tolist(), strict=True))


def initial_state_result(measured, velocity, limits):
    """Use the same initial envelope and measured velocity checks as the projector."""
    if np.any((measured < limits.lower) | (measured > limits.upper)):
        return "start_bounds"
    if np.any(np.abs(velocity) > limits.max_velocity[:6]):
        return "start_velocity"
    try:
        verify_stoppable(measured[:6], velocity, limits)
    except MotionRejected as error:
        return error.reason
    return "accepted"


def grip_observations(records, predicted, grip_mode, reviewed, holds, limits):
    """Report anticipation strictly on a forecast produced before the reviewed onset."""
    timing = timing_summary(records, reviewed, mode=grip_mode, hold_intervals=holds)
    anticipatory = []
    for digest, events in reviewed.items():
        for event in events:
            if event["direction"] != "open":
                continue
            onset = event["action_index"]
            start = (onset - 1) // EXECUTE * EXECUTE
            if start < 0:
                continue
            lead = onset - start
            value = float(predicted[digest][start][lead])
            opening = (value >= limits.open_probability if grip_mode == "open_probability"
                       else 1000 * value - event["width_before_mm"] >= 2.)
            anticipatory.append(dict(episode_sha256=digest, action_index=onset, observation_start=start,
                                     lead=lead, predicted=value, opening=bool(opening),
                                     inside_executed_prefix=lead < EXECUTE))
    return dict(timing=timing, anticipatory_release=anticipatory,
                anticipatory_openings=dict(count=sum(x["opening"] for x in anticipatory), total=len(anticipatory),
                                           inside_r8_count=sum(x["opening"] and x["inside_executed_prefix"]
                                                               for x in anticipatory),
                                           inside_r8_total=sum(x["inside_executed_prefix"] for x in anticipatory)))


def audit_policy(client, policy, dataset, reviewed, holds, limits, frame_age_ms):
    records, traces, outcomes, phase_crossings = {}, {}, {}, {}
    rpc_times, inference_times, plan_ages, admitted_margins = [], [], [], []
    reasons, start_states, start_plans, directions, post_directions = (Counter() for _ in range(5))
    paired_grasp = Counter()
    premature_width = PrematureWidthAudit()
    age_ns = round(frame_age_ms * 1e6)
    bank = sha256()
    for ep_index, entry in enumerate(dataset.episodes):
        file, digest, length = (entry[key] for key in ("file", "sha256", "rows"))
        with h5py.File(dataset.root / file, "r") as stream:
            measured = np.asarray(stream["observations/qpos"][:, 7:14], dtype=float)
            velocity = reconstruct_velocities(measured, stream["timestamps"][:, 5])
        start_states[initial_state_result(measured[0], velocity[0], limits)] += 1
        outcomes[file] = []
        events = reviewed.get(digest, [])
        hold = holds.get(digest)
        phase_crossings[digest] = {}
        traces[digest] = {}
        records[digest] = []
        first = dataset.bounds[ep_index - 1] if ep_index else 0
        last = dataset.bounds[ep_index]
        for ordinal, index in enumerate(range(first, last)):
            example = dataset[index]
            start = example["start"]
            bank.update(f"{digest}:{start}:{int(example['valid'][:EXECUTE].sum())}\n".encode())
            started = monotonic_ns()
            observation = Observation(digest, ordinal, dataset.task, started - age_ns, example["cameras"],
                                      example["images"], example["state"], observation_stamps_ns(example["timestamps"]))
            # Keep the raw forecast even if late. The unchanged controller deadline
            # decides whether any of the returned commands would be eligible.
            plan, latency = client.predict(observation, timeout=30.)
            now = monotonic_ns()
            rpc_ms = (now - started) / 1e6
            plan_age_ms = (now - observation.received_ns) / 1e6
            grip = validate_plan(observation, plan, policy.digest, policy.grip_mode)
            traces[digest][start] = grip
            inference_times.append(latency)
            rpc_times.append(rpc_ms)
            plan_ages.append(plan_age_ms)
            count = int(example["valid"][:EXECUTE].sum())
            target = example["target"][:count]
            previous = np.vstack((example["state"], target[:-1]))
            moving = np.max(np.abs(target[:, :6] - previous[:, :6]), axis=1) > MOTION_RAD
            error = plan.joints_rad[:count] - target[:, :6]
            record = dict(joint=error, moving=error[moving], grip=grip[:count])
            if policy.grip_mode == "width_m":
                record.update(grip_width_prediction=grip[:count], grip_width_target=target[:, 6])
            records[digest].append(record)
            if start + HORIZON > length:
                continue

            measured_start, start_velocity = measured[start], velocity[start]
            ctrl = Controller(limits=limits, session_id=digest, checkpoint_id=policy.digest, grip_mode=policy.grip_mode,
                              task=dataset.task, max_plan_age_ns=MAX_PLAN_AGE_NS, max_tick_lateness_ns=15_000_000,
                              timing="projected", io=lambda: (measured_start, start_velocity))
            commands, reason, detail = None, "accepted", None
            try:
                commands = ctrl.run(observation, plan)
            except MotionRejected as error:
                reason, detail = error.reason, str(error)
            except ValueError as error:
                if isinstance(error.__cause__, MotionRejected):
                    reason, detail = error.__cause__.reason, str(error)
                elif "expired" in str(error):
                    reason, detail = "deadline", str(error)
                else:
                    raise
            reasons[reason] += 1
            if start == 0:
                start_plans[reason] += 1
            if commands is not None:
                admitted_margins.append(ctrl.last_budget_ns / 1e6)
            goal = target[EXECUTE - 1, :6] - measured_start[:6]
            raw_direction = projected_direction = None
            if np.max(np.abs(goal)) > MOTION_RAD:
                raw_direction = direction_class(plan.joints_rad[EXECUTE - 1] - measured_start[:6], goal)
                directions[raw_direction] += 1
                projected_direction = ("rejected" if commands is None
                                       else direction_class(commands[-1, :6] - measured_start[:6], goal))
                post_directions[projected_direction] += 1
            for event in events:
                at = event["action_index"]
                if start <= at < start + EXECUTE:
                    crossing = None if commands is None else grip_crossing(np.r_[measured_start[6], commands[:, 6]], event)
                    phase_crossings[digest][event["direction"]] = dict(event, plan_status=reason,
                                                                       crossing_tick=crossing, window_start=start)
            if hold is not None:
                close = next(event["action_index"] for event in events if event["direction"] == "close")
                premature_width.add(file, start, measured_start[6], commands, (close, hold[1]), EXECUTE, settled=hold[0])
            outcomes[file].append(dict(start=start, result=reason, detail=detail, raw_direction=raw_direction,
                                       projected_direction=projected_direction,
                                       rpc_ms=rpc_ms, age_before_controller_ms=plan_age_ms,
                                       margin_ms=None if ctrl.last_budget_ns is None else ctrl.last_budget_ns / 1e6))
        kinds = {event["direction"] for event in events}
        if kinds == {"close", "open"}:
            paired_grasp["reviewed"] += 1
            if all(phase_crossings[digest].get(kind, {}).get("crossing_tick") is not None for kind in kinds):
                paired_grasp["detected_in_both_executed_plans"] += 1
        print(f"{policy.mode} {policy.depth} {file} {len(outcomes[file])} full windows", flush=True)

    all_records = [row for episode in records.values() for row in episode]
    width_events = {kind: [events[kind] for events in phase_crossings.values() if kind in events]
                    for kind in ("close", "open")}
    crossing_summary = {
        kind: dict(reviewed=sum(event["direction"] == kind for events in reviewed.values() for event in events),
                   full_horizon_window=len(items), reached=sum(r["crossing_tick"] is not None for r in items))
        for kind, items in width_events.items()
    }
    return dict(checkpoint=policy.digest, provenance=policy.manifest, windows=len(rpc_times),
                evaluation_bank_sha256=bank.hexdigest(), motion_mae=joint_errors(all_records, "moving"),
                prefix_r8_mae=joint_errors(all_records, "joint"), latency_ms=percentiles(inference_times),
                rpc_ms=percentiles(rpc_times), plan_age_before_controller_ms=percentiles(plan_ages),
                accepted_margin_ms=percentiles(admitted_margins) if admitted_margins else None,
                starting_states=dict(start_states), starting_plans=dict(start_plans), controller=dict(reasons),
                raw_motion_directions=dict(directions), projected_motion_directions=dict(post_directions),
                grip=grip_observations(records, traces, policy.grip_mode, reviewed, holds, limits),
                approved_plan_grip_crossing=crossing_summary, both_grip_events=dict(paired_grasp),
                reviewed_grip_plans=phase_crossings, projected_premature_width=premature_width.report(),
                per_window=outcomes)


def run_rpc(args, policy, dataset, reviewed, holds, limits):
    token = secrets.token_urlsafe(32)
    sample = dataset[0]
    warmup = Observation("audit-warmup", 0, dataset.task, monotonic_ns(),
                         sample["cameras"], sample["images"], sample["state"], observation_stamps_ns(sample["timestamps"]))
    validate_plan(warmup, policy(warmup), policy.digest, policy.grip_mode)
    with ThreadPoolExecutor(max_workers=1) as pool:
        server = grpc.server(pool, options=OPTIONS, maximum_concurrent_rpcs=1)
        service = PolicyService(policy, task=dataset.task, policy=args.policy, stage=args.stage,
                                depth=args.depth, token=token)
        rpc.add_PolicyServicer_to_server(service, server)
        port = server.add_insecure_port("127.0.0.1:0")
        server.start()
        client = PolicyClient(port, token)
        try:
            info = client.info(10.)
            if (info.task, info.policy, info.depth, info.checkpoint_id, info.grip_mode, info.schema_version,
                    tuple(info.cameras)) != (dataset.task, args.policy, args.depth or 0, policy.digest,
                                             policy.grip_mode, SCHEMA_VERSION, MODEL_CAMERAS):
                raise ValueError("Unexpected loopback policy identity")
            client.predict(warmup, 30.)
            return audit_policy(client, policy, dataset, reviewed, holds, limits, args.frame_age_ms)
        finally:
            client.close()
            server.stop(0).wait()


def main():
    parser = ArgumentParser(description=__doc__)
    for flag in ("root", "split", "base", "bar-run", "codec-run", "tree-run", "events", "out"):
        parser.add_argument(f"--{flag}", required=True, type=Path)
    parser.add_argument("--grip-fit", type=Path)
    parser.add_argument("--tree-bar-run", type=Path, help="Exact BAR backbone initializer of the adapted Tree")
    parser.add_argument("--limits", type=Path, default=Path(__file__).with_name("piper_dry_run_limits.json"))
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--frame-age-ms", type=float, default=40.)
    parser.add_argument("--exit", choices=("bar", "L8", "L16", "L24", "all"), default="all")
    args = parser.parse_args()
    if not 0 <= args.frame_age_ms < 150.:
        parser.error("Simulated frame age must lie within the unchanged feedback age limit")
    if args.out.exists():
        raise FileExistsError(args.out)
    split_hash = sha256_file(args.split)
    split = json.loads(args.split.read_text())
    reviewed = json.loads(args.events.read_text())
    if (reviewed["task"], reviewed["partition"], reviewed["split_sha256"]) != (split["task"], "dev", split_hash):
        raise ValueError("Grip event annotations do not match the frozen dev bank")
    dataset = Windows(args.root, split, "dev", stride=EXECUTE)
    if not set(reviewed["episodes"]) <= {entry["sha256"] for entry in dataset.episodes}:
        raise ValueError("Annotations refer to an episode outside dev")
    limits = Limits.from_mapping(json.loads(args.limits.read_text()))
    warm_projector(limits)
    result = dict(**MODEL_CONTRACT, task=dataset.task, partition="dev", data_scope="recorded_observations_only",
                  split_sha256=split_hash, reviewed_events_sha256=sha256_file(args.events),
                  limits_sha256=sha256_file(args.limits), horizon=HORIZON, execute=EXECUTE,
                  max_observation_age_ms=MAX_PLAN_AGE_NS / 1e6, simulated_frame_age_ms=args.frame_age_ms,
                  grpc="loopback", commands_published=0, motion_rad_per_command=MOTION_RAD, models={})
    selected_bar = args.bar_run
    for label, depth in (("bar", None), ("L8", 8), ("L16", 16), ("L24", 24)):
        if args.exit not in ("all", label):
            continue
        args.policy, args.stage, args.depth = ("tree", "joint", depth) if depth else ("bar", None, None)
        args.bar_run = (args.tree_bar_run or selected_bar) if depth else selected_bar
        policy = ReplayPolicy(args, split)
        if depth and args.grip_fit is not None:
            fit = json.loads((args.grip_fit / "fit.json").read_text())
            verify_contract(fit, GRIP_SCHEMA)
            if not fit["reload_verified"] or (fit["task"], fit["split"], fit["parent"]) != (dataset.task, split_hash, policy.digest):
                raise ValueError("Grip fit must use the same selected 7D Tree and split")
            hooks = install_observer(policy, args.grip_fit / "best.pt", fit["best"])
        else:
            hooks = []
        try:
            result["models"][label] = run_rpc(args, policy, dataset, reviewed["episodes"],
                                               reviewed.get("hold_intervals", {}), limits)
        finally:
            for hook in hooks:
                hook.remove()
            del policy
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
    bank_hashes = {row["evaluation_bank_sha256"] for row in result["models"].values()}
    if len(bank_hashes) != 1:
        raise ValueError("Model comparisons require an identical dev observation bank")
    result["evaluation_bank_sha256"] = bank_hashes.pop()
    write_new_json(args.out, result)


if __name__ == "__main__":
    main()
