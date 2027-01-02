"""Audit fixed delta artifacts with loopback V3 and no physical publisher."""
from argparse import ArgumentParser
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
import json
from pathlib import Path
import secrets
from time import monotonic_ns
from types import SimpleNamespace

import grpc
import numpy as np
import torch

from .data import observation_stamps_ns, sha256_file, write_new_json
from .grip_refit_cache import DEPTHS
from .observe import Observation, validate_plan
from .offline import ReplayPolicy, grip_changes
from .piper_control import Controller, Limits, TICK_NS, check_plan_bounds, tree_gripper_goals, warm_projector
from .piper_continuous_audit import project_handoff
from .piper_robot import check_policy_info
from .piper_rpc import OPTIONS, PolicyClient, PolicyService, rpc
from .piper_trajectory import MotionRejected
from .protocol import EXECUTE
from .stack_cans_retime import RetimedEpisode
from .stack_delta_policy import DeltaObserver
from .stack_policy import STAGE, install_candidate


def observations(data, sample, q, sid, ordinal):
    return Observation(sid, ordinal, data.task, monotonic_ns()-40_000_000,
                       sample["cameras"], sample["images"], np.asarray(q, dtype=np.float32),
                       observation_stamps_ns(sample["recorded_timestamps"]))


def controller(q, policy, sid, limits):
    return Controller(limits=limits, session_id=sid, checkpoint_id=policy.digest,
                      grip_mode=policy.grip_mode, task="stack_cans", max_plan_age_ns=500_000_000,
                      max_tick_lateness_ns=15_000_000, io=q, timing="projected")


def paired(client, data, limits, policy, record):
    indices = set(np.linspace(0, len(data)-1, 32).astype(int).tolist())
    for event in record["events"].values():
        i = event["tick"]//EXECUTE
        indices.update(n for n in (i-1,i,i+1) if 0 <= n < len(data))
    rows = []
    for i in sorted(indices):
        sample = data[i]
        q = sample["state"].astype(float)
        sid = str(i)
        guard = controller(lambda: (q, np.zeros(6)), policy, sid, limits)
        obs = observations(data, sample, q, sid, i)
        plan, latency = client.predict(obs, timeout=10.)
        target = sample["target"][:EXECUTE,:6]
        desired, request = target[-1]-q[:6], plan.joints_rad[EXECUTE-1]-q[:6]
        row = dict(index=i, latency_ms=latency, moving=bool(np.abs(desired).max()>=.001),
                   desired=float(np.abs(desired).max()), requested=float(np.abs(request).max()),
                   raw_aligned=bool(desired @ request > 0),
                   hold_mae=float(np.abs(target-q[:6]).mean()), raw_mae=float(np.abs(plan.joints_rad[:EXECUTE]-target).mean()))
        try:
            commands = guard.run(obs, plan)[:,:6]
            applied = commands[-1]-q[:6]
            row.update(result="accepted", applied=float(np.abs(applied).max()),
                       projected_mae=float(np.abs(commands-target).mean()),
                       aligned=bool(desired @ applied > 0))
        except (ValueError, MotionRejected) as error:
            row["result"] = getattr(error, "reason", str(error))
        rows.append(row)
    return rows


@torch.inference_mode()
def grasp(policy, cached, record, depth):
    j = DEPTHS.index(depth)
    parts = []
    for ids in torch.arange(len(cached["starts"])).split(128):
        tensors = [cached[k][ids,j].to(policy.policy.device) for k in ("x","arm_prior","prior")]
        q = cached["state"][ids].to(policy.policy.device)
        parts.append(policy.head(tensors[0], q, *tensors[1:])[1].sigmoid().cpu().numpy())
    forecast = np.concatenate(parts)[:,:EXECUTE].reshape(-1)
    events = {k:v["tick"] for k,v in record["events"].items()}
    detected = grip_changes(forecast, "open_probability")
    matches = {}
    for name,t in events.items():
        kind = "close" if name == "close" else "open"
        delays = [f-t for f,d in detected if d == kind and abs(f-t) <= 8]
        matches[name] = min(delays, key=abs) if delays else None
    close, release = events["close"],events["release"]
    premature = any(close+8 <= f < release-8 and d=="open" for f,d in detected)
    return dict(matched=matches, premature=premature, all_events=all(v is not None for v in matches.values()) and not premature,
                 hold=float(np.mean(forecast[close+8:release-8]<.5)))


def sequence(client, data, limits, policy, record, *, handoff=False):
    q = data.teacher.states[0].copy()
    velocity = np.zeros(6)
    sid = f'continuing-{record["file"]}'
    guard = controller(lambda: (q, np.zeros(6)), policy, sid, limits)
    index, stalled = 0, 0
    events = {k:v["tick"] for k,v in record["events"].items()}
    trace = []
    reason = "cycle_budget"
    sample = None
    for cycle in range(480):
        if sample is None or sample["start"] != index*EXECUTE:
            sample = data[index]
        obs = observations(data, sample, q, sid, cycle)
        timing = {}
        try:
            plan, _ = client.predict(obs, timeout=10.)
            if handoff:
                grip = validate_plan(obs, plan, policy.digest, policy.grip_mode)
                check_plan_bounds(plan, grip, limits)
                goals = tree_gripper_goals(grip[:EXECUTE], q[6], limits)
                reference = np.column_stack((plan.joints_rad[:EXECUTE], goals))
                deadline = obs.received_ns + 500_000_000
                began = monotonic_ns()
                projected = project_handoff(reference, q, velocity, limits, deadline-began-45_000_000,
                                            maximum_braking_ticks=2)
                timing = dict(projector_ms=(monotonic_ns()-began)/1e6, tail_ticks=len(projected.braking))
                if monotonic_ns() + (EXECUTE+len(projected.braking))*TICK_NS > deadline:
                    raise MotionRejected("deadline", "No time to finish verified offline braking")
                commands, velocity = projected.prefix, projected.end_velocity
            else:
                commands = guard.run(obs, plan)
        except (ValueError, MotionRejected, grpc.RpcError) as error:
            reason = getattr(error, "reason", str(error))
            break
        q = commands[-1].copy()
        next_state = data.teacher.states[(index+1)*EXECUTE]
        within = np.abs(q[:6]-next_state[:6]).max() <= .03
        trace.append(dict(cycle=cycle, teacher_tick=index*EXECUTE, rgb_frame=sample["rgb_frame"],
                          width_mm=float(q[6]*1000), width_min_mm=float(commands[:,6].min()*1000),
                          width_max_mm=float(commands[:,6].max()*1000), reached_next=bool(within),
                          velocity_rad_s=float(np.abs(velocity).max()), **timing))
        if within:
            index += 1
            stalled = 0
            if index == len(data):
                reason = "reached_teacher_tail"
                break
        else:
            stalled += 1
            if stalled >= 40:
                reason = "frame_progress_stalled"
                break
    return dict(teacher_tick=index*EXECUTE, total_ticks=len(data.teacher.intent), cycles=len(trace), result=reason,
                events={k:index*EXECUTE>=t for k,t in events.items()}, trace=trace)


def main():
    parser = ArgumentParser(description=__doc__)
    for name in ("root", "bank", "features", "split", "base", "bar-run", "tree-run", "profile", "out"):
        parser.add_argument("--"+name, type=Path, required=True)
    artifact = parser.add_mutually_exclusive_group(required=True)
    artifact.add_argument("--checkpoint", type=Path)
    artifact.add_argument("--released-artifacts", type=Path)
    parser.add_argument("--sequential", action="store_true")
    parser.add_argument("--handoff", action="store_true")
    parser.add_argument("--depth", type=int, choices=DEPTHS, action="append")
    parser.add_argument("--device", default="cuda:0")
    args = parser.parse_args()
    manifest = json.loads((args.bank/"manifest.json").read_text())
    if manifest["profile_sha256"] != sha256_file(args.profile) or manifest["source"]["split_sha256"] != sha256_file(args.split):
        raise ValueError("Audit profile or split differs from teacher generation")
    limits = Limits.from_mapping(json.loads(args.profile.read_text()))
    warm_projector(limits)
    split = json.loads(args.split.read_text())
    features = json.loads((args.features/"manifest.json").read_text())
    relevant = [r for r in manifest["episodes"] if (r["partition"],r["status"])==("dev","verified")]
    dev = {r["file"]: RetimedEpisode(args.root/r["file"], args.bank, r) for r in relevant}
    args.policy, args.stage = "tree", "joint"
    if (args.released_artifacts or args.handoff) and not args.sequential:
        parser.error("Released and hand-off comparisons use sequential replay")
    report = dict(split=manifest["source"]["split_sha256"], profile=manifest["profile_sha256"],
                  commands_published=0, handoff=args.handoff, modes={}, loopback_smoke={})
    for depth in args.depth or DEPTHS:
        args.depth = depth
        parent = ReplayPolicy(args, split)
        if args.released_artifacts:
            name = f"L{depth}-right7"
            path = args.released_artifacts / f"{name}.json"
            digest = json.loads(path.read_text())["candidate_sha256"]
            install_candidate(parent, name, path.with_suffix(".safetensors"), digest)
            predictor, stage = parent, STAGE
        else:
            name = None
            digest = sha256_file(args.checkpoint)
            report["head"] = digest
            predictor, stage = DeltaObserver(parent, depth, args.checkpoint, digest), "joint"
        token = secrets.token_urlsafe(40)
        server = grpc.server(ThreadPoolExecutor(max_workers=1), options=OPTIONS)
        rpc.add_PolicyServicer_to_server(
            PolicyService(predictor, task="stack_cans", policy="tree", stage=stage, depth=depth, token=token), server)
        port = server.add_insecure_port("127.0.0.1:0")
        if not port:
            raise RuntimeError("Could not bind audit loopback")
        server.start()
        client = PolicyClient(port, token)
        try:
            info = client.info(30.)
            config = dict(task="stack_cans", policy="tree", checkpoint=digest, stage="joint", depth=depth,
                          timing="projected", candidate=name)
            check_policy_info(info, SimpleNamespace(**config, execute=False))
            if name is None:
                try:
                    check_policy_info(info, SimpleNamespace(**config, execute=True))
                except ValueError:
                    pass
                else:
                    raise AssertionError("Delta observe checkpoint wrongly authorized for execution")
            output = {}
            for r in relevant:
                file = r["file"]
                data = dev[file]
                sample = data[0]
                obs = observations(data,sample,sample["state"],"rpc-equality",0)
                direct = predictor(obs)
                wire,_ = client.predict(obs, timeout=30.)
                np.testing.assert_array_equal(wire.joints_rad,direct.joints_rad)
                np.testing.assert_array_equal(wire.open_probability,direct.open_probability)
                if args.sequential:
                    output[file] = sequence(client,data,limits,predictor,r,handoff=args.handoff)
                else:
                    cache_path = args.features/(Path(file).stem+".pt")
                    if sha256_file(cache_path) != features["episodes"][file]["file_hash"]:
                        raise ValueError("Wrong audit cache")
                    cached = torch.load(cache_path,map_location="cpu",weights_only=True)
                    output[file] = dict(windows=paired(client,data,limits,predictor,r),
                                         grip=grasp(predictor,cached,r,depth))
                print(depth, file, "sequence" if args.sequential else "paired", flush=True)
            report["loopback_smoke"][depth]=dict(direct_equals_wire=True, stage=info.stage,
                execute_rejected=True if name is None else None, checkpoint=digest)
            report["modes"][depth]=output
            args.out.parent.mkdir(parents=True,exist_ok=True)
            part = args.out.with_name(f"{args.out.stem}_L{depth}.json")
            write_new_json(part, report)
        finally:
            client.close()
            server.stop(0).wait()
            if name is None:
                predictor.close()
    write_new_json(args.out, report)


if __name__ == "__main__":
    main()
