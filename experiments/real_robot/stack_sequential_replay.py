"""Stack Cans dev replay with recorded RGB and feedback from projected R8 commands."""

import argparse
from collections import Counter
import json
from pathlib import Path
from time import monotonic_ns
from types import SimpleNamespace
from uuid import uuid4

import grpc
import h5py
import numpy as np

from .data import Windows, observation_stamps_ns, sha256_file, write_new_json
from .observe import Observation
from .piper_control import Controller, Limits
from .piper_execution_optimizer import optimized_prefix
from .piper_robot import check_policy_info
from .piper_rpc import PolicyClient, read_token
from .piper_trajectory import MotionRejected
from .protocol import EXECUTE, HORIZON
from .stack_policy import check_descriptor


PROFILE = Path(__file__).with_name("piper_dry_run_limits.json")
DEADLINE_NS = 500_000_000
FRAME_AGE_NS = 40_000_000


def replay_episode(client, dataset, episode_index, measured, limits, velocities, *, sequential, checkpoint):
    entry = dataset.episodes[episode_index]
    first_index = dataset.bounds[episode_index - 1] if episode_index else 0
    controller = Controller(
        limits=limits, session_id=uuid4().hex, checkpoint_id=checkpoint, grip_mode="open_probability",
        task=dataset.task, max_plan_age_ns=DEADLINE_NS, max_tick_lateness_ns=15_000_000,
        io=lambda: (right, speed), timing="projected", continue_after_rejection=not sequential,
    )
    carried = None
    rows = []
    for offset, start in enumerate(range(0, entry["rows"] - HORIZON + 1, EXECUTE)):
        sample = dataset[first_index + offset]
        if sample["start"] != start:
            raise ValueError("Replay stride mismatch")
        state = sample["state"].astype(np.float32, copy=True)
        right = carried if carried is not None else state.astype(np.float64)
        speed = np.zeros(6) if sequential else velocities[start]
        state[:] = right
        difference = right - measured[start]
        row = dict(frame=start, right_input=right.tolist(), right_velocity=speed.tolist(),
                   expert_joint_delta_max_rad=float(np.abs(difference[:6]).max()),
                   expert_gripper_delta_m=float(difference[6]))
        rows.append(row)
        started = monotonic_ns()
        observation = Observation(controller.session_id, offset, dataset.task, started - FRAME_AGE_NS, sample["cameras"],
                                  sample["images"], state, observation_stamps_ns(sample["timestamps"]))
        try:
            # Allow the offline call to complete even if the plan is already stale.
            # Controller.run still measures age against the original 500 ms deadline.
            plan, inference_ms = client.predict(observation, timeout=10.)
            row.update(rpc_ms=(monotonic_ns() - started) / 1e6, inference_ms=inference_ms)
            prefix = controller.run(observation, plan)
        except grpc.RpcError as exc:
            row.update(result=f"rpc_{exc.code().name.lower()}", detail=exc.details())
            if sequential:
                break
            continue
        except MotionRejected as exc:
            row.update(result=exc.reason, detail=str(exc))
            if sequential:
                break
            continue
        except ValueError as exc:
            if "Observation expired on the robot clock" not in str(exc):
                raise
            row.update(result="deadline", detail=str(exc))
            if sequential:
                break
            # Controller stops on expiry. Stop this episode in either mode.
            break
        if prefix.shape != (EXECUTE, 7):
            raise ValueError("Unexpected prefix shape")
        if sequential:
            carried = prefix[-1].copy()
        row.update(result="accepted", projected_prefix=prefix.tolist(),
                   budget_margin_ms=controller.last_budget_ns / 1e6)
    return rows


def stats(rows):
    index = next((i for i, row in enumerate(rows) if row["result"] != "accepted"), len(rows))
    first_rejection = rows[index] if index < len(rows) else None
    latency = [row["rpc_ms"] for row in rows if "rpc_ms" in row]
    return dict(checked=len(rows), consecutive_prefixes=index, accepted_commands_before_abort=EXECUTE * index,
                results=dict(Counter(row["result"] for row in rows)),
                first_rejection={key: first_rejection[key] for key in ("frame", "result", "detail")}
                if first_rejection else None,
                max_joint_difference_rad=max((row["expert_joint_delta_max_rad"] for row in rows), default=0.),
                max_gripper_difference_m=max((abs(row["expert_gripper_delta_m"]) for row in rows), default=0.),
                rpc_ms_p50_p95=np.percentile(latency, [50, 95]).tolist() if latency else None)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", required=True, type=Path)
    parser.add_argument("--split", required=True, type=Path)
    parser.add_argument("--token-file", required=True, type=Path)
    parser.add_argument("--port", type=int, default=50073)
    parser.add_argument("--out", required=True, type=Path)
    parser.add_argument("--candidate", type=Path, required=True, help="Pinned 7D candidate manifest")
    args = parser.parse_args()
    contract = json.loads(args.candidate.read_text())
    split_hash = sha256_file(args.split)
    if split_hash != contract.get("split_sha256"):
        raise ValueError("Expected the candidate's frozen split")
    name, checkpoint = contract["candidate"], contract["candidate_sha256"]
    split = json.loads(args.split.read_text())
    task = split["task"]
    depth = check_descriptor(contract, task=task, name=name, checkpoint=checkpoint)
    dataset = Windows(args.root, split, "dev", stride=EXECUTE)
    limits = Limits.from_mapping(json.loads(PROFILE.read_text()))
    neutral = (limits.lower + limits.upper) / 2
    optimized_prefix(np.tile(neutral, (EXECUTE, 1)), neutral, np.zeros(6), limits, end_at_rest=True)
    args.out.mkdir(parents=True, exist_ok=False)
    client = PolicyClient(args.port, read_token(args.token_file))
    episodes = {}
    try:
        check_policy_info(client.info(10.), SimpleNamespace(
            task=task, policy="tree", stage="joint", candidate=name, depth=depth, timing="projected",
            checkpoint=checkpoint, execute=False,
        ))
        sample = dataset[0]
        start = monotonic_ns()
        observation = Observation(uuid4().hex, 0, task, start, sample["cameras"], sample["images"], sample["state"],
                                  observation_stamps_ns(sample["timestamps"]))
        _, inference_ms = client.predict(observation, timeout=10.)
        warmup = dict(rpc_ms=(monotonic_ns() - start) / 1e6, inference_ms=inference_ms)
        for episode_index, entry in enumerate(dataset.episodes):
            with h5py.File(args.root / entry["file"], "r") as stream:
                measured = np.asarray(stream["observations/qpos"][:, 7:], dtype=np.float64)
                intervals = np.diff(stream["timestamps"][:, 5])
            if not np.isfinite(intervals).all() or np.any(intervals <= 0):
                raise ValueError(f"Invalid right-arm feedback timestamps: {entry['file']}")
            velocities = np.vstack((np.zeros(6), np.diff(measured[:, :6], axis=0) / intervals[:, None]))
            comparisons = {}
            for feedback_mode, sequential in (("sequential", True), ("recorded_feedback", False)):
                rows = replay_episode(client, dataset, episode_index, measured, limits, velocities, sequential=sequential, checkpoint=checkpoint)
                write_new_json(args.out / f"{Path(entry['file']).stem}.{feedback_mode}.json", rows)
                comparisons[feedback_mode] = stats(rows)
            episodes[entry["file"]] = dict(sha256=entry["sha256"], **comparisons)
            print(entry["file"], json.dumps(comparisons), flush=True)
    finally:
        client.close()
    write_new_json(args.out / "summary.json", dict(
        candidate=name, checkpoint=checkpoint, split_sha256=split_hash, limits_sha256=sha256_file(PROFILE),
        controller_sha256=sha256_file(Path(__file__).with_name("piper_control.py")),
        optimizer_sha256=sha256_file(Path(__file__).with_name("piper_execution_optimizer.py")),
        replay_sha256=sha256_file(__file__), simulated_frame_age_ms=FRAME_AGE_NS / 1e6, deadline_ms=DEADLINE_NS / 1e6,
        recorded_images=True, simulated_right_feedback=True, commands_published=0, rpc_warmup=warmup, episodes=episodes,
    ))


if __name__ == "__main__":
    main()
