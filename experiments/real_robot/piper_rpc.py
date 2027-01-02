"""Loopback V3 policy RPC. The service only predicts and never sees robot devices."""

from argparse import ArgumentParser
from concurrent.futures import ThreadPoolExecutor
from hmac import compare_digest
import json
from pathlib import Path
import re
import threading
from time import monotonic_ns

import grpc
import numpy as np
import piper_v3_pb2 as pb
import piper_v3_pb2_grpc as rpc

from .observe import Observation, Plan, validate_observation, validate_plan
from .protocol import (EXECUTE, FREQUENCY_HZ, HORIZON, IMAGE_SHAPE, MODEL_CAMERAS,
                       PROPRIO_DIM, SCHEMA_VERSION, TASKS)


OPTIONS = (("grpc.max_receive_message_length", 3 * 1024 * 1024),
           ("grpc.max_send_message_length", 3 * 1024 * 1024))


def read_token(path):
    token = path.read_text(encoding="ascii").strip()
    if not re.fullmatch(r"[A-Za-z0-9_-]{32,128}", token):
        raise ValueError("Use a dedicated PiPER token of 32–128 URL-safe characters")
    return token


def encode_observation(obs):
    validate_observation(obs)
    if len(obs.source_stamps_ns) != len(MODEL_CAMERAS) + 1 or min(obs.source_stamps_ns) <= 0:
        raise ValueError("PiPER V3 requires timestamps from both cameras and the right joint state")
    height, width, _ = IMAGE_SHAPE
    images = [pb.Image(name=name, height=height, width=width, rgb8=pixels.tobytes(), source_stamp_ns=stamp)
              for name, pixels, stamp in zip(obs.cameras, obs.images, obs.source_stamps_ns[:2], strict=True)]
    return pb.Observation(schema_version=SCHEMA_VERSION, session_id=obs.session_id,
                          observation_id=obs.observation_id, task=obs.task, cameras=images,
                          state=obs.state.tolist(), right_joint_stamp_ns=obs.source_stamps_ns[-1])


def decode_observation(msg):
    height, width, _ = IMAGE_SHAPE
    names = tuple(image.name for image in msg.cameras)
    stamps = tuple(image.source_stamp_ns for image in msg.cameras) + (msg.right_joint_stamp_ns,)
    if (msg.schema_version != SCHEMA_VERSION or names != MODEL_CAMERAS
            or min(stamps) <= 0 or len(msg.state) != PROPRIO_DIM
            or any((im.height, im.width, len(im.rgb8)) != (height, width, height * width * 3)
                   for im in msg.cameras)):
        raise ValueError("Incompatible V3 RGB observation, right-arm state or source stamps")
    images = np.stack([np.frombuffer(image.rgb8, dtype=np.uint8).reshape(IMAGE_SHAPE) for image in msg.cameras])
    result = Observation(msg.session_id, msg.observation_id, msg.task, monotonic_ns(), names, images,
                         np.asarray(msg.state, dtype=np.float32), stamps)
    validate_observation(result)
    return result


def encode_plan(plan, elapsed_us):
    return pb.Plan(schema_version=plan.schema_version, session_id=plan.session_id,
                   observation_id=plan.observation_id, task=plan.task, checkpoint_id=plan.checkpoint_id,
                   plan_id=plan.plan_id, horizon=plan.horizon, execute=plan.execute, frequency_hz=plan.frequency_hz,
                   side=plan.side, joint_order=plan.joint_order, units=plan.units, position_mode=plan.position_mode,
                   grip_mode=plan.grip_mode, joints_rad=plan.joints_rad.reshape(-1).tolist(),
                   grip_width_m=[] if plan.grip_width_m is None else plan.grip_width_m.tolist(),
                   open_probability=[] if plan.open_probability is None else plan.open_probability.tolist(),
                   inference_us=elapsed_us)


def decode_plan(msg):
    if len(msg.joints_rad) != HORIZON * 6:
        raise ValueError("Expected 20 × 6 joint targets in the V3 plan")
    return Plan(msg.session_id, msg.observation_id, msg.task, msg.checkpoint_id, msg.plan_id,
                np.asarray(msg.joints_rad).reshape(HORIZON, 6),
                np.asarray(msg.open_probability) if msg.open_probability else None,
                schema_version=msg.schema_version, horizon=msg.horizon, execute=msg.execute,
                frequency_hz=msg.frequency_hz, side=msg.side, joint_order=tuple(msg.joint_order),
                units=msg.units, position_mode=msg.position_mode, grip_mode=msg.grip_mode,
                grip_width_m=np.asarray(msg.grip_width_m) if msg.grip_width_m else None)


class PolicyService(rpc.PolicyServicer):
    def __init__(self, predictor, *, task, policy, stage, depth, token):
        self.predictor, self.token = predictor, token
        self.lock = threading.Lock()
        if predictor.manifest.get("observe_only"):
            stage = "joint_observe"
        self.info = pb.Info(schema_version=SCHEMA_VERSION, task=task, policy=policy,
                            checkpoint_id=predictor.digest, stage=stage or "", depth=depth or 0,
                            grip_mode=predictor.grip_mode, horizon=HORIZON, execute=EXECUTE,
                            frequency_hz=FREQUENCY_HZ, cameras=MODEL_CAMERAS, proprio_dim=PROPRIO_DIM,
                            provenance_json=json.dumps(predictor.manifest, allow_nan=False))

    def authorize(self, context):
        provided = dict(context.invocation_metadata()).get("authorization", "")
        if not compare_digest(provided, "Bearer " + self.token):
            context.abort(grpc.StatusCode.UNAUTHENTICATED, "Invalid V3 token")

    def GetInfo(self, request, context):
        self.authorize(context)
        return self.info

    def Predict(self, request, context):
        self.authorize(context)
        if not self.lock.acquire(blocking=False):
            context.abort(grpc.StatusCode.RESOURCE_EXHAUSTED, "Policy already predicting")
        try:
            obs = decode_observation(request)
            if obs.task != self.info.task:
                raise ValueError("Observation task differs from the loaded checkpoint")
            started = monotonic_ns()
            plan = self.predictor(obs)
            elapsed = (monotonic_ns() - started) // 1000
            validate_plan(obs, plan, self.info.checkpoint_id, self.info.grip_mode)
            return encode_plan(plan, elapsed)
        except ValueError as exc:
            context.abort(grpc.StatusCode.FAILED_PRECONDITION, str(exc))
        finally:
            self.lock.release()


class PolicyClient:
    def __init__(self, port, token):
        self.channel = grpc.insecure_channel(f"127.0.0.1:{port}",
                                             options=(*OPTIONS, ("grpc.enable_http_proxy", 0)))
        self.stub = rpc.PolicyStub(self.channel)
        self.metadata = (("authorization", "Bearer " + token),)

    def info(self, timeout):
        return self.stub.GetInfo(pb.Empty(), timeout=timeout, metadata=self.metadata)

    def predict(self, obs, timeout):
        reply = self.stub.Predict(encode_observation(obs), timeout=timeout, metadata=self.metadata)
        return decode_plan(reply), reply.inference_us / 1000

    def close(self):
        self.channel.close()


def warm_candidate(predictor, task):
    """Initialize the loaded candidate on a disposable observation before serving RPC."""
    started = monotonic_ns()
    obs = Observation("server-warmup", 0, task, started, MODEL_CAMERAS,
                      np.zeros((len(MODEL_CAMERAS), *IMAGE_SHAPE), dtype=np.uint8),
                      np.asarray(predictor.bar_config["state_center"], dtype=np.float32),
                      (started,) * (len(MODEL_CAMERAS) + 1))
    validate_observation(obs)
    plan = predictor(obs)
    validate_plan(obs, plan, predictor.digest, predictor.grip_mode)
    return (monotonic_ns() - started) / 1e6


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--port", type=int, default=50073)
    parser.add_argument("--token-file", type=Path, required=True)
    parser.add_argument("--task", choices=TASKS, required=True)
    parser.add_argument("--policy", choices=("bar", "tree", "hold"), required=True)
    parser.add_argument("--split", type=Path)
    parser.add_argument("--base", type=Path)
    parser.add_argument("--bar-run", type=Path)
    parser.add_argument("--codec-run", type=Path)
    parser.add_argument("--tree-run", type=Path)
    from .stack_policy import SOURCES
    parser.add_argument("--candidate", choices=SOURCES)
    parser.add_argument("--artifact", type=Path)
    parser.add_argument("--artifact-sha256")
    parser.add_argument("--delta-observe", type=Path)
    parser.add_argument("--delta-sha256")
    parser.add_argument("--stage", choices=("final_only", "joint"))
    parser.add_argument("--depth", type=int, choices=(8, 16, 24))
    parser.add_argument("--device", default="cuda:0")
    args = parser.parse_args()
    if args.candidate or args.artifact or args.artifact_sha256:
        if (not all((args.candidate, args.artifact, args.artifact_sha256))
                or args.policy != "tree" or args.stage != "joint"):
            parser.error("A pinned 7D candidate requires a joint Tree artifact")
    if args.delta_observe or args.delta_sha256:
        if (not all((args.delta_observe, args.delta_sha256)) or args.candidate
                or args.policy != "tree" or args.stage != "joint" or args.task != "stack_cans"):
            parser.error("Delta observe requires a separate pinned Stack Cans joint Tree artifact")
    if not 1 <= args.port <= 65535 or (args.policy != "hold" and args.split is None):
        parser.error("Supply a valid port and the frozen split for a trained policy")
    if args.policy == "tree" and (not args.stage or not args.depth or (args.stage == "final_only" and args.depth != 24)):
        parser.error("Choose the trained Tree stage and an available exit")
    if args.policy != "tree" and (args.stage or args.depth):
        parser.error("Only Tree has a stage and an exit depth")
    token = read_token(args.token_file)
    from .offline import ReplayPolicy

    split = json.loads(args.split.read_text()) if args.split else {"task": args.task}
    if split["task"] != args.task:
        parser.error("The frozen split belongs to a different task")
    predictor = ReplayPolicy(args, split)
    if args.candidate:
        from .stack_policy import install_candidate, STAGE
        install_candidate(predictor, args.candidate, args.artifact, args.artifact_sha256)
        args.stage = STAGE
    if args.delta_observe:
        from .stack_delta_policy import DeltaObserver
        predictor = DeltaObserver(predictor, args.depth, args.delta_observe, args.delta_sha256)
    with ThreadPoolExecutor(max_workers=2) as workers:
        if args.candidate or args.delta_observe:
            elapsed_ms = workers.submit(warm_candidate, predictor, args.task).result()
            print(json.dumps(dict(event="candidate_warmed", warmup_ms=elapsed_ms,
                                  checkpoint=predictor.digest)), flush=True)
        server = grpc.server(workers, options=OPTIONS, maximum_concurrent_rpcs=2)
        rpc.add_PolicyServicer_to_server(PolicyService(predictor, task=args.task, policy=args.policy,
                                                      stage=args.stage, depth=args.depth, token=token), server)
        if not server.add_insecure_port(f"127.0.0.1:{args.port}"):
            raise RuntimeError("Cannot bind loopback policy port")
        server.start()
        print(f"V3 policy {args.policy} {predictor.digest} ready on 127.0.0.1:{args.port}", flush=True)
        try:
            server.wait_for_termination()
        finally:
            server.stop(0).wait()


if __name__ == "__main__":
    main()
