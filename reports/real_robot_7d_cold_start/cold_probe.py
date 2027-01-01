"""Exercise fresh production client processes against an isolated real gRPC fixture."""
import argparse
from concurrent.futures import ThreadPoolExecutor
from hashlib import sha256
from importlib.metadata import version
import json
import os
from pathlib import Path
import platform
import runpy
import secrets
import subprocess
import sys
import tempfile
import threading
from time import monotonic_ns, sleep, time_ns
from types import SimpleNamespace

import numpy as np


ROOT = Path(__file__).resolve().parents[2]
MODEL = "L8-right7"
CHECKPOINT = "2" * 64
TASK = "stack_cans"
CYCLES = 2
FRAME_PERIOD_S = 1 / 30
FRAME_AGE_MS = 40
MODEL_DELAY_MS = 58
JOINT_POSITION = [0.1, 0.2, -0.3, 0.1, 0.2, -0.1, 0.03]


def fixture_frames(shape):
    rows, columns = np.indices(shape[:2], dtype=np.int32)
    base = np.stack(((rows * 3) % 256, (columns * 2) % 256, (rows + columns) % 256), axis=-1)
    return np.stack((base, base[::-1])).astype(np.uint8)


def install_ros_fixture(source):
    sys.path.insert(0, str(source))
    from experiments.real_robot.protocol import IMAGE_SHAPE

    cameras = ("/head_camera/color/image_raw", "/fr_camera/color/image_raw")
    right_joint_topic = "/fr/joint_states"
    ros_joints = tuple(f"joint{i}" for i in range(1, 7)) + ("gripper",)
    images = [image.tobytes() for image in fixture_frames(IMAGE_SHAPE)]
    subscriptions = {}
    stop = threading.Event()

    def subscribe(message_type, topic, callback, qos):
        if topic not in (*cameras, right_joint_topic):
            raise AssertionError(f"Unexpected control or left-arm subscription: {topic}")
        subscriptions[topic] = callback

    def forbid(*args, **kwargs):
        raise AssertionError("The observe fixture must never create a command publisher or a service client")

    def spin(node):
        height, width, channels = IMAGE_SHAPE
        while not stop.is_set():
            seconds, nanoseconds = divmod(time_ns() - FRAME_AGE_MS * 1_000_000, 1_000_000_000)
            header = SimpleNamespace(stamp=SimpleNamespace(sec=seconds, nanosec=nanoseconds))
            for topic, data in zip(cameras, images, strict=True):
                subscriptions[topic](SimpleNamespace(header=header, height=height, width=width,
                                                     encoding="rgb8", step=width * channels, data=data))
            feedback = SimpleNamespace(header=header, name=ros_joints, position=JOINT_POSITION, velocity=[0.] * 7)
            subscriptions[right_joint_topic](feedback)
            stop.wait(FRAME_PERIOD_S)

    node = SimpleNamespace(create_subscription=subscribe,
                           get_clock=lambda: SimpleNamespace(now=lambda: SimpleNamespace(nanoseconds=time_ns())),
                           destroy_node=lambda: None, create_publisher=forbid, create_client=forbid)
    modules = {
        "rclpy": SimpleNamespace(init=lambda **options: None, create_node=lambda name, **options: node,
                                  spin=spin, try_shutdown=stop.set, ok=lambda: not stop.is_set()),
        "rclpy.qos": SimpleNamespace(qos_profile_sensor_data=object()),
        "rclpy.signals": SimpleNamespace(SignalHandlerOptions=SimpleNamespace(NO=0)),
        "sensor_msgs": SimpleNamespace(),
        "sensor_msgs.msg": SimpleNamespace(Image=object(), JointState=object()),
    }
    sys.modules.update(modules)


def run_client(args, source):
    install_ros_fixture(source)
    sys.argv = ["experiments.real_robot.piper_robot", *args]
    runpy.run_module("experiments.real_robot.piper_robot", run_name="__main__")


def fixture_server():
    import grpc
    from experiments.real_robot.observe import Plan
    from experiments.real_robot.piper_rpc import OPTIONS, PolicyService, rpc
    from experiments.real_robot.protocol import HORIZON, IMAGE_SHAPE
    from experiments.real_robot.stack_policy import STAGE
    from experiments.real_robot.protocol import PROPRIO_DIM, SCHEMA_VERSION

    images = fixture_frames(IMAGE_SHAPE)

    class Fixture:
        digest = CHECKPOINT
        manifest = dict(candidate=MODEL, candidate_sha256=digest, task=TASK, contract=STAGE,
                        schema_version=SCHEMA_VERSION, proprio_dim=PROPRIO_DIM, model_schema="cobot_magic_right7_v3", timing="projected",
                        depth=8, tree_weights_sha256="1"*64, split_sha256="3"*64,
                        source_head_sha256="4"*64, fixture="synthetic")
        grip_mode = "open_probability"

        def __call__(self, obs):
            if not np.array_equal(obs.images, images):
                raise ValueError("Unexpected camera bytes")
            if (len(obs.source_stamps_ns) != 3
                    or not np.allclose(obs.state, JOINT_POSITION, rtol=0, atol=1e-7)):
                raise ValueError("Unexpected joint feedback")
            sleep(MODEL_DELAY_MS / 1000)
            arm = np.broadcast_to(obs.state[:6].astype(float), (HORIZON, 6)).copy()
            arm[:, 0] += 0.02
            return Plan(obs.session_id, obs.observation_id, TASK, self.digest, obs.observation_id,
                        arm, np.full(HORIZON, 0.5))

    token = secrets.token_urlsafe(32)
    server = grpc.server(ThreadPoolExecutor(max_workers=2), options=OPTIONS)
    rpc.add_PolicyServicer_to_server(PolicyService(Fixture(), task=TASK, policy="tree", stage=STAGE,
                                                  depth=8, token=token), server)
    port = server.add_insecure_port("127.0.0.1:0")
    server.start()
    return server, token, port, Fixture.digest


def round_ms(value):
    return round(value, 3) if value is not None else None


def inspect_run(trial_root, process, elapsed_ms, index):
    from experiments.real_robot.protocol import EXECUTE, FREQUENCY_HZ, MODEL_CAMERAS, PROPRIO_DIM, SCHEMA_VERSION

    runs = list(trial_root.glob(f"observe-{MODEL}-*"))
    data = dict(run=index, returncode=process.returncode, process_ms=round_ms(elapsed_ms), valid=False)
    if len(runs) != 1 or not (runs[0] / "events.jsonl").exists() or not (runs[0] / "stop.json").exists():
        return dict(data, output=process.stdout, stderr=process.stderr)
    trial = runs[0]
    events = [json.loads(line) for line in (trial / "events.jsonl").read_text().splitlines()]
    stop = json.loads((trial / "stop.json").read_text())
    metadata = json.loads((trial / "trial.json").read_text())["metadata"]["protocol"]
    predictions = [event for event in events if event["kind"] == "prediction"]
    outputs = [event for event in events if event["kind"] in ("dry_run_validated", "dry_run_rejected")]
    ready = [event for event in events if event["kind"] == "projector_ready"]
    observations = []
    for prediction, output in zip(predictions, outputs):
        item, result = prediction["fields"], output["fields"]
        gate_ms = (output["monotonic_ns"] - prediction["monotonic_ns"]) / 1e6
        observations.append(dict(
            id=item["observation"], age_after_rpc_ms=round_ms(item["observation_age_ms"]),
            rpc_ms=round_ms(item["rpc_ms"]), validation_and_logging_ms=round_ms(gate_ms),
            margin_ms=round_ms(result.get("budget_margin_ms")),
            prefix_valid=output["kind"] == "dry_run_validated",
            rejection=result.get("reason"), commands_published=result["commands_published"],
        ))
    frames = {camera: dict(count=stop["video"][camera]["frames"], bytes=(trial / f"{camera}.mjpeg").stat().st_size)
              for camera in MODEL_CAMERAS}
    frame_order = [event["kind"] for event in events
                   if event["kind"] in ("projector_ready", "frame", "prediction")]
    warmup_before_frames = bool(ready and frame_order[0] == "projector_ready")
    no_publish = all(event["kind"] != "published" for event in events) and stop["published"] == 0
    wire_valid = (metadata.get("schema_version"), metadata.get("proprio_dim")) == (SCHEMA_VERSION, PROPRIO_DIM)
    all_states_right_only = all(
        len(row["fields"]["stamps_ns"]) == 3
        and np.allclose(row["fields"]["state"], JOINT_POSITION, rtol=0, atol=1e-7)
        for row in predictions
    )
    acceptable = (wire_valid and all_states_right_only and len(predictions) == len(outputs) == CYCLES
                  and all(item["prefix_valid"] and item["commands_published"] == 0 for item in observations)
                  and all(result["fields"]["duration_s"] == EXECUTE / FREQUENCY_HZ for result in outputs)
                  and all(values["count"] >= CYCLES and values["bytes"] > 0 for values in frames.values()))
    data.update(right_only_and_v3=wire_valid and all_states_right_only,
                warmup_ms=round_ms(ready[0]["fields"]["warmup_ms"]) if ready else None,
                warmup_event_before_frames=warmup_before_frames, frames=frames, observations=observations,
                no_commands_published=no_publish, stop_reason=stop["reason"], code=metadata["code"],
                valid=process.returncode == 0 and acceptable and no_publish and stop["reason"] == "completed")
    if process.stderr:
        data["stderr"] = process.stderr
    return data


def stats(items):
    good = [value for value in items if value is not None]
    if not good:
        return None
    return dict(zip(("p50", "p95", "max"), map(round_ms, np.percentile(good, [50, 95, 100])), strict=True))


def summarize(rows):
    first = [row["observations"][0] for row in rows if row.get("observations")]
    return dict(processes=len(rows),
                normal_exit=sum(row.get("returncode") == 0 for row in rows),
                complete_with_both_valid=sum(row["valid"] for row in rows),
                first_prefix_valid=sum(row["prefix_valid"] for row in first),
                first_prefix_duration_rejected=sum(row["rejection"] == "duration" for row in first),
                warmup_event_before_frames=sum(row.get("warmup_event_before_frames") is True for row in rows),
                distinct_client_pids=len({row["pid"] for row in rows if "pid" in row}),
                first_prefix_validation_and_logging_ms=stats([row["validation_and_logging_ms"] for row in first]),
                first_prefix_margin_ms=stats([row["margin_ms"] for row in first]),
                first_rpc_ms=stats([row["rpc_ms"] for row in first]),
                whole_process_ms=stats([row["process_ms"] for row in rows]),
                warmup_ms=stats([row.get("warmup_ms") for row in rows]))


def run_series(args):
    server, token, port, digest = fixture_server()
    env = dict(os.environ, OMP_NUM_THREADS="1", OPENBLAS_NUM_THREADS="1", MKL_NUM_THREADS="1")
    rows = []
    try:
        with tempfile.TemporaryDirectory(prefix="piper-cold-probe-", dir=args.scratch) as temp:
            scratch = Path(temp)
            token_file = scratch / "token"
            token_file.write_text(token)
            token_file.chmod(0o600)
            limits = args.source / "experiments/real_robot/piper_dry_run_limits.json"
            for index in range(args.count):
                trial_root = scratch / f"run-{index + 1}"
                command = [sys.executable, str(Path(__file__).resolve()), "--source", str(args.source), "--client",
                           "observe", "--candidate", MODEL, "--task", TASK, "--policy", "tree", "--stage", "joint",
                           "--depth", "8", "--checkpoint", digest, "--port", str(port), "--token-file",
                           str(token_file), "--limits", str(limits), "--timing", "projected", "--trial-dir",
                           str(trial_root), "--cycles", str(CYCLES), "--session-timeout-s", "5"]
                start = monotonic_ns()
                with subprocess.Popen(command, cwd=args.source, env=env, stdout=subprocess.PIPE,
                                      stderr=subprocess.PIPE, text=True) as child:
                    try:
                        stdout, stderr = child.communicate(timeout=15)
                    except subprocess.TimeoutExpired:
                        child.kill()
                        stdout, stderr = child.communicate()
                    child_result = subprocess.CompletedProcess(command, child.returncode, stdout, stderr)
                    row = inspect_run(trial_root, child_result, (monotonic_ns() - start) / 1e6, index + 1)
                    rows.append(dict(row, pid=child.pid))
    finally:
        server.stop(0).wait()
    report = dict(purpose="process cold start, real loopback gRPC, synthetic RGB fixture and policy, no ROS or actuators",
                  environment=dict(platform=platform.platform(), python=platform.python_version(),
                                   numpy=version("numpy"), scipy=version("scipy"), grpcio=version("grpcio")),
                  scenario=dict(schema_version=3, proprio_dim=7, cycles_per_process=CYCLES, sensor_age_at_fixture_ms=FRAME_AGE_MS,
                                model_service_delay_ms=MODEL_DELAY_MS, deadline_ms=500, payload_bytes=2 * 480 * 640 * 3),
                  source=dict(head=subprocess.check_output(["git", "-C", str(ROOT), "rev-parse", "HEAD"],
                                                             text=True).strip(),
                              robot_sha256=sha256((args.source / "experiments/real_robot/piper_robot.py")
                                                  .read_bytes()).hexdigest()),
                  stats=summarize(rows), runs=rows)
    if not rows or report["stats"]["distinct_client_pids"] != len(rows):
        raise RuntimeError("Expected distinct process identifiers")
    args.report.write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps(report["stats"], indent=2))
    if not all(row["valid"] and row["warmup_event_before_frames"] for row in rows):
        raise SystemExit("Cold process acceptance failed. Inspect the report.")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=lambda path: Path(path).resolve(), default=ROOT)
    parser.add_argument("--count", type=int, default=20)
    parser.add_argument("--report", type=Path)
    parser.add_argument("--scratch", type=Path, default=Path("/tmp"))
    parser.add_argument("--client", nargs=argparse.REMAINDER)
    args = parser.parse_args()
    if args.client is not None:
        run_client(args.client, args.source)
    elif args.report and args.count > 0:
        sys.path.insert(0, str(ROOT))
        run_series(args)
    else:
        parser.error("Use --report and a positive --count")


if __name__ == "__main__":
    main()
