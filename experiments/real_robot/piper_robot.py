"""Right-arm PiPER V3 coordinator for the existing pi05-inference ROS 2 interfaces."""

from argparse import ArgumentParser
import json
import os
from pathlib import Path
import signal
import sys
import threading
from time import monotonic_ns
from uuid import uuid4

import numpy as np

from .interlock import DEFAULT_NODE, StationPermit, absolute_name, publisher_gid
from .observe import Observation
from .piper_control import Controller, Limits, checked_velocity, warm_projector
from .piper_trajectory import MotionRejected
from .protocol import (EXECUTE, FREQUENCY_HZ, HORIZON, IMAGE_SHAPE, MODEL_CAMERAS,
                       PROPRIO_DIM, SCHEMA_VERSION, TASKS)


ROS_JOINTS = tuple(f"joint{i}" for i in range(1, 7)) + ("gripper",)
JOINT_TOPIC = "/fr/joint_states"
OBSERVATION_KEYS = (*MODEL_CAMERAS, "fr")
CAMERA_TOPICS = ("/head_camera/color/image_raw", "/fr_camera/color/image_raw")
COMMAND_TOPIC = "/fr/joint_ctrl_single"
SAFETY_INPUT = "/arms/fr/joint_cmd"
SAFETY_NODE = "/safety"
STATUS_TOPIC = "/fr/arm_status"
DRIVER_SERVICE = "/fr/driver_command"
JOINT_STATE_TYPE = "sensor_msgs/msg/JointState"
STATUS_TYPE = "piper_msgs/msg/PiperStatusMsg"
DRIVER_SERVICE_TYPE = "motion_interfaces/srv/DriverCommand"


class AwaitingFrame(ValueError):
    pass


def stamp_ns(message):
    stamp = message.header.stamp
    if not 0 <= stamp.nanosec < 1_000_000_000:
        raise ValueError("Invalid ROS nanosecond field")
    return stamp.sec * 1_000_000_000 + stamp.nanosec


def decode_image(message):
    height, width, channels = IMAGE_SHAPE
    if ((message.height, message.width) != (height, width) or message.encoding not in ("rgb8", "bgr8")
            or message.step < width * channels or len(message.data) != height * message.step):
        raise ValueError("Expected a 640 × 480 RGB8 or BGR8 image with valid row stride")
    image = np.ndarray(IMAGE_SHAPE, dtype=np.uint8, buffer=message.data, strides=(message.step, channels, 1))
    return (image[..., ::-1] if message.encoding == "bgr8" else image).copy()


def decode_joints(message):
    names = tuple(message.name)
    if len(names) != 7 or set(names) != set(ROS_JOINTS) or len(message.position) != 7:
        raise ValueError("Expected each of joint1..joint6 and gripper once")
    order = [names.index(name) for name in ROS_JOINTS]
    position = np.asarray(message.position, dtype=float)[order]
    if not np.isfinite(position).all():
        raise ValueError("Nonfinite robot feedback")
    if len(message.velocity) not in (0, 7) or not np.isfinite(message.velocity).all():
        raise ValueError("Invalid joint velocity feedback")
    velocity = np.asarray(message.velocity, dtype=float)[order[:6]] if len(message.velocity) else None
    return position, velocity


class Inputs:
    def __init__(self, ros_clock, *, max_age_ns, max_skew_ns, future_ns, clock=monotonic_ns):
        self.ros_clock, self.clock = ros_clock, clock
        self.max_age_ns, self.max_skew_ns, self.future_ns = max_age_ns, max_skew_ns, future_ns
        self.lock = threading.Lock()
        self.samples = {}
        self.status = self.interlock = None
        self.last_dispatch = None
        self.armed = self.tripped = False

    def record(self, key, message, decode):
        with self.lock:
            try:
                stamp, value = stamp_ns(message), decode(message)
                if stamp <= 0:
                    raise ValueError("Missing ROS capture stamp")
                previous = self.samples.get(key)
                if previous is not None and stamp <= previous[0]:
                    return  # Duplicate or out-of-order message must not refresh the watchdog.
                now = self.clock()
                if self.armed and previous is not None and now - previous[1] > self.max_age_ns:
                    self.tripped = True
                self.samples[key] = (stamp, now, value)
                return stamp, value
            except ValueError:
                self.samples.pop(key, None)
                self.tripped |= self.armed
                raise

    def report_status(self, message):
        healthy = message.arm_status == 0 and message.err_code == 0 and not any(
            getattr(message, name) for i in range(1, 7)
            for name in (f"joint_{i}_angle_limit", f"communication_status_joint_{i}"))
        with self.lock:
            self._note_control_gap(self.status)
            self.status = (self.clock(), healthy)
            self.tripped |= self.armed and not healthy

    def report_interlock(self, message):
        self.update_interlock(message.data is True)

    def update_interlock(self, allowed, *, age_ns=0):
        with self.lock:
            now = self.clock()
            if self.armed and self.interlock is not None and now - self.interlock[0] > min(self.max_age_ns, 150_000_000):
                self.tripped = True
            self.interlock = (now - age_ns, allowed)
            self.tripped |= self.armed and not allowed

    def revoke_interlock(self):
        with self.lock:
            self.interlock = None
            self.tripped = True

    def _note_control_gap(self, previous):
        if self.armed and previous is not None and self.clock() - previous[0] > self.max_age_ns:
            self.tripped = True

    def _fresh(self, keys, *, after_dispatch=False):
        wall, local = self.ros_clock(), self.clock()
        samples = [self.samples.get(key) for key in keys]
        if any(value is None for value in samples):
            raise ValueError("Waiting for cameras and joint feedback")
        stamps, arrivals, values = zip(*samples, strict=True)
        if (any(not -self.future_ns <= wall - time <= self.max_age_ns for time in stamps)
                or any(not 0 <= local - time <= self.max_age_ns for time in arrivals)):
            raise ValueError("Stale or future camera or joint feedback")
        if after_dispatch and self.last_dispatch is not None:
            ros_ns, local_ns = self.last_dispatch
            if min(stamps) <= ros_ns or min(arrivals) <= local_ns:
                raise AwaitingFrame("Waiting for captures after the last dispatched command")
        if max(stamps) - min(stamps) > self.max_skew_ns:
            raise ValueError("Camera and joint timestamps exceed the synchronization limit")
        oldest = min(min(arrivals), local - max(0, wall - min(stamps)))
        return stamps, oldest, values

    def snapshot(self, session, observation_id, task, previous_stamps):
        with self.lock:
            if self.armed:
                self._check_interlock()
            stamps, oldest, (head, wrist, right) = self._fresh(OBSERVATION_KEYS, after_dispatch=True)
            if previous_stamps and any(a <= b for a, b in zip(stamps, previous_stamps, strict=True)):
                raise AwaitingFrame("Waiting for a new frame from every stream")
        return Observation(session, observation_id, task, oldest, MODEL_CAMERAS, np.stack((head, wrist)),
                           right[0].astype(np.float32), stamps)

    def _check_interlock(self):
        now = self.clock()
        checks = ((self.interlock, min(self.max_age_ns, 150_000_000)), (self.status, self.max_age_ns))
        if self.tripped or any(sample is None or not sample[1] or not 0 <= now - sample[0] <= age
                               for sample, age in checks):
            self.tripped |= self.armed
            raise ValueError("Local interlock or PiPER status missing, stale or faulted")

    def arm(self):
        with self.lock:
            self._check_interlock()
            self.armed = True

    def current(self, *, execute):
        with self.lock:
            if execute:
                self._check_interlock()
            _, _, values = self._fresh(OBSERVATION_KEYS)
            return values[-1]

    def commit(self, send, *, speed_limit=None):
        # Interlock/status callbacks acquire this same lock. Keep ROS message
        # preparation and graph discovery outside the commit critical section.
        with self.lock:
            self._check_interlock()
            _, _, values = self._fresh(OBSERVATION_KEYS)
            position, velocity = values[-1]
            if speed_limit is not None and np.any(np.abs(checked_velocity(velocity)) > speed_limit):
                raise MotionRejected("feedback_velocity", "Joint speed exceeded its limit before dispatch")
            send(position)
            self.last_dispatch = (self.ros_clock(), self.clock())


def install_inputs(node, inputs, image_type, joint_type, qos, trial=None):
    def receive(key, message, decode):
        try:
            sample = inputs.record(key, message, decode)
        except ValueError as exc:
            node.get_logger().warning(f"Rejected {key} feedback: {exc}")
            return
        if sample is not None and trial is not None and key in MODEL_CAMERAS:
            stamp, image = sample
            try:
                trial.frame(key, image, stamp)
            except Exception as exc:
                trial.fail("system", str(exc))

    for camera, topic in zip(MODEL_CAMERAS, CAMERA_TOPICS, strict=True):
        node.create_subscription(image_type, topic,
                                 lambda msg, key=camera: receive(key, msg, decode_image), qos)
    node.create_subscription(joint_type, JOINT_TOPIC, lambda msg: receive("fr", msg, decode_joints), qos)


def driver_contract(node):
    def identities(endpoints, message_type):
        return {(item.node_name, item.node_namespace) for item in endpoints
                if item.topic_type == message_type}

    status = identities(node.get_publishers_info_by_topic(STATUS_TOPIC), STATUS_TYPE)
    joint = identities(node.get_subscriptions_info_by_topic(COMMAND_TOPIC), JOINT_STATE_TYPE)
    legacy = joint & status
    service_types = dict(node.get_service_names_and_types()).get(DRIVER_SERVICE, ())
    service = set(service_types) == {DRIVER_SERVICE_TYPE}
    if len(status) == 1 and len(joint) == len(legacy) == 1 and not service_types:
        variant = "joint_state_topic"
    elif len(status) == 1 and service and not joint:
        variant = "driver_command_service"
    else:
        variant = "ambiguous" if status or joint or service_types else "missing"
    return dict(variant=variant, status_providers=sorted(status), command_receivers=sorted(joint),
                driver_command_service=service, can_publish_v3=variant == "joint_state_topic")


def probe_driver(timeout_s):
    import rclpy

    rclpy.init()
    node = rclpy.create_node("adaptive_vla_driver_probe", enable_rosout=False, start_parameter_services=False)
    try:
        deadline = monotonic_ns() + round(timeout_s * 1e9)
        while monotonic_ns() < deadline:
            rclpy.spin_once(node, timeout_sec=.1)
        return driver_contract(node)
    finally:
        node.destroy_node()
        rclpy.try_shutdown()


def armgate_signature(node):
    """Only accept the declared right-arm path of the existing MIPT ArmGate."""
    upstream = node.get_subscriptions_info_by_topic(SAFETY_INPUT)
    downstream = node.get_publishers_info_by_topic(COMMAND_TOPIC)
    endpoints = upstream + downstream
    if len(upstream) != 1 or len(downstream) != 1 or any(
            item.node_namespace.rstrip("/") + "/" + item.node_name != SAFETY_NODE
            or item.topic_type != JOINT_STATE_TYPE for item in endpoints):
        raise ValueError("Expected exclusive MIPT /safety endpoints for the right arm")
    driver = node.get_subscriptions_info_by_topic(COMMAND_TOPIC)
    if len(driver) != 1 or not driver_contract(node)["can_publish_v3"]:
        raise ValueError("MIPT ArmGate does not reach one compatible right-arm driver")
    return tuple(publisher_gid(item.endpoint_gid) for item in endpoints + driver)


def check_command_route(node, route):
    contract = driver_contract(node)
    if not contract["can_publish_v3"]:
        raise ValueError(f"Unsupported or ambiguous right-arm ROS driver: {contract['variant']}")
    if route == "mipt-safety":
        if node.count_publishers(SAFETY_INPUT):
            raise ValueError("A controller already publishes on the MIPT right-arm input")
        return SAFETY_INPUT, armgate_signature(node)
    if route != "direct":
        raise ValueError("Unknown right-arm route")
    if node.count_publishers(COMMAND_TOPIC):
        raise ValueError("An existing controller already publishes to the right arm")
    return COMMAND_TOPIC, None


def command_output(node, execute, message_type, limits, *, route="direct"):
    if not execute:
        return None
    topic, signature = check_command_route(node, route)
    publisher = node.create_publisher(message_type, topic, 1)

    def prepare(target):
        if node.count_publishers(topic) != 1 or publisher.get_subscription_count() != 1:
            raise ValueError("Lost the right-arm driver or detected a competing command publisher")
        if signature is not None and armgate_signature(node) != signature:
            raise ValueError("MIPT ArmGate endpoint changed during execution")
        message = message_type()
        message.header.stamp = node.get_clock().now().to_msg()
        message.name = list(ROS_JOINTS)
        message.position = target.tolist()
        message.velocity = [0.] * 6 + [float(limits.speed_percent)]
        message.effort = [0.] * 6 + [limits.grip_force]
        return lambda: publisher.publish(message)

    return prepare


def check_policy_info(info, args):
    from .stack_policy import STAGE
    expected_grip = "open_probability" if args.policy == "tree" else "width_m"
    stage = args.stage or ""
    name = getattr(args, "candidate", None)
    if name:
        from .stack_policy import check_descriptor

        provenance = json.loads(info.provenance_json)
        depth = check_descriptor(provenance, task=args.task, name=name, checkpoint=args.checkpoint)
        if (info.stage != STAGE or args.policy != "tree" or stage != "joint" or args.depth != depth
                or args.timing != "projected" or provenance.get("observe_only")):
            raise ValueError("7D candidate contract mismatch")
        stage = STAGE
    elif info.stage == STAGE:
        raise ValueError("Use the dedicated 7D candidate launcher")
    if info.stage == "joint_observe":
        provenance = json.loads(info.provenance_json)
        if (args.execute or args.policy != "tree" or stage != "joint"
                or provenance.get("observe_only") is not True or provenance.get("grip_head_sha256") != args.checkpoint):
            raise ValueError("This 7D grip head is restricted to observe")
        stage = "joint_observe"
    if ((info.schema_version, info.proprio_dim, info.horizon, info.execute, info.frequency_hz, tuple(info.cameras))
            != (SCHEMA_VERSION, PROPRIO_DIM, HORIZON, EXECUTE, FREQUENCY_HZ, MODEL_CAMERAS)
            or (info.task, info.policy, info.checkpoint_id, info.stage, info.depth, info.grip_mode)
            != (args.task, args.policy, args.checkpoint, stage, args.depth or 0, expected_grip)):
        raise ValueError("Server does not match the operator's pinned PiPER V3 policy")


def run_session(args, limits, trial=None):
    import rclpy
    from rclpy.qos import qos_profile_sensor_data
    from rclpy.signals import SignalHandlerOptions
    from sensor_msgs.msg import Image, JointState

    from .piper_rpc import PolicyClient, read_token

    client = PolicyClient(args.port, read_token(args.token_file))
    diagnose = getattr(args, "diagnose", False)
    halted = threading.Event()
    finish_requested = threading.Event()

    def record(event, **fields):
        if trial is not None:
            trial.event(event, **fields)
            if not args.execute and event in ("waiting", "dry_run_rejected", "dry_run_validated", "diagnostics"):
                console = {k: v for k, v in fields.items() if k != "targets"}
                print(json.dumps(dict(event=event, **console), allow_nan=False), flush=True)
        else:
            print(json.dumps(dict(event=event, **fields), allow_nan=False), flush=True)

    try:
        info = client.info(timeout=args.rpc_timeout_s)
        check_policy_info(info, args)
        rclpy.init(signal_handler_options=SignalHandlerOptions.NO)
        node = rclpy.create_node("adaptive_vla_piper_v3", enable_rosout=False, start_parameter_services=False)
        spin = None
        controller = None
        deadline = monotonic_ns() + int(args.session_timeout_s * 1e9)
        handlers = {sig: signal.signal(sig, lambda *_: halted.set()) for sig in (signal.SIGTERM, signal.SIGINT)}
        if trial is not None and args.execute:
            handlers[signal.SIGUSR1] = signal.signal(signal.SIGUSR1, lambda *_: finish_requested.set())
        try:
            inputs = Inputs(lambda: node.get_clock().now().nanoseconds,
                            max_age_ns=args.sensor_age_ms * 1_000_000, max_skew_ns=args.skew_ms * 1_000_000,
                            future_ns=20_000_000)
            install_inputs(node, inputs, Image, JointState, qos_profile_sensor_data, trial)
            permit = None
            if args.execute or diagnose:
                from piper_msgs.msg import PiperStatusMsg
                from rclpy.qos import DurabilityPolicy, HistoryPolicy, QoSProfile, ReliabilityPolicy
                from std_msgs.msg import Bool

                node.create_subscription(PiperStatusMsg, STATUS_TOPIC, inputs.report_status, qos_profile_sensor_data)
                permit = StationPermit(node, args.interlock_topic, args.interlock_node, inputs)
                permit_qos = QoSProfile(history=HistoryPolicy.KEEP_LAST, depth=1,
                                        reliability=ReliabilityPolicy.BEST_EFFORT,
                                        durability=DurabilityPolicy.VOLATILE)
                node.create_subscription(Bool, args.interlock_topic, permit.receive, permit_qos)
            spin = threading.Thread(target=rclpy.spin, args=(node,), daemon=True)
            spin.start()

            def check_alive():
                if trial is not None:
                    trial.check()
                if halted.is_set():
                    raise KeyboardInterrupt("Operator cancelled the session")
                if monotonic_ns() >= deadline:
                    raise TimeoutError("Session timeout")
                if not rclpy.ok() or not spin.is_alive():
                    raise ValueError("ROS feedback stopped")

            def io():
                check_alive()
                if permit is not None:
                    permit.check()
                position, velocity = inputs.current(execute=args.execute or diagnose)
                if trial is not None:
                    trial.event("feedback", position=position.tolist(),
                                velocity=None if velocity is None else velocity.tolist())
                return position, velocity

            def commit(send):
                if permit is not None:
                    permit.check()

                def checked_send(latest_position):
                    check_alive()
                    send(latest_position)
                inputs.commit(checked_send, speed_limit=limits.max_velocity[:6] if args.timing == "projected" else None)

            def recorded_output(publish):
                if trial is None or publish is None:
                    return publish

                def prepare(target):
                    send = publish(target)

                    def send_and_log():
                        send()
                        trial.event("published", target=target.tolist(), stamp_ns=monotonic_ns())

                    return send_and_log

                return prepare

            session, previous = uuid4().hex, ()
            last_reason = "Waiting for sensors"
            record("session", session=session, pid=os.getpid(), policy=json.loads(info.provenance_json),
                   setup=trial.setup if trial is not None else None)
            for observation_id in range(args.cycles):
                while not finish_requested.is_set():
                    check_alive()
                    try:
                        if permit is not None:
                            permit.check()
                        obs = inputs.snapshot(session, observation_id, args.task, previous)
                        if (args.execute or diagnose) and controller is None:
                            inputs.arm()
                        break
                    except ValueError as exc:
                        if controller is not None and not isinstance(exc, AwaitingFrame):
                            raise
                        if str(exc) != last_reason:
                            record("waiting", reason=str(exc))
                            last_reason = str(exc)
                        halted.wait(.02)
                if finish_requested.is_set():
                    break
                if controller is None:
                    if permit is not None:
                        record("interlock_pinned", topic=permit.topic, node=permit.expected_node,
                               endpoint_gid=permit.gid.hex())
                    if diagnose:
                        topic, _ = check_command_route(node, args.command_route)
                        position, velocity = io()
                        record("diagnostics", command_topic=topic, interlock_topic=args.interlock_topic,
                               interlock_node=args.interlock_node, interlock_gid=permit.gid.hex(),
                               right_gripper_mm=position[6] * 1000,
                               right_joint_velocity_rad_s=checked_velocity(velocity).tolist(), commands_published=0)
                    prepare_publish = recorded_output(command_output(
                        node, args.execute, JointState, limits, route=getattr(args, "command_route", "direct")))
                    controller = Controller(limits=limits, session_id=session, checkpoint_id=info.checkpoint_id,
                                            grip_mode=info.grip_mode, task=args.task,
                                            max_plan_age_ns=args.plan_age_ms * 1_000_000,
                                            max_tick_lateness_ns=args.tick_lateness_ms * 1_000_000,
                                            io=io, prepare_publish=prepare_publish, commit=commit,
                                            timing=args.timing, continue_after_rejection=not args.execute)
                previous = obs.source_stamps_ns
                started = monotonic_ns()
                remaining = min(deadline, obs.received_ns + controller.max_plan_age_ns) - started
                if remaining <= 0:
                    raise ValueError("Observation expired before RPC")
                plan, inference_ms = client.predict(obs, timeout=min(args.rpc_timeout_s, remaining / 1e9))
                if finish_requested.is_set():
                    break
                age_ms = (monotonic_ns() - obs.received_ns) / 1e6
                grip = plan.open_probability if plan.grip_mode == "open_probability" else plan.grip_width_m
                record("prediction", session=session, observation=observation_id,
                                      checkpoint=plan.checkpoint_id, depth=info.depth, grip_mode=plan.grip_mode,
                                      inference_ms=inference_ms, rpc_ms=(monotonic_ns() - started) / 1e6,
                                      observation_age_ms=age_ms, stamps_ns=previous,
                                      last_dispatch_ros_ns=None if inputs.last_dispatch is None else inputs.last_dispatch[0],
                                      current_right=obs.state.tolist(),
                                      state=obs.state.tolist(),
                                      plan_joints=plan.joints_rad.tolist(), plan_grip=grip.tolist(),
                                      first_grip=float(grip[0]) if grip is not None and len(grip) else None,
                                      observe_open_h20=grip.tolist() if not args.execute and
                                      plan.grip_mode == "open_probability" and grip is not None else None,
                                      first_joint_delta_rad=(plan.joints_rad[0] - obs.state[:6]).tolist())
                try:
                    checked = controller.run(obs, plan)
                except MotionRejected as exc:
                    if args.execute:
                        if trial is not None:
                            trial.fail("safety", exc.reason)
                        raise
                    record("dry_run_rejected", session=session, observation=observation_id,
                                          plan_id=plan.plan_id, reason=exc.reason, detail=str(exc),
                                          timing=args.timing, commands_published=0,
                                          observation_age_ms=age_ms)
                    if diagnose and observation_id == 0:
                        raise
                    continue
                schedule = controller.last_retimed
                record("prefix_complete" if args.execute else "dry_run_validated",
                                      plan_id=plan.plan_id, targets=checked.tolist(),
                                      timing=args.timing, duration_s=len(checked) / FREQUENCY_HZ,
                                      budget_margin_ms=controller.last_budget_ns / 1e6,
                                      observation_age_ms=age_ms,
                                      waypoint_ticks=schedule.waypoint_ticks if schedule else list(range(1, EXECUTE + 1)),
                                      commands_published=len(checked) if args.execute else 0)
            if args.execute and trial is not None:
                if controller is None or controller.last_command is None:
                    raise ValueError("No command dispatched before finish")
                controller.stop()
                ended = monotonic_ns()
                while True:
                    check_alive()
                    try:
                        permit.check()
                        obs = inputs.snapshot(session, args.cycles, args.task, previous)
                    except AwaitingFrame:
                        halted.wait(.01)
                        continue
                    previous = obs.source_stamps_ns
                    position, _ = io()
                    controller.check_tracking(position, controller.last_command)
                    seconds = (monotonic_ns() - ended) / 1e9
                    if seconds >= 3:
                        record("settled", seconds=seconds)
                        break
        finally:
            if controller is not None:
                controller.stop()
            for sig, handler in handlers.items():
                signal.signal(sig, handler)
            rclpy.try_shutdown()
            if spin is not None:
                spin.join(timeout=2)
            node.destroy_node()
    finally:
        client.close()


def main():
    if sys.argv[1:2] == ["probe-driver"]:
        parser = ArgumentParser(description="Inspect the right PiPER ROS graph without sending commands")
        parser.add_argument("--discovery-s", type=float, default=3)
        args = parser.parse_args(sys.argv[2:])
        if not np.isfinite(args.discovery_s) or args.discovery_s <= 0:
            parser.error("Positive discovery timeout required")
        report = probe_driver(args.discovery_s)
        print(json.dumps(report, indent=2))
        if not report["can_publish_v3"]:
            raise SystemExit(2)
        return
    parser = ArgumentParser(description=__doc__, allow_abbrev=False)
    parser.add_argument("mode", choices=("observe", "execute"))
    parser.add_argument("--task", choices=TASKS, required=True)
    parser.add_argument("--policy", choices=("hold", "bar", "tree"), required=True)
    parser.add_argument("--stage", choices=("final_only", "joint"))
    parser.add_argument("--depth", type=int, choices=(8, 16, 24))
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--limits", type=Path, required=True)
    parser.add_argument("--token-file", type=Path, required=True)
    parser.add_argument("--port", type=int, default=50073)
    parser.add_argument("--interlock-topic")
    parser.add_argument("--interlock-node", default=DEFAULT_NODE)
    parser.add_argument("--command-route", choices=("direct", "mipt-safety"), default="direct")
    parser.add_argument("--cycles", type=int, default=1)
    parser.add_argument("--session-timeout-s", type=float, default=30)
    parser.add_argument("--rpc-timeout-s", type=float, default=2)
    parser.add_argument("--sensor-age-ms", type=int, default=150)
    parser.add_argument("--skew-ms", type=int, default=80)
    parser.add_argument("--plan-age-ms", type=int, default=500)
    parser.add_argument("--tick-lateness-ms", type=int, default=15)
    parser.add_argument("--timing", choices=("raw", "retimed", "projected"), default="raw")
    from .stack_policy import SOURCES
    parser.add_argument("--candidate", choices=SOURCES)
    parser.add_argument("--trial-dir", type=Path)
    parser.add_argument("--trial-mode", choices=("pilot", "scored"))
    parser.add_argument("--setup", type=int)
    parser.add_argument("--diagnose", action="store_true")
    args = parser.parse_args()
    args.execute = args.mode == "execute"
    if (not 1 <= args.port <= 65535 or min(args.cycles, args.sensor_age_ms, args.skew_ms, args.plan_age_ms) <= 0
            or any(not np.isfinite(value) or value <= 0 for value in (args.session_timeout_s, args.rpc_timeout_s))):
        parser.error("Positive time budgets and a valid loopback port are required")
    if args.policy == "tree" and (not args.stage or not args.depth or (args.stage == "final_only" and args.depth != 24)):
        parser.error("Choose the trained Tree stage and exit")
    if args.policy != "tree" and (args.stage or args.depth):
        parser.error("Stage and depth apply only to Tree")
    if args.execute and args.policy == "hold":
        parser.error("Execution requires a trained policy and a local absolute interlock topic")
    if (args.execute or args.diagnose) and not (absolute_name(args.interlock_topic) and absolute_name(args.interlock_node)):
        parser.error("Supply the absolute interlock topic and publisher node")
    profile = json.loads(args.limits.read_text())
    if (args.execute or args.diagnose) and profile.get("calibration_reviewed") is not True:
        parser.error("Execution and its diagnostics require the locally reviewed calibration and command limits")
    if args.candidate and (args.timing != "projected" or args.plan_age_ms > 500 or args.trial_dir is None):
        parser.error("A 7D candidate requires projected R8, a budget no greater than 500 ms and a trial directory")
    if args.execute and args.timing == "projected" and not args.candidate:
        parser.error("Projected execution requires a pinned 7D candidate")
    if args.candidate and args.execute and args.trial_mode is None:
        parser.error("Choose pilot or scored for a Stack Cans attempt")
    if args.trial_mode and (not args.execute or not args.candidate):
        parser.error("Pilot and scored require a pinned 7D candidate")
    if (args.trial_mode == "scored") != (args.setup is not None) or (args.setup is not None and args.setup <= 0):
        parser.error("Scored trials require the physical setup number shown by status")
    if args.diagnose and (args.execute or not args.candidate or not args.interlock_topic
                          or not args.interlock_topic.startswith("/")):
        parser.error("Diagnostics require candidate observe mode and the installed interlock topic")
    try:
        limits = Limits.from_mapping(profile)
        warmup_ms = None
        if args.timing == "projected":
            start = monotonic_ns()
            warm_projector(limits)
            warmup_ms = (monotonic_ns() - start) / 1e6
        if args.candidate:
            from hashlib import sha256
            from .stack_trials import Trial

            local = Limits.from_mapping(json.loads(Path(__file__).with_name("piper_dry_run_limits.json").read_text()))
            if (np.any(limits.max_velocity > local.max_velocity)
                    or np.any(limits.max_joint_acceleration > local.max_joint_acceleration)
                    or limits.speed_percent > local.speed_percent or limits.grip_force > local.grip_force
                    or any(np.any(getattr(limits, field) > getattr(local, field))
                           for field in ("measurement_tolerance", "drift_tolerance", "tracking_tolerance"))
                    or args.tick_lateness_ms > 15 or args.sensor_age_ms > 150 or args.skew_ms > 80):
                raise ValueError("Profile exceeds the tested control envelope")
            modules = ["piper_robot.py", "piper_control.py", "piper_execution_optimizer.py", "interlock.py",
                       "stack_trials.py", "stack_policy.py"]
            protocol = dict(checkpoint=args.checkpoint, task=args.task, schema_version=SCHEMA_VERSION,
                            proprio_dim=PROPRIO_DIM, limits_sha256=sha256(args.limits.read_bytes()).hexdigest(),
                            code={name: sha256(Path(__file__).with_name(name).read_bytes()).hexdigest()
                                  for name in modules},
                            cycles=args.cycles, timeout_s=args.session_timeout_s, timing=args.timing,
                            sensor_age_ms=args.sensor_age_ms, skew_ms=args.skew_ms, plan_age_ms=args.plan_age_ms,
                            tick_lateness_ms=args.tick_lateness_ms, interlock_topic=args.interlock_topic,
                            interlock_node=args.interlock_node, command_route=args.command_route)
            with Trial(args.trial_dir, args.candidate, args.trial_mode or "observe", dict(protocol=protocol),
                       expected_setup=args.setup) as trial:
                trial.event("projector_ready", warmup_ms=warmup_ms)
                print(json.dumps(dict(event="trial", path=str(trial.path), pid=os.getpid(), setup=trial.setup)),
                      flush=True)
                run_session(args, limits, trial)
        else:
            run_session(args, limits)
    except (Exception, KeyboardInterrupt) as exc:
        parser.exit(1, json.dumps(dict(event="stopped", reason=str(exc))) + "\n")


if __name__ == "__main__":
    main()
