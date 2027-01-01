"""Test operator permit and MIPT routing without ROS devices."""

from pathlib import Path
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import numpy as np

from .interlock import BOOL, DEFAULT_NODE, DEFAULT_TOPIC, StationPermit
from .operator_interlock import HeldPermit, input_ioctl, open_button
from .piper_robot import COMMAND_TOPIC, JOINT_STATE_TYPE, SAFETY_INPUT, STATUS_TOPIC, STATUS_TYPE
from .piper_robot import Inputs, command_output
from .protocol import MODEL_CAMERAS


def endpoint(name, namespace, topic_type, gid):
    return SimpleNamespace(node_name=name, node_namespace=namespace, topic_type=topic_type, endpoint_gid=[gid] * 24)


class PermitTests(unittest.TestCase):
    def setUp(self):
        self.ns = 1_000_000_000
        self.wall_ns = 1_700_000_000_000_000_000
        self.inputs = Inputs(lambda: self.wall_ns, clock=lambda: self.ns,
                             max_age_ns=150_000_000, max_skew_ns=80_000_000, future_ns=20_000_000)
        self.endpoint = endpoint(DEFAULT_NODE[1:], "/", BOOL, 17)
        self.endpoints = [self.endpoint]
        node = SimpleNamespace(get_publishers_info_by_topic=lambda _: self.endpoints)
        self.permit = StationPermit(node, DEFAULT_TOPIC, DEFAULT_NODE, self.inputs, wall_clock=lambda: self.wall_ns)
        self.inputs.status = (self.ns, True)
        self.true = SimpleNamespace(data=True)
        self.false = SimpleNamespace(data=False)

    def age(self, delta):
        self.ns += delta
        self.wall_ns += delta
        self.inputs.status = (self.ns, True)

    def test_no_permit_from_wrong_or_ambiguous_graph(self):
        for graph in ([], [endpoint("someone_else", "/", BOOL, 17)], [self.endpoint, self.endpoint]):
            self.endpoints = graph
            self.permit.receive(self.true, {"source_timestamp": self.wall_ns})
            with self.assertRaises(ValueError):
                self.permit.check()
            with self.assertRaises(ValueError):
                self.inputs.arm()

    def test_losing_or_replacing_the_endpoint_latches_abort(self):
        for graph in ([], [endpoint(DEFAULT_NODE[1:], "/", BOOL, 18)],
                      [self.endpoint, endpoint(DEFAULT_NODE[1:], "/", BOOL, 18)]):
            with self.subTest(graph=graph):
                self.setUp()
                self.permit.check()
                # Humble MessageInfo supplies a timestamp without a publisher GID.
                self.permit.receive(self.true, {"source_timestamp": self.wall_ns})
                self.inputs.arm()
                self.endpoints = graph
                with self.assertRaises(RuntimeError):
                    self.permit.check()
                self.endpoints = [self.endpoint]
                self.permit.check()
                self.age(25_000_000)
                self.permit.receive(self.true, {"source_timestamp": self.wall_ns})
                with self.assertRaises(ValueError):
                    self.inputs.arm()

    def test_publication_timestamp_and_optional_message_gid(self):
        for details in ({}, {"source_timestamp": 0}, {"source_timestamp": self.wall_ns - 150_000_001},
                        {"source_timestamp": self.wall_ns + 1},
                        {"source_timestamp": self.wall_ns, "publisher_gid": bytes([3]*24)}):
            with self.subTest(details=details):
                self.setUp()
                self.permit.check()
                self.permit.receive(self.true, details)
                with self.assertRaises(ValueError):
                    self.inputs.arm()

    def test_delayed_permit_does_not_extend_watchdog_and_release_latches(self):
        self.permit.check()
        self.permit.receive(self.true, {"source_timestamp": self.wall_ns - 140_000_000})
        self.inputs.arm()
        self.age(10_000_001)
        with self.assertRaises(ValueError):
            self.inputs.arm()
        self.age(20_000_000)
        self.permit.receive(self.false, {"source_timestamp": self.wall_ns})
        self.age(25_000_000)
        self.permit.receive(self.true, {"source_timestamp": self.wall_ns})
        with self.assertRaises(ValueError):
            self.inputs.arm()

    def test_old_press_after_new_release_cannot_arm(self):
        self.permit.check()
        older = self.wall_ns
        self.age(25_000_000)
        self.permit.receive(self.false, {"source_timestamp": self.wall_ns})
        self.permit.receive(self.true, {"source_timestamp": older})
        with self.assertRaises(ValueError):
            self.inputs.arm()
        self.age(25_000_000)
        self.permit.receive(self.true, {"source_timestamp": self.wall_ns})
        self.inputs.arm()

    def test_new_message_cannot_clear_a_gap_during_blocking_rpc(self):
        self.inputs.max_age_ns = 200_000_000
        self.permit.check()
        self.permit.receive(self.true, {"source_timestamp": self.wall_ns})
        self.inputs.arm()
        self.age(151_000_000)
        self.permit.receive(self.true, {"source_timestamp": self.wall_ns})
        with self.assertRaisesRegex(ValueError, "interlock"):
            self.inputs.arm()

    def test_duplicate_source_between_ticks_stops_the_command_sink(self):
        self.permit.check()
        self.permit.receive(self.true, {"source_timestamp": self.wall_ns})
        self.inputs.arm()
        position, velocity = np.zeros(7), np.zeros(6)
        self.inputs.samples.update({
            MODEL_CAMERAS[0]: (self.wall_ns, self.ns, None),
            MODEL_CAMERAS[1]: (self.wall_ns, self.ns, None),
            "fr": (self.wall_ns, self.ns, (position, velocity)),
        })
        output = []

        def dispatch():
            self.permit.check()
            self.inputs.commit(output.append, speed_limit=np.ones(6))

        dispatch()
        self.endpoints.append(endpoint(DEFAULT_NODE[1:], "/", BOOL, 24))
        with self.assertRaises(RuntimeError):
            dispatch()
        self.endpoints.pop()
        with self.assertRaisesRegex(ValueError, "interlock"):
            dispatch()
        self.assertEqual(len(output), 1)


class DeviceTests(unittest.TestCase):
    def test_rapid_repress_cannot_hide_a_release(self):
        now, pressed, published = [1.], [False], []
        gate = HeldPermit(lambda: pressed[0], published.append, clock=lambda: now[0])
        gate.tick()
        pressed[0] = True
        now[0] += .025
        gate.tick()
        pressed[0] = False
        now[0] += .025
        gate.tick()
        pressed[0] = True
        for _ in range(9):
            now[0] += .025
            gate.tick()
        self.assertEqual(published[:3], [False, True, False])
        self.assertFalse(any(published[3:10]))
        self.assertTrue(published[-1])

    def test_startup_held_release_then_press_and_device_loss(self):
        values = iter([True, False, True, False, OSError("unplugged"), True])
        published = []

        def read():
            result = next(values)
            if isinstance(result, OSError):
                raise result
            return result

        gate = HeldPermit(read, published.append, clock=lambda: 1.)
        for _ in range(4):
            gate.tick()
        self.assertEqual(published, [False, False, True, False])
        with self.assertRaisesRegex(OSError, "unplugged"):
            gate.tick()
        with self.assertRaisesRegex(OSError, "interrupted"):
            gate.tick()
        self.assertEqual(published, [False, False, True, False, False, False])

    def test_late_sample_and_arbitrary_path_cannot_enable(self):
        times = iter([0., 0.02, 0.03, 0.2])
        published = []
        gate = HeldPermit(lambda: False, published.append, clock=lambda: next(times))
        gate.tick()
        with self.assertRaises(OSError):
            gate.tick()
        self.assertEqual(published, [False, False])
        self.assertEqual(input_ioctl(2, 8), 0x80084502)
        with patch("os.open", side_effect=AssertionError("Must not open an arbitrary file")):
            with self.assertRaises(ValueError), open_button(Path("/tmp/event0"), 0, 0, 0):
                self.fail()


class ArmGateTests(unittest.TestCase):
    def test_route_checks_both_endpoints_and_only_publishes_right(self):
        upstream = endpoint("safety", "/", JOINT_STATE_TYPE, 1)
        downstream = endpoint("safety", "/", JOINT_STATE_TYPE, 2)
        driver = endpoint("piper", "/fr", JOINT_STATE_TYPE, 3)
        status = endpoint("piper", "/fr", STATUS_TYPE, 4)
        active, outputs, published = [], [downstream], []

        def create(_, topic, depth):
            self.assertEqual((topic, depth), (SAFETY_INPUT, 1))
            active.append(endpoint("vla", "/", JOINT_STATE_TYPE, 5))
            return SimpleNamespace(get_subscription_count=lambda: 1, publish=published.append)

        node = SimpleNamespace(
            get_publishers_info_by_topic=lambda t: {COMMAND_TOPIC: outputs, STATUS_TOPIC: [status], SAFETY_INPUT: active}[t],
            get_subscriptions_info_by_topic=lambda t: {COMMAND_TOPIC: [driver], SAFETY_INPUT: [upstream]}[t],
            get_service_names_and_types=lambda: [],
            count_publishers=lambda t: len({COMMAND_TOPIC: outputs, SAFETY_INPUT: active}[t]),
            create_publisher=create, get_clock=lambda: SimpleNamespace(now=lambda: SimpleNamespace(to_msg=lambda: 7)),
        )
        message = lambda: SimpleNamespace(header=SimpleNamespace())
        limits = SimpleNamespace(speed_percent=15, grip_force=.5)
        self.assertIsNone(command_output(node, False, message, limits, route="mipt-safety"))
        self.assertFalse(active)
        with self.assertRaisesRegex(ValueError, "existing controller"):
            command_output(node, True, message, limits)
        prepare = command_output(node, True, message, limits, route="mipt-safety")
        prepare(np.arange(7.))()
        self.assertEqual(published[0].position, list(range(7)))
        outputs.append(endpoint("another", "/", JOINT_STATE_TYPE, 6))
        with self.assertRaises(ValueError):
            prepare(np.arange(7.))
        outputs[:] = [endpoint("safety", "/", JOINT_STATE_TYPE, 7)]
        with self.assertRaisesRegex(ValueError, "endpoint changed"):
            prepare(np.arange(7.))
        self.assertEqual(len(published), 1)
