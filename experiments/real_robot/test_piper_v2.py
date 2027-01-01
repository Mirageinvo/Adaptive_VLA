"""Check the robot-side controller without ROS, CAN, or any physical motion."""

from dataclasses import replace
from contextlib import redirect_stdout
from io import StringIO
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import threading
from time import time_ns
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import numpy as np

from .observe import Observation, Plan
from .piper_control import Controller, Limits, TICK_NS, requested_waypoints, retimed_targets, verify_prefix, warm_projector
from .piper_robot import (AwaitingFrame, CAMERA_TOPICS, COMMAND_TOPIC, JOINT_TOPIC, Inputs, ROS_JOINTS,
                          command_output, decode_image, decode_joints, driver_contract, run_session)
from .piper_trajectory import MotionRejected, monotone_coefficients, polynomial_peaks, retime_variable
from .protocol import IMAGE_SHAPE, MODEL_CAMERAS


TASK = "stack_cans"
RIGHT = np.array([.05, .15, -.2, .01, .01, -.01, .04], dtype=np.float64)
PROFILE = json.loads(Path(__file__).with_name("piper_dry_run_limits.json").read_text())


class Clock:
    now = 1_000_000_000

    def read(self):
        return self.now

    def wait(self, seconds):
        self.now += round(seconds * 1e9)


def observation(clock):
    return Observation("session", 1, TASK, clock.now, MODEL_CAMERAS, np.zeros((2, *IMAGE_SHAPE), np.uint8),
                       RIGHT.astype(np.float32), (101, 102, 103))


def plan_for(obs, mode="width_m"):
    fields = dict(grip_mode=mode)
    probability = np.ones(20) if mode == "open_probability" else None
    if mode == "width_m":
        fields["grip_width_m"] = np.full(20, RIGHT[6])
    arm = np.tile(RIGHT[:6], (20, 1))
    arm[:, 0] += np.arange(1, 21) * .00025
    return Plan(obs.session_id, obs.observation_id, obs.task, "checkpoint", 1, arm, probability, **fields)


class PiperV3Tests(unittest.TestCase):
    def setUp(self):
        self.clock = Clock()
        self.limits = Limits.from_mapping(PROFILE)
        self.obs = observation(self.clock)

    def controller(self, *, publish=None, io=None, mode="width_m", wait=None, timing="raw"):
        return Controller(limits=self.limits, session_id="session", checkpoint_id="checkpoint", grip_mode=mode,
                          task=TASK, max_plan_age_ns=500_000_000, max_tick_lateness_ns=10_000_000,
                          prepare_publish=(lambda row: lambda: publish(row)) if publish is not None else None,
                          io=io or (lambda: (RIGHT, np.zeros(6))),
                          clock=self.clock.read, wait=wait or self.clock.wait, timing=timing)

    def test_prefix_right_only_and_separate_grip_contracts(self):
        commands = []
        bar = plan_for(self.obs)
        controller = self.controller(publish=lambda row: commands.append((self.clock.now, row.copy())))
        prefix = controller.run(self.obs, bar)
        self.assertEqual(len(commands), 8)
        self.assertEqual([t - self.obs.received_ns for t, _ in commands], [TICK_NS * i for i in range(1, 9)])
        np.testing.assert_allclose(np.stack([row for _, row in commands]), prefix)
        np.testing.assert_allclose(prefix[:, :6], bar.joints_rad[:8])
        np.testing.assert_allclose(prefix[:, 6], RIGHT[6])
        plan = plan_for(self.obs, "open_probability")
        tree = self.controller(mode="open_probability").run(observation(self.clock), plan)
        np.testing.assert_allclose(tree[:, 6], RIGHT[6] + .02 * np.arange(1, 9) / 30)
        retimed = retimed_targets(plan, plan.open_probability, RIGHT, np.zeros(6), self.limits, 30)
        np.testing.assert_array_equal(retimed.targets[np.asarray(retimed.waypoint_ticks) - 1], tree)

    def test_projected_prefix_brakes_before_waiting_for_rpc(self):
        from .piper_control import prefix_dynamics

        position = RIGHT.copy()
        commands = []

        def publish(target):
            commands.append(target.copy())
            position[:] = target

        controller = self.controller(publish=publish, io=lambda: (position, np.zeros(6)), mode="open_probability",
                                     timing="projected")
        plan = plan_for(self.obs, "open_probability")
        plan.joints_rad[:, 0] += .06
        prefix = controller.run(self.obs, plan)
        self.assertEqual(len(commands), 8)
        np.testing.assert_array_equal(commands, prefix)
        stop = np.vstack((prefix, prefix[-1]))
        verify_prefix(stop, RIGHT, np.zeros(6), self.limits)
        speeds, _ = prefix_dynamics(stop, RIGHT, np.zeros(6))
        self.assertLessEqual(abs(speeds[-2, 0]), .5 * self.limits.max_joint_acceleration[0] / 30 + 1e-10)
        self.assertLess(prefix[-1, 0], plan.joints_rad[7, 0])

        position[0] += 2 * self.limits.tracking_tolerance[0]
        new = replace(self.obs, state=position.astype(np.float32),
                      received_ns=self.clock.now, observation_id=2)
        with self.assertRaisesRegex(ValueError, "stopped following"):
            controller.run(new, replace(plan, observation_id=2, plan_id=2))
        self.assertEqual(len(commands), 8)

    def test_projected_prefix_never_dispatches_if_feedback_is_too_fast_or_budget_expires(self):
        dispatched = []
        for failure in ("duration", "feedback_velocity"):
            with self.subTest(failure=failure):
                clock = Clock()
                obs = observation(clock)
                plan = plan_for(obs)
                controller = Controller(limits=self.limits, session_id="session", checkpoint_id="checkpoint",
                                        grip_mode="width_m", task=TASK,
                                        max_plan_age_ns=500_000_000, max_tick_lateness_ns=15_000_000,
                                        io=lambda: (RIGHT, np.zeros(6) if clock.now == obs.received_ns
                                                    else np.ones(6)), timing="projected",
                                        prepare_publish=lambda row: lambda: dispatched.append(row),
                                        clock=clock.read, wait=clock.wait)
                if failure == "duration":
                    clock.now += 234_000_000
                    controller.io = lambda: (RIGHT, np.zeros(6))
                with self.assertRaises(MotionRejected) as error:
                    controller.run(obs, plan)
                self.assertEqual(error.exception.reason, failure)
                self.assertEqual(dispatched, [])

    def test_stack_candidate_contract_pins_artifact_depth_and_projection(self):
        from .piper_robot import check_policy_info
        from .stack_policy import STAGE
        from .protocol import EXECUTE, FREQUENCY_HZ, HORIZON, PROPRIO_DIM, SCHEMA_VERSION

        name = "L16-right7"
        checkpoint = "1" * 64
        provenance = dict(candidate=name, candidate_sha256=checkpoint, task=TASK, proprio_dim=PROPRIO_DIM)
        fields = dict(stage=STAGE, task=TASK, policy="tree", depth=16, grip_mode="open_probability",
                      schema_version=SCHEMA_VERSION, horizon=HORIZON, execute=EXECUTE, frequency_hz=FREQUENCY_HZ,
                      checkpoint_id=checkpoint, cameras=MODEL_CAMERAS, proprio_dim=PROPRIO_DIM,
                      provenance_json=json.dumps(provenance))
        args = dict(stage="joint", task=TASK, policy="tree", depth=16, candidate=name,
                    timing="projected", execute=True, checkpoint=checkpoint)
        with patch("experiments.real_robot.stack_policy.check_descriptor", return_value=16) as validate:
            check_policy_info(SimpleNamespace(**fields), SimpleNamespace(**args))
            validate.assert_called_once_with(provenance, task=TASK, name=name, checkpoint=checkpoint)
            for changes in (dict(timing="raw"), dict(depth=8), dict(candidate=None), dict(checkpoint="wrong")):
                with self.subTest(changes=changes), self.assertRaises(ValueError):
                    check_policy_info(SimpleNamespace(**fields), SimpleNamespace(**(args | changes)))
            for changes in (dict(schema_version=2), dict(proprio_dim=14),
                            dict(provenance_json=json.dumps(dict(provenance, observe_only=True)))):
                with self.subTest(changes=changes), self.assertRaises(ValueError):
                    check_policy_info(SimpleNamespace(**(fields | changes)), SimpleNamespace(**args))

    def test_rejects_bad_tail_width_and_out_of_range_start_targets(self):
        for channel in (1, 2, 3, 6):
            controller = self.controller(publish=lambda _: self.fail("Unexpected publication"))
            plan = plan_for(self.obs)
            if channel == 6:
                plan.grip_width_m[-1] = -.020
            elif channel == 3:
                plan.joints_rad[-1, channel] = 10
            else:
                state = self.obs.state.copy()
                state[channel] = -.00431 if channel == 1 else .00433
                measured = state.astype(float)
                plan.joints_rad[0, channel] = measured[channel]
                self.obs = replace(self.obs, state=state)
                controller.io = lambda: (measured, np.zeros(6))
            with self.subTest(channel=channel), self.assertRaisesRegex(ValueError, "Raw BAR plan"):
                controller.run(self.obs, plan)
            self.assertTrue(controller.stopped.is_set())
            self.obs = observation(self.clock)

    def test_rate_staleness_and_watchdog_latch(self):
        plan = plan_for(self.obs)
        plan.joints_rad[0, 0] += .05
        with self.assertRaisesRegex(ValueError, "velocity"):
            self.controller().run(self.obs, plan)
        plan.joints_rad[0, 0] = RIGHT[0] + .005
        with self.assertRaisesRegex(ValueError, "acceleration"):
            self.controller().run(self.obs, plan)
        with self.assertRaisesRegex(ValueError, "expired"):
            self.controller().run(replace(self.obs, received_ns=0), plan_for(self.obs))
        with self.assertRaisesRegex(ValueError, "no time to finish R8"):
            self.controller().run(replace(self.obs, received_ns=self.clock.now - 300_000_000), plan_for(self.obs))

        readouts = iter([(RIGHT, np.zeros(6))] * 5)

        def io():
            sample = next(readouts, None)
            if sample is None:
                raise ValueError("Feedback lost")
            return sample

        commands = []
        controller = self.controller(publish=commands.append, io=io)
        with self.assertRaisesRegex(ValueError, "Feedback lost"):
            controller.run(self.obs, plan_for(self.obs))
        self.assertEqual(len(commands), 2)
        with self.assertRaisesRegex(ValueError, "Session stopped"):
            controller.run(self.obs, plan_for(self.obs))
        self.assertEqual(len(commands), 2)

    def test_cancellation_lateness_and_protocol_mismatch(self):
        commands = []

        def stop_mid_wait(seconds):
            self.clock.wait(seconds)
            if commands:
                controller.stop()

        controller = self.controller(publish=commands.append, wait=stop_mid_wait)
        with self.assertRaisesRegex(ValueError, "Session stopped"):
            controller.run(self.obs, plan_for(self.obs))
        self.assertEqual(len(commands), 1)
        with self.assertRaisesRegex(ValueError, "missed its local deadline"):
            self.controller(publish=commands.append, wait=lambda seconds: self.clock.wait(seconds + .02)).run(
                self.obs, plan_for(self.obs))
        self.assertEqual(len(commands), 1)
        for wrong in (replace(plan_for(self.obs), schema_version=1), replace(plan_for(self.obs), execute=50),
                      replace(plan_for(self.obs), side="left"), replace(plan_for(self.obs), checkpoint_id="another")):
            with self.assertRaises(ValueError):
                self.controller(publish=commands.append).run(self.obs, wrong)
        self.assertEqual(len(commands), 1)

    def test_revocation_during_publication_preparation(self):
        inputs = Inputs(self.clock.read, max_age_ns=500_000_000, max_skew_ns=80, future_ns=20,
                        clock=self.clock.read)
        inputs.status = (self.clock.now, True)
        inputs.report_interlock(SimpleNamespace(data=True))
        inputs.arm()
        controller = self.controller()
        controller.commit = inputs.commit

        def prepare(_):
            inputs.report_interlock(SimpleNamespace(data=False))
            return lambda: self.fail("Command published after the local interlock revoked permission")

        controller.prepare_publish = prepare
        with self.assertRaisesRegex(ValueError, "interlock"):
            controller.run(self.obs, plan_for(self.obs))
        self.assertTrue(controller.stopped.is_set())

    def test_absolute_deadline_after_last_tick_preparation(self):
        commands = []
        controller = self.controller()
        obs = replace(self.obs, received_ns=self.clock.now - 230_000_000)

        def prepare(row):
            if len(commands) == 7:
                self.clock.wait(.008)
            return lambda: commands.append(row)

        controller.prepare_publish = prepare
        with self.assertRaisesRegex(ValueError, "expired on the robot clock"):
            controller.run(obs, plan_for(obs))
        self.assertEqual(len(commands), 7)
        self.assertTrue(controller.stopped.is_set())

    def test_tracking_feedback_updated_during_publication_preparation(self):
        inputs = Inputs(self.clock.read, max_age_ns=500_000_000, max_skew_ns=80, future_ns=20,
                        clock=self.clock.read)
        velocity = np.zeros(6)

        def publish_feedback(position):
            sec, nanosec = divmod(self.clock.now, 1_000_000_000)
            stamp = SimpleNamespace(header=SimpleNamespace(stamp=SimpleNamespace(sec=sec, nanosec=nanosec)))
            for key in (*MODEL_CAMERAS, "fr"):
                inputs.record(key, stamp, lambda _: (position, velocity))

        publish_feedback(RIGHT)
        inputs.status = (self.clock.now, True)
        inputs.report_interlock(SimpleNamespace(data=True))
        inputs.arm()
        commands = []
        controller = self.controller(io=lambda: inputs.current(execute=True))
        controller.commit = inputs.commit

        def prepare(row):
            if commands:
                divergent = RIGHT.copy()
                divergent[0] += .04
                publish_feedback(divergent)
            return lambda: commands.append(row)

        controller.prepare_publish = prepare
        with self.assertRaisesRegex(ValueError, "stopped following"):
            controller.run(self.obs, plan_for(self.obs))
        self.assertEqual(len(commands), 1)
        self.assertTrue(controller.stopped.is_set())

    def test_variable_retiming_opens_tree_gripper_inside_deadline(self):
        plan = plan_for(self.obs, "open_probability")
        plan.joints_rad[:] = RIGHT[:6]
        velocity = np.zeros(6)
        nominal = requested_waypoints(plan, plan.open_probability, RIGHT, self.limits)
        with self.assertRaisesRegex(ValueError, "requires 16 ticks"):
            retimed_targets(plan, plan.open_probability, RIGHT, velocity, self.limits, 15)
        result = retime_variable(np.vstack((RIGHT, nominal)), velocity, self.limits.lower, self.limits.upper,
                                 self.limits.max_velocity, self.limits.max_joint_acceleration, 15)
        self.assertLessEqual(result.seconds, .5)
        self.assertGreater(result.seconds, 8 / 30)
        durations = np.diff((0., *result.waypoint_times_s))
        self.assertGreater(np.ptp(durations), .001)
        peaks, _ = polynomial_peaks(*monotone_coefficients(np.vstack((RIGHT, nominal)), durations))
        self.assertLessEqual(float(np.max(peaks[:, 6] / durations)), self.limits.max_velocity[6])
        np.testing.assert_array_equal(result.targets[-1], nominal[-1])
        np.testing.assert_allclose(result.targets[:, :6], np.broadcast_to(RIGHT[:6], result.targets[:, :6].shape))
        verify_prefix(result.targets, RIGHT, velocity, self.limits)

    def test_tree_gripper_continues_a_late_latched_intent(self):
        from .piper_grip_audit import oracle_event

        event = dict(action_index=7, direction="open", width_before_mm=66.)
        result = oracle_event(event, .066, self.limits)
        self.assertIsNone(result["legacy_slew_hold"]["crossing_tick"])
        self.assertAlmostEqual(result["legacy_slew_hold"]["final_width_mm"], 66.6666666667)
        self.assertEqual(result["continued_intent"]["crossing_tick"], 9)
        self.assertAlmostEqual(result["continued_intent"]["final_width_mm"], 71.3333333333)
        self.assertIsNone(result["hold_width"]["crossing_tick"])
        self.assertAlmostEqual(result["hold_width"]["final_width_mm"], 66.)
        self.assertTrue(all(row["accepted"] for row in result.values()))

    def test_gripper_oracle_covers_all_reviewed_stack_cans_events(self):
        from .piper_grip_audit import oracle_event

        path = Path(__file__).parents[2] / "reports/cobot_grip_audit_2026-12-29/stack_cans_dev_events_with_hold.json"
        episodes = json.loads(path.read_text())["episodes"]
        events = [event for entries in episodes.values() for event in entries]
        for kind, expected_legacy in (("open", 8), ("close", 7)):
            selected = [e for e in events if e["direction"] == kind]
            self.assertEqual(len(selected), 8)
            result = [oracle_event(e, e["width_before_mm"] / 1000, self.limits) for e in selected]
            for variant, expected in (("legacy_slew_hold", expected_legacy), ("continued_intent", 8), ("hold_width", 0)):
                with self.subTest(direction=kind, variant=variant):
                    self.assertTrue(all(row[variant]["accepted"] for row in result))
                    self.assertEqual(sum(row[variant]["crossing_tick"] is not None for row in result), expected)

    def test_width_crossings_distinguish_annotation_and_feedback_anchors(self):
        from .piper_joint_summary import event_detail

        signal = [.5] * 7 + [.85] + [.01] * 8
        trace = dict(events=[dict(action_index=80, direction="open", width_before_mm=66.2,
                                  first_index=80, probabilities=signal)])
        row = dict(action_index=80, direction="open", offset=80, initial_width_mm=67.6,
                   width_before_mm=66.2, width_only_tick=7, plan_status="accepted")
        result = event_detail(row, trace, self.limits)
        self.assertEqual(result["feedback_anchor_tick"], 9)
        self.assertAlmostEqual(result["forecast_width_mm"][-1], 67.6 + 8 * 2 / 3)
        self.assertEqual(result["first_threshold_at_or_after_annotation"], 7)
        with self.assertRaisesRegex(ValueError, "disagrees"):
            event_detail(dict(row, width_only_tick=9), trace, self.limits)

    def test_premature_crossings_keep_carry_and_closing_separate(self):
        from .piper_grip_audit import PrematureWidthAudit

        audit = PrematureWidthAudit()
        goal = np.tile(RIGHT, (15, 1))
        goal[:, 6] += np.arange(1, 16) * .0005
        for offset in (8, 16, 24):
            audit.add("example", offset, RIGHT[6], goal, (10, 24), 15, settled=15)
        rows = audit.report()["crossing_windows"]
        self.assertEqual([r["offset"] + r["ticks"][0] < r["stable_hold_start"] for r in rows], [True, False])

    def test_paired_direction_keeps_neutral_and_rejected_windows_separate(self):
        from .piper_execution_audit import Metrics

        goal = np.tile(RIGHT, (8, 1))
        goal[:, 0] += .02
        opposite = np.tile(RIGHT, (8, 1))
        opposite[:, 0] -= .02
        hold = np.tile(RIGHT, (8, 1))
        scores = Metrics()
        for raw, output in ((opposite, goal), (goal, opposite), (opposite, hold), (goal, None)):
            scores.add("accepted" if output is not None else "duration", output, raw, RIGHT, goal, [], 0, True)
        paired = scores.report()["paired_direction"]
        self.assertEqual(paired["windows"], 3)
        self.assertEqual(paired["corrected"], 1)
        self.assertEqual(paired["spoiled"], 1)
        self.assertEqual(paired["transitions"]["opposite_to_neutral"], 1)

    def test_optimized_prefix_can_continue_and_checks_room_to_brake(self):
        from .piper_execution_optimizer import optimized_prefix

        velocity = np.array([.10, 0, 0, 0, 0, 0])
        reference = np.tile(RIGHT, (15, 1))
        reference[:, 0] += .025
        output = optimized_prefix(reference, RIGHT, velocity, self.limits)
        verify_prefix(output, RIGHT, velocity, self.limits)
        self.assertGreater(output[0, 0] - RIGHT[0], .10 / 30)
        self.assertAlmostEqual(output[-1, 0], reference[-1, 0], places=5)

        near_limit = RIGHT.copy()
        near_limit[0] = self.limits.upper[0] - .003
        with self.assertRaisesRegex(MotionRejected, "braking trajectory"):
            optimized_prefix(reference, near_limit, velocity, self.limits)

    def test_optimized_prefix_handles_position_velocity_and_width_saturation(self):
        from .piper_execution_optimizer import optimized_prefix

        velocity = np.array([.18, 0, 0, 0, 0, 0])
        reference = np.tile(RIGHT, (15, 1))
        reference[:, 0] += .4
        reference[:, 1] = -.5
        reference[:, 6] = .15
        output = optimized_prefix(reference, RIGHT, velocity, self.limits)
        self.assertGreater(output[-1, 0] - RIGHT[0], .04)
        self.assertAlmostEqual(output[-1, 6], RIGHT[6] + .02 * .5)
        verify_prefix(output, RIGHT, velocity, self.limits)

    def test_triangular_profile_reaches_goal_that_variable_cubic_rejects(self):
        goal = RIGHT.copy()
        goal[0] += .025
        with self.assertRaisesRegex(MotionRejected, "requires 17 ticks"):
            retime_variable(np.vstack((RIGHT, goal)), np.zeros(6), self.limits.lower, self.limits.upper,
                            self.limits.max_velocity, self.limits.max_joint_acceleration, 15)
        time = np.arange(1, 16) / 30
        prefix = np.tile(RIGHT, (15, 1))
        prefix[:, 0] += np.where(time <= .25, .2 * time**2, .025 - .2 * (.5 - time)**2)
        np.testing.assert_array_equal(prefix[-1], goal)
        verify_prefix(prefix, RIGHT, np.zeros(6), self.limits)

    def test_retiming_shares_waypoint_ticks_and_respects_both_dynamic_limits(self):
        plan = plan_for(self.obs)
        plan.joints_rad[:8, 0] += np.linspace(.01, .05, 8)
        plan.grip_width_m[:8] = np.linspace(.041, .045, 8)
        velocity = np.array([.07, 0, 0, 0, 0, 0])
        result = retimed_targets(plan, plan.grip_width_m, RIGHT, velocity, self.limits, 300)
        expected = np.column_stack((plan.joints_rad[:8], plan.grip_width_m[:8]))
        np.testing.assert_array_equal(result.targets[np.asarray(result.waypoint_ticks) - 1], expected)
        self.assertGreater(result.brake_ticks, 0)
        self.assertGreater(result.seconds, 8 / 30)
        verify_prefix(result.targets, RIGHT, velocity, self.limits)
        variable = retime_variable(np.vstack((RIGHT, expected)), velocity, self.limits.lower, self.limits.upper,
                                   self.limits.max_velocity, self.limits.max_joint_acceleration, 300)
        self.assertGreater(variable.brake_ticks, 0)
        self.assertLess(variable.seconds, result.seconds)
        np.testing.assert_array_equal(variable.targets[-1], expected[-1])
        verify_prefix(variable.targets, RIGHT, velocity, self.limits)
        with self.assertRaisesRegex(ValueError, "requires .* ticks"):
            retimed_targets(plan, plan.grip_width_m, RIGHT, velocity, self.limits, 8)
        plan.joints_rad[-1, 0] = 10
        with self.assertRaisesRegex(ValueError, "Raw BAR plan"):
            retimed_targets(plan, plan.grip_width_m, RIGHT, velocity, self.limits, 300)

    def test_ros_images_joints_and_driver_publication(self):
        padded = np.zeros((480, 640 * 3 + 4), dtype=np.uint8)
        padded[0, :3] = [3, 2, 1]
        msg = SimpleNamespace(height=480, width=640, encoding="bgr8", step=640*3+4, data=padded.tobytes())
        self.assertEqual(decode_image(msg)[0, 0].tolist(), [1, 2, 3])
        joints = SimpleNamespace(name=ROS_JOINTS[::-1], position=list(range(6, -1, -1)), velocity=[])
        np.testing.assert_array_equal(decode_joints(joints)[0], np.arange(7))

        node = SimpleNamespace(create_publisher=lambda *args: self.fail("Dry-run created a command publisher"))
        self.assertIsNone(command_output(node, False, None, self.limits))
        messages = []
        publisher = SimpleNamespace(get_subscription_count=lambda: 1, publish=messages.append)
        topic_counts = iter((0, 1, 2))

        def make_publisher(message_type, topic, depth):
            self.assertEqual((topic, depth), (COMMAND_TOPIC, 1))
            return publisher

        status = SimpleNamespace(node_name="piper", node_namespace="/fr", topic_type="piper_msgs/msg/PiperStatusMsg")
        subscriber = SimpleNamespace(node_name="piper", node_namespace="/fr", topic_type="sensor_msgs/msg/JointState")
        node = SimpleNamespace(count_publishers=lambda topic: next(topic_counts), create_publisher=make_publisher,
                               get_publishers_info_by_topic=lambda topic: [status],
                               get_subscriptions_info_by_topic=lambda topic: [subscriber],
                               get_service_names_and_types=lambda: [],
                               get_clock=lambda: SimpleNamespace(now=lambda: SimpleNamespace(to_msg=lambda: 7)))
        prepare = command_output(node, True, lambda: SimpleNamespace(header=SimpleNamespace()), self.limits)
        dispatch = prepare(RIGHT)
        self.assertEqual(messages, [])
        dispatch()
        with self.assertRaisesRegex(ValueError, "competing"):
            prepare(RIGHT)
        self.assertEqual(len(messages), 1)
        self.assertEqual(messages[0].position, RIGHT.tolist())
        self.assertEqual(messages[0].velocity[-1], 30.)
        self.assertEqual(messages[0].effort[-1], 1.)

        node.get_service_names_and_types = lambda: [("/fr/driver_command", ["motion_interfaces/srv/DriverCommand"])]
        self.assertEqual(driver_contract(node)["variant"], "ambiguous")
        node.get_subscriptions_info_by_topic = lambda topic: []
        report = driver_contract(node)
        self.assertEqual(report["variant"], "driver_command_service")
        self.assertFalse(report["can_publish_v3"])
        node.get_service_names_and_types = lambda: []
        replace_subscriber = SimpleNamespace(node_name="other_arm", node_namespace="/fr",
                                             topic_type="sensor_msgs/msg/JointState")
        node.get_subscriptions_info_by_topic = lambda topic: [subscriber, replace_subscriber]
        self.assertEqual(driver_contract(node)["variant"], "ambiguous")

    def test_sensor_duplicates_do_not_refresh_and_interlock_cannot_rearm(self):
        inputs = Inputs(self.clock.read, max_age_ns=150, max_skew_ns=80, future_ns=20, clock=self.clock.read)
        msg = SimpleNamespace(header=SimpleNamespace(stamp=SimpleNamespace(sec=1, nanosec=0)))
        for key in (*MODEL_CAMERAS, "fr"):
            value = np.zeros(IMAGE_SHAPE, np.uint8) if key in MODEL_CAMERAS else (RIGHT, np.zeros(6))
            inputs.record(key, msg, lambda _: value)
        obs = inputs.snapshot("session", 1, TASK, ())
        with self.assertRaisesRegex(ValueError, "new frame"):
            inputs.snapshot("session", 2, TASK, obs.source_stamps_ns)
        self.clock.now += 151
        inputs.record("fr", msg, lambda _: (RIGHT, np.zeros(6)))
        with self.assertRaisesRegex(ValueError, "Stale"):
            inputs.current(execute=False)

        inputs.status = (self.clock.now, True)
        inputs.report_interlock(SimpleNamespace(data=True))
        inputs.arm()
        inputs.report_interlock(SimpleNamespace(data=False))
        inputs.report_interlock(SimpleNamespace(data=True))
        with self.assertRaisesRegex(ValueError, "interlock"):
            inputs.arm()

    def test_replan_uses_post_dispatch_capture_and_measured_position(self):
        inputs = Inputs(self.clock.read, max_age_ns=150_000_000, max_skew_ns=80_000_000,
                        future_ns=20_000_000, clock=self.clock.read)
        pixels = np.zeros(IMAGE_SHAPE, np.uint8)
        commands = []
        streams = (*MODEL_CAMERAS, "fr")

        def feedback(stamp, position=RIGHT, keys=streams):
            seconds, nanoseconds = divmod(stamp, 1_000_000_000)
            msg = SimpleNamespace(header=SimpleNamespace(stamp=SimpleNamespace(sec=seconds, nanosec=nanoseconds)))
            for key in keys:
                value = pixels if key in MODEL_CAMERAS else (position, np.zeros(6))
                inputs.record(key, msg, lambda _: value)
            inputs.status = (self.clock.now, True)
            inputs.report_interlock(SimpleNamespace(data=True))

        def wait(seconds):
            self.clock.wait(seconds)
            feedback(self.clock.now - 2, commands[-1] if commands else RIGHT)

        feedback(self.clock.now)
        inputs.arm()
        first = inputs.snapshot("session", 1, TASK, ())
        controller = self.controller(publish=lambda q: commands.append(q.copy()),
                                     io=lambda: inputs.current(execute=True), timing="projected", wait=wait)
        controller.commit = inputs.commit
        first_plan = plan_for(first)
        first_plan.joints_rad[:, 0] += .06
        result = controller.run(first, first_plan)
        sent_ros, _ = inputs.last_dispatch
        self.clock.now += 10_000_000
        # All messages can have a newer stamp than the first RPC and still
        # describe the scene before the final command was sent.
        feedback(sent_ros - 1, commands[-2])
        with self.assertRaisesRegex(AwaitingFrame, "after the last dispatched command"):
            inputs.snapshot("session", 2, TASK, first.source_stamps_ns)
        feedback(self.clock.now, result[-1], keys=streams[:-1])
        with self.assertRaises(AwaitingFrame):
            inputs.snapshot("session", 2, TASK, first.source_stamps_ns)
        feedback(self.clock.now, result[-1])
        second = inputs.snapshot("session", 2, TASK, first.source_stamps_ns)
        self.assertGreater(min(second.source_stamps_ns), sent_ros)
        np.testing.assert_allclose(second.state, result[-1], atol=1e-7)
        second_plan = replace(first_plan, observation_id=2, plan_id=2)
        second_prefix = controller.run(second, second_plan)
        self.assertEqual(len(commands), 16)
        self.assertGreater(second_prefix[-1, 0], result[-1, 0])

    def test_projector_warmup_uses_r8_without_robot_io(self):
        with patch("experiments.real_robot.piper_control.load_projector") as load:
            warm_projector(self.limits)
            project = load.return_value
            goal, state, velocity, limits = project.call_args.args
            self.assertIs(limits, self.limits)
            self.assertEqual(goal.shape, (8, 7))
            self.assertTrue(np.all(state > self.limits.lower) and np.all(state < self.limits.upper))
            np.testing.assert_array_equal(velocity, np.zeros(6))
            self.assertEqual(project.call_args.kwargs, dict(end_at_rest=True))

    def test_server_warmup_uses_a_disposable_observation(self):
        from .piper_rpc import warm_candidate

        class Predictor:
            digest = "checkpoint"
            grip_mode = "width_m"
            bar_config = {"state_center": RIGHT.tolist()}

            def __call__(self, obs):
                self.sample = obs
                return plan_for(obs)

        policy = Predictor()
        self.assertGreaterEqual(warm_candidate(policy, TASK), 0.)
        self.assertEqual(policy.sample.session_id, "server-warmup")
        self.assertEqual(policy.sample.images.shape, (2, *IMAGE_SHAPE))
        np.testing.assert_array_equal(policy.sample.state, RIGHT.astype(np.float32))

    def test_rpc_rejects_legacy_state_and_requires_right_capture_stamp(self):
        from .piper_rpc import decode_observation, encode_observation

        encoded = encode_observation(self.obs)
        self.assertEqual(encoded.right_joint_stamp_ns, self.obs.source_stamps_ns[-1])
        np.testing.assert_array_equal(decode_observation(encoded).state, self.obs.state)
        for obs in (replace(self.obs, state=np.zeros(14, np.float32)),
                    replace(self.obs, source_stamps_ns=(101, 102, 103, 104))):
            with self.subTest(), self.assertRaises(ValueError):
                encode_observation(obs)
        for field, value in (("schema_version", 2), ("right_joint_stamp_ns", 0)):
            broken = type(encoded)()
            broken.CopyFrom(encoded)
            setattr(broken, field, value)
            with self.subTest(field=field), self.assertRaises(ValueError):
                decode_observation(broken)
        encoded.state.extend([0.] * 7)
        with self.assertRaises(ValueError):
            decode_observation(encoded)

    def test_loopback_rpc_round_trip(self):
        try:
            import grpc
            from concurrent.futures import ThreadPoolExecutor
            from .piper_rpc import OPTIONS, PolicyClient, PolicyService, rpc
        except ModuleNotFoundError as exc:
            self.skipTest(f"Generate V3 bindings and install RPC dependencies: {exc.name}")

        class Predict:
            digest = "checkpoint"
            grip_mode = "width_m"
            manifest = {}

            def __call__(self, obs):
                if obs.observation_id == 2:
                    raise RuntimeError("RPC fixture failure")
                plan = replace(plan_for(obs), plan_id=obs.observation_id + 1)
                if obs.observation_id == 0:
                    plan.joints_rad[-1, 0] = 10
                return plan

        token = "fixture_token_" * 3
        server = grpc.server(ThreadPoolExecutor(max_workers=2), options=OPTIONS)
        rpc.add_PolicyServicer_to_server(PolicyService(Predict(), task=TASK, policy="bar", stage=None,
                                                      depth=None, token=token), server)
        port = server.add_insecure_port("127.0.0.1:0")
        server.start()
        self.addCleanup(lambda: server.stop(0).wait())
        with self.subTest(valid_token=True):
            client = PolicyClient(port, token)
            try:
                self.assertEqual(client.info(2).checkpoint_id, "checkpoint")
                plan, _ = client.predict(self.obs, 2)
                self.assertEqual(self.controller().run(self.obs, plan).shape, (8, 7))
            finally:
                client.close()
        try:
            client = PolicyClient(port, "wrong")
            with self.assertRaises(grpc.RpcError) as caught:
                client.info(2)
            self.assertEqual(caught.exception.code(), grpc.StatusCode.UNAUTHENTICATED)
        finally:
            client.close()

        callbacks = {}
        stop = threading.Event()

        def subscribe(message_type, topic, callback, qos):
            self.assertIn(topic, (*CAMERA_TOPICS, JOINT_TOPIC))
            callbacks[topic] = callback

        def spin(node):
            pixels = bytes(480 * 1920)
            while not stop.is_set():
                seconds, nanoseconds = divmod(time_ns(), 1_000_000_000)
                header = SimpleNamespace(stamp=SimpleNamespace(sec=seconds, nanosec=nanoseconds))
                image = SimpleNamespace(header=header, encoding="rgb8", width=640, height=480,
                                        step=1920, data=pixels)
                joints = SimpleNamespace(header=header, name=ROS_JOINTS, position=RIGHT.tolist(), velocity=[0.] * 7)
                for topic in CAMERA_TOPICS:
                    callbacks[topic](image)
                callbacks[JOINT_TOPIC](joints)
                stop.wait(.015)

        node = SimpleNamespace(create_subscription=subscribe, destroy_node=lambda: None,
                               get_clock=lambda: SimpleNamespace(now=lambda: SimpleNamespace(nanoseconds=time_ns())),
                               create_publisher=lambda *args: self.fail("Observe created a command publisher"),
                               create_client=lambda *args: self.fail("Observe created a hardware service client"))
        modules = {
            "rclpy": SimpleNamespace(init=lambda **_: None, spin=spin, ok=lambda: not stop.is_set(),
                                     create_node=lambda *_, **__: node, try_shutdown=stop.set),
            "rclpy.qos": SimpleNamespace(qos_profile_sensor_data=object()),
            "rclpy.signals": SimpleNamespace(SignalHandlerOptions=SimpleNamespace(NO=0)),
            "sensor_msgs": SimpleNamespace(),
            "sensor_msgs.msg": SimpleNamespace(Image=object(), JointState=object()),
        }
        with TemporaryDirectory() as directory:
            from .stack_trials import Trial

            path = Path(directory) / "token"
            path.write_text(token)
            args = SimpleNamespace(port=port, token_file=path, rpc_timeout_s=2, task=TASK, policy="bar",
                                   checkpoint="checkpoint", stage=None, depth=None, session_timeout_s=4,
                                   sensor_age_ms=2000, skew_ms=80, execute=False, cycles=3,
                                   plan_age_ms=3000, tick_lateness_ms=15, timing="raw")
            for timing in ("raw", "retimed"):
                stop.clear()
                args.timing = timing
                with self.subTest(timing=timing):
                    with patch.dict("sys.modules", modules), redirect_stdout(StringIO()) as output:
                        with self.assertRaises(grpc.RpcError), \
                                Trial(Path(directory), "BAR", "observe", {}) as trial:
                            run_session(args, self.limits, trial)
                    events = [json.loads(line) for line in output.getvalue().splitlines()]
                    rejected = [e for e in events if e["event"] == "dry_run_rejected"]
                    validated = [e for e in events if e["event"] == "dry_run_validated"]
                    self.assertEqual([e["plan_id"] for e in rejected], [1])
                    self.assertEqual(rejected[0]["reason"], "bounds")
                    self.assertEqual([e["plan_id"] for e in validated], [2])
                    self.assertEqual(validated[0]["timing"], timing)
                    self.assertEqual([e["commands_published"] for e in rejected + validated], [0, 0])
                    events = [json.loads(line) for line in (trial.path / "events.jsonl").read_text().splitlines()]
                    self.assertTrue(any(e["kind"] == "prediction" and e["fields"]["plan_joints"] for e in events))
                    self.assertEqual({e["camera"] for e in events if e["kind"] == "frame"}, set(MODEL_CAMERAS))
                    self.assertFalse(any(e["kind"] == "published" for e in events))
