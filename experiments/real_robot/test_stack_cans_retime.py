"""Regressions for the numeric teacher with the existing right-arm limits."""
import json
import unittest

import numpy as np

from .piper_control import Limits, verify_prefix
from .piper_trajectory import MotionRejected
from .protocol import EXECUTE, HORIZON
from .stack_cans_retime import PROFILE, make_teacher


class StackCansRetimeTests(unittest.TestCase):
    def setUp(self):
        self.limits = Limits.from_mapping(json.loads(PROFILE.read_text()))
        nominal = np.array([0, .1, -.2, 0, 0, 0., 0.])
        self.qpos = np.broadcast_to(nominal, (32, 7)).copy()
        self.qpos[4:22, 1] += np.linspace(0, .06, 18)
        self.qpos[22:, 1] += .06
        self.qpos[5:11, 6] = np.linspace(0, .04, 6)
        self.qpos[11:16, 6] = .04
        self.qpos[16:22, 6] = .025
        self.qpos[22:, 6] = .04
        self.events = {"first_open": 5, "close": 16, "release": 22}
        self.intent = np.r_[np.full(5, -1), np.ones(11), np.full(6, -1), np.ones(10)]

    def test_preserves_initial_state_and_retimes_all_events(self):
        result = make_teacher(self.qpos, self.intent, self.events, self.limits)
        np.testing.assert_array_equal(result.states[0], self.qpos[0])
        self.assertEqual(result.rgb_frame[0], 0)
        self.assertEqual(result.rgb_frame[-1], len(self.qpos)-1)
        self.assertTrue(np.all(np.diff(result.source_position) > 0))
        self.assertTrue(np.all(result.rgb_frame <= result.source_position + 1e-9))
        self.assertEqual(len(result.intent) % EXECUTE, 0)
        for start in range(0, len(result.intent), EXECUTE):
            verify_prefix(result.states[start+1:start+EXECUTE+1], result.states[start], np.zeros(6), self.limits)
        for (name, source_idx), expected in zip(self.events.items(), (1, -1, 1), strict=True):
            tick = result.event_tick[name]
            self.assertEqual(result.intent[tick], expected)
            self.assertLessEqual(result.source_position[tick], source_idx)
            self.assertGreater(result.source_position[tick+1], source_idx)
        self.assertGreater(result.states[-1, 1] - result.states[0, 1], .05)

    def test_window_stays_within_episode_and_anchors_delta(self):
        result = make_teacher(self.qpos, self.intent, self.events, self.limits)
        start = len(result.intent)-EXECUTE
        window = result.window(start)
        self.assertEqual(window["target"].shape, (HORIZON, 7))
        np.testing.assert_array_equal(window["intent"][EXECUTE:], 0)
        np.testing.assert_array_equal(window["valid"], np.arange(HORIZON) < EXECUTE)
        np.testing.assert_allclose(window["state"][:6] + window["delta"], window["target"][:, :6])
        np.testing.assert_array_equal(window["target"][-1], result.states[-1])

    def test_does_not_zero_invalid_raw_start(self):
        self.qpos[0, 6] = -.0003
        with self.assertRaises(MotionRejected) as caught:
            make_teacher(self.qpos, self.intent, self.events, self.limits)
        self.assertEqual(caught.exception.reason, "start_bounds")

    def test_refuses_missing_release_or_inconsistent_label(self):
        with self.assertRaises(MotionRejected) as caught:
            make_teacher(self.qpos, self.intent, self.events | {"release": None}, self.limits)
        self.assertEqual(caught.exception.reason, "event_unreviewed")
        self.intent[5] = 0
        with self.assertRaises(MotionRejected) as caught:
            make_teacher(self.qpos, self.intent, self.events, self.limits)
        self.assertEqual(caught.exception.reason, "event_label")
