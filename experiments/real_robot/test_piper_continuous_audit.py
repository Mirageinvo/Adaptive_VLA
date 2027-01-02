"""Offline moving hand-off regressions with the existing arm limits."""
import json
from pathlib import Path
import unittest

import numpy as np

from .piper_continuous_audit import project_handoff
from .piper_control import Limits, TICK_NS, verify_prefix
from .piper_execution_optimizer import optimized_prefix
from .piper_trajectory import MotionRejected
from .protocol import EXECUTE


class ContinuousAuditTests(unittest.TestCase):
    def setUp(self):
        self.limits = Limits.from_mapping(json.loads(Path(__file__).with_name("piper_dry_run_limits.json").read_text()))
        self.q = .5*(self.limits.lower+self.limits.upper)
        goal = self.q.copy()
        goal[0] += np.deg2rad(15)
        self.reference = np.broadcast_to(goal, (EXECUTE, 7)).copy()

    def test_zero_budget_for_tail_matches_current_stop_profile(self):
        expected = optimized_prefix(self.reference, self.q, np.zeros(6), self.limits, end_at_rest=True)
        plan = project_handoff(self.reference, self.q, np.zeros(6), self.limits, EXECUTE*TICK_NS)
        np.testing.assert_allclose(plan.prefix, expected, atol=1e-12)
        self.assertEqual(len(plan.braking), 0)
        np.testing.assert_allclose(plan.end_velocity, 0., atol=1e-10)

    def test_future_braking_is_reserved_before_a_move_is_eligible(self):
        with self.assertRaises(MotionRejected) as caught:
            project_handoff(self.reference, self.q, np.zeros(6), self.limits, EXECUTE*TICK_NS-1)
        self.assertEqual(caught.exception.reason, "deadline")
        self.reference[:,0] = self.limits.upper[0]+.01
        with self.assertRaises(MotionRejected) as caught:
            project_handoff(self.reference, self.q, np.zeros(6), self.limits, (EXECUTE+3)*TICK_NS)
        self.assertEqual(caught.exception.reason, "bounds")

    def test_carried_velocity_can_move_further_with_checked_tail(self):
        zero = np.zeros(6)
        budget = (EXECUTE+3)*TICK_NS
        first = project_handoff(self.reference, self.q, zero, self.limits, budget)
        self.assertGreater(first.end_velocity[0], 0)
        self.assertEqual(len(first.braking), 3)
        np.testing.assert_allclose(first.braking[:,6], first.prefix[-1,6])
        second = project_handoff(self.reference, first.prefix[-1], first.end_velocity, self.limits, budget)
        joined = np.vstack((first.prefix, second.prefix, second.braking, second.braking[-1]))
        verify_prefix(joined, self.q, zero, self.limits)
        self.assertGreater(second.prefix[-1,0]-first.prefix[-1,0], first.prefix[-1,0]-self.q[0])
