"""Regression coverage for dev verification and width-derived grip candidates."""

import unittest

import numpy as np

from .grip_labels import Calibration, manual_review, phase_candidates
from .verify_codec import assert_replay_matches


def episode_actions(widths):
    action = np.zeros((len(widths), 7), dtype=np.float32)
    action[:, 0] = np.linspace(0, 1, len(widths))
    action[:, 6] = np.asarray(widths) / 1000
    return action


class CodecAuditTests(unittest.TestCase):
    def test_reconstruction_verification_requires_exact_usage(self):
        archive = dict(valid_prefix_commands=100, unique_codes=[32, 21, 12],
                       prefix_mae=[.1] * 7, prefix_rmse=[.2] * 7)
        assert_replay_matches(archive, archive)
        with self.assertRaisesRegex(ValueError, "unique_codes"):
            assert_replay_matches(archive | {"unique_codes": [31, 21, 12]}, archive)
        with self.assertRaises(AssertionError):
            assert_replay_matches(archive | {"prefix_mae": [.11] * 7}, archive)

    def test_moving_hold_is_bracketed_by_open_approach_and_release(self):
        action = episode_actions([0] * 20 + [86] * 40 + [66] * 80 + [89] * 40)
        labels, report = phase_candidates(action, Calibration())
        self.assertIsNone(report["reason"])
        self.assertEqual(labels[[0, 30, 80, 155]].tolist(), [-1, 1, -1, 1])
        self.assertEqual(labels[[20, 60, 140]].tolist(), [0, 0, 0])
        self.assertIn("closing_candidate", report["phases"])
        self.assertIn("release_candidate", report["phases"])

    def test_unbracketed_stable_width_is_not_called_a_grasp(self):
        action = episode_actions([86] * 30 + [66] * 80)
        labels, report = phase_candidates(action, Calibration())
        self.assertFalse(labels.any())
        self.assertIsNotNone(report["reason"])
        self.assertEqual(manual_review(labels, [dict(start=5, stop=10, label=1)]), 5)
        self.assertTrue((labels[5:10] == 1).all())
        with self.assertRaisesRegex(ValueError, "overlapping"):
            manual_review(labels, [dict(start=5, stop=10, label=-1), dict(start=8, stop=11, label=0)])


if __name__ == "__main__":
    unittest.main()
