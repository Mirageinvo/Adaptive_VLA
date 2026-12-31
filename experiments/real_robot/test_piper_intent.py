"""CPU controls for recorded gripper analysis. No checkpoint, robot or ROS required."""
from types import SimpleNamespace
from unittest import TestCase
from unittest.mock import patch

import numpy as np

from . import piper_width_probe as width
from .piper_intent_analysis import aligned, labels_summary, replay, threshold
from .piper_intent_labels import summarize
from .piper_intent_probe import modified_inputs


class IntentTests(TestCase):
    def test_replanning_uses_the_new_frame_and_trims_at_end(self):
        plans = np.zeros((19, 20))
        plans[0, 8] = .02
        plans[8, 0] = .94
        plans[16, :3] = [.8, .9, .7]
        for rate in (1, 2, 4, 8):
            result = replay(plans, rate)
            self.assertEqual(len(result), 19)
            self.assertEqual(result[8], .94)
            np.testing.assert_array_equal(result, [plans[i-i % rate, i % rate] for i in range(19)])
        self.assertFalse(threshold(plans[0, 8], "open"))
        self.assertTrue(threshold(plans[8, 0], "open"))

    def test_same_target_uses_diagonal_not_column(self):
        oracle = np.arange(61)[:, None] + np.arange(20)
        np.testing.assert_array_equal(aligned(oracle, 28), np.full(20, 28))
        with self.assertRaises(ValueError):
            aligned(oracle, 10)

    def test_two_independent_state_paths_keep_all_other_inputs(self):
        state = np.arange(14, dtype=np.float32)
        row = {"state": state, "images": object()}
        for path in ("both", "prompt", "projection"):
            prompt, projected = modified_inputs(row, .05, path)
            self.assertIs(prompt["images"], row["images"])
            self.assertAlmostEqual(prompt["state"][-1], 13 if path == "projection" else .05)
            self.assertAlmostEqual(projected[-1], 13 if path == "prompt" else .05)
            for values in (prompt["state"], projected):
                np.testing.assert_array_equal(values[:-1], state[:-1])
        np.testing.assert_array_equal(state, np.arange(14))

    def test_intervention_controls_and_bounds(self):
        def sample(t):
            return dict(start=t, images=t, state=np.array([t] * 13 + [.0995 if t == 24 else .065], np.float32))

        def predict(policy, row, projection):
            return row["images"], row["state"][1], row["state"][-1], projection[-1]

        limits = SimpleNamespace(lower=[0.]*7, upper=[.1]*7)
        with patch.object(width, "predict", side_effect=predict):
            z = width.intervene(None, sample, [dict(action_index=27, direction="close")], limits)
        self.assertNotIn("close_start_both_1", z)
        self.assertIn("close_start_both_-5", z)
        np.testing.assert_allclose(z["close_mix_101"], [32, 24, .065, .065])
        np.testing.assert_allclose(z["close_width_fixed_3"], [30, 30, .0995, .0995])
        np.testing.assert_allclose(z["close_rgb_only_3"], [30, 24, .0995, .0995])
        self.assertEqual(z["close_start_zero"], z["close_mix_000"])
        self.assertEqual(z["close_next_zero"], z["close_mix_111"])

    def test_masked_previous_command_still_supervises_future_onset(self):
        y = [-1]*26 + [0]*4 + [1]*26 + [0]*4 + [-1]*30
        row = dict(file="x", labels=y)
        events = [dict(action_index=30, direction="open"), dict(action_index=60, direction="close")]
        s = labels_summary([row], {"x": dict(accepted_events=events)})
        for k in ("open", "close"):
            self.assertEqual(s[k]["pre4"]["unknown"], 4)
            self.assertEqual(s[k]["onset"]["target"], 1)
            self.assertEqual(s[k]["with_correct_onset"], 19)
            self.assertEqual(s[k]["with_both_signs"], 15)

    def test_proxy_does_not_silently_pick_an_ambiguous_event(self):
        row = dict(file="x", sha256="xyz", labels=[0]*21+[1]*20)
        hashes = dict(split_sha256="a", labels_sha256="b")
        detected = dict(**hashes, report_sha256="c", episodes={
            "x": dict(sha256="xyz", candidates={"open": [17], "close": [10, 11]})})
        s = summarize(dict(**hashes, train=[row], dev=[]), {}, detected)["train_unreviewed"]
        self.assertEqual(s["open"]["median_steps_to_target"], 4)
        self.assertEqual(s["close"]["selected"], 0)
        self.assertEqual(s["close"]["excluded"]["multiple"], 1)
        detected["episodes"]["x"]["all_changes"] = [[8, "open"], [12, "close"], [18, "open"]]
        block = summarize(dict(**hashes, train=[row], dev=[]), {}, detected, unbounded=True)["train_unreviewed"]
        self.assertEqual(block["open"]["median_steps_to_target"], 3)
