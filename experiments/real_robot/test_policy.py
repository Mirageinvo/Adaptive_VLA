"""Check PiPER shapes, early exits and masked losses on the small BAR fixture."""

import copy
from dataclasses import replace
import unittest
from unittest.mock import patch

import numpy as np
import torch

import k26_model
import k34_model

from .policy import decode_tree, make_tree, tree_loss
from .data import MODEL_CAMERAS
from .observe import Observation, ObservationRunner, Plan
from .offline import timing_summary
from .tree import losses


class PolicyTests(unittest.TestCase):
    def test_grip_switch_timing_uses_ordered_prefixes_and_skips_jitter(self):
        probability = np.ones(40)
        probability[4] = 0
        probability[11:28] = 0
        rows = [{"grip": probability[i:i + 8]} for i in range(0, len(probability), 8)]
        events = [{"action_index": 8, "direction": "close"},
                  {"action_index": 30, "direction": "open"},
                  {"action_index": 38, "direction": "close"}]
        score = timing_summary({"fixture": rows}, {"fixture": events})
        self.assertEqual([x["offset_commands"] for x in score["per_episode"]["fixture"]], [3, -2, None])
        self.assertEqual(score["by_direction"]["close"]["missed_in_tolerance"], 1)
        self.assertEqual(score["by_direction"]["close"]["mean_absolute_ms"], 100)
        self.assertAlmostEqual(score["by_direction"]["open"]["median_signed_ms"], -2000 / 30)

    def test_width_grip_events_and_audited_hold(self):
        width = np.full(50, .090)
        width[8:22] = .066
        width[22:] = .080
        target = np.full_like(width, .066)
        rows = [{"grip_width_prediction": width[i:i + 8], "grip_width_target": target[i:i + 8]}
                for i in range(0, len(width), 8)]
        events = [{"action_index": 8, "direction": "close"}, {"action_index": 38, "direction": "open"}]
        score = timing_summary({"fixture": rows}, {"fixture": events}, mode="width_m",
                               hold_intervals={"fixture": [16, 33]})
        self.assertEqual(score["by_direction"]["close"]["median_signed_commands"], 0)
        self.assertEqual(score["by_direction"]["open"]["missed_in_tolerance"], 1)
        self.assertEqual(score["premature_release"], {"episodes": 1, "reviewed_episodes": 1})
        self.assertEqual(score["hold_consistency"]["reviewed_commands"], 17)
        self.assertEqual(score["hold_consistency"]["consistent_commands"], 6)

    def test_observation_only_prefix_and_rejections(self):
        task = "pick_place_green_beans"
        observation = Observation("demo", 0, task, 0, MODEL_CAMERAS,
                                  np.zeros((2, 480, 640, 3), np.uint8), np.zeros(14, np.float32))
        plan = Plan("demo", 0, task, "fixture", 0,
                    np.arange(120, dtype=np.float32).reshape(20, 6), np.linspace(0, 1, 20))
        runner = ObservationRunner(lambda obs: plan, session_id="demo", task=task,
                                   checkpoint_id="fixture", max_age_ns=10, clock=lambda: 1)
        joints, opening = runner.run(observation)
        np.testing.assert_array_equal(joints, plan.joints_rad[:8])
        np.testing.assert_array_equal(opening, plan.open_probability[:8])
        with self.assertRaisesRegex(ValueError, "duplicate"):
            runner.run(observation)
        self.assertEqual(len(runner.predictions), 1)

        for invalid in (replace(plan, side="left"), replace(plan, horizon=50),
                        replace(plan, checkpoint_id="other"),
                        replace(plan, joints_rad=np.full((20, 6), np.nan))):
            runner = ObservationRunner(lambda obs: invalid, session_id="demo", task=task,
                                       checkpoint_id="fixture", max_age_ns=10, clock=lambda: 1)
            with self.assertRaises(ValueError):
                runner.run(observation)
            self.assertEqual(runner.predictions, [])

        ticks = iter([1, 15])
        runner = ObservationRunner(lambda obs: plan, session_id="demo", task=task,
                                   checkpoint_id="fixture", max_age_ns=10, clock=lambda: next(ticks))
        with self.assertRaisesRegex(ValueError, "arrived after"):
            runner.run(observation)
        self.assertEqual(runner.predictions, [])

    def test_piper_early_exits_and_masked_targets(self):
        bar = k26_model.fake_bar(torch)
        center = np.linspace(-1, 1, 14, dtype=np.float32)
        scale = np.linspace(0.1, 1, 14, dtype=np.float32)
        source = make_tree(copy.deepcopy(bar), center, scale, seed=101, checkpoint=False).eval()
        model = make_tree(bar, center, scale, seed=101, joint=True, parent_state=source.state_dict(),
                          checkpoint=False).eval()
        state = torch.ones(2, 14)
        inputs = k26_model.fake_batch(torch, B=2)
        with torch.no_grad():
            reference = source(inputs, 1, state)
            for depth in (8, 16, 24):
                output = model(inputs, 1, state, exit_depth=depth)
                self.assertFalse(k34_model.counters_problems("parents_attn24", model.counters, depth))
                self.assertEqual(decode_tree(output, [0] * 6, [1] * 6)["joints_rad"].shape, (2, 20, 6))
            torch.testing.assert_close(reference["arm"], output["arm"], atol=0, rtol=0)
            torch.testing.assert_close(reference["grip_logit"], output["grip_logit"], atol=0, rtol=0)
        target = torch.ones(2, 20, 7)
        valid = torch.arange(20)[None].expand(2, -1) < 8
        labels = -valid.float()
        before = tree_loss(output, target, valid, labels, [0] * 6, [1] * 6)
        target[~valid] = 500
        after = tree_loss(output, target, valid, labels, [0] * 6, [1] * 6)
        torch.testing.assert_close(before[0], after[0], atol=0, rtol=0)
        torch.testing.assert_close(before[0], before[1] + 0.1 * before[2])

        rows = [dict(target=y.numpy(), valid=v.numpy(), start=0, episode_sha256="fixture")
                for y, v in zip(target, valid, strict=True)]
        config = dict(action_center=[0] * 7, action_scale=[1] * 7)
        with patch("experiments.real_robot.tree.model_inputs", return_value=(inputs, state)), torch.no_grad():
            for depths in ((24,), (8, 16), (8, 16, 24)):
                value = losses(model, None, rows, config, {"fixture": [-1] * 8},
                               torch.device("cpu"), torch.float32, depths)
                self.assertEqual(value.shape, (len(depths),))
                self.assertTrue(torch.isfinite(value).all())


if __name__ == "__main__":
    unittest.main()
