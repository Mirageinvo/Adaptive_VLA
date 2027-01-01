"""Check PiPER shapes, early exits and masked losses on the small BAR fixture."""

import ast
import copy
from dataclasses import replace
import unittest
from unittest.mock import patch

import numpy as np
import torch

import k26_model
import k34_model

from .policy import (check_model_contract, decode_tree, make_tree, migrate_state_projection,
                     prepare_bar_observation, tree_loss)
from .data import MODEL_CAMERAS, MODEL_CONTRACT, PROPRIO_DIM
from .observe import Observation, ObservationRunner, Plan
from .offline import grip_changes, timing_summary
from .tree import losses


class PolicyTests(unittest.TestCase):
    def test_prompt_contains_exactly_the_seven_calibrated_values(self):
        row = dict(state=np.arange(PROPRIO_DIM, dtype=np.float32),
                   images=np.zeros((2, 480, 640, 3), np.uint8), cameras=MODEL_CAMERAS, instruction="stack cans")
        center = [2] * PROPRIO_DIM
        scale = [2] * PROPRIO_DIM
        prompt, images = prepare_bar_observation(row, center, scale)
        prompt_state = prompt[1]["content"][-1]["text"].split("State: ")[1].split(". Task:")[0]
        self.assertEqual(ast.literal_eval(prompt_state), [-1, -.5, 0, .5, 1, 1.5, 2])
        self.assertEqual(len(images), 2)
        check_model_contract(dict(MODEL_CONTRACT, state_center=center, state_scale=scale))
        with self.assertRaisesRegex(ValueError, "right-arm 7D"):
            check_model_contract(dict(MODEL_CONTRACT, state_center=center, state_scale=scale, state_dim=14))
        for width in (6, 14):
            row["state"] = np.zeros(width, dtype=np.float32)
            with self.assertRaisesRegex(ValueError, "six right-arm"):
                prepare_bar_observation(row, center, scale)

    def test_migration_transfers_right_affine_map_with_bias(self):
        rng = torch.Generator().manual_seed(4333)
        weight = torch.randn(6, 14, generator=rng, dtype=torch.float64)
        bias = torch.randn(6, generator=rng, dtype=torch.float64)
        old_center = np.arange(14, dtype=np.float32) / 4
        old_scale = np.arange(1, 15, dtype=np.float32) / 2
        center = np.arange(-3, 4, dtype=np.float32) / 7
        scale = np.arange(3, 10, dtype=np.float32) / 5
        new_weight, new_bias = migrate_state_projection(weight, bias, old_center, old_scale, center, scale)
        q = torch.randn(5, PROPRIO_DIM, generator=rng, dtype=torch.float64)
        reference = (q - torch.tensor(old_center[7:])) / torch.tensor(old_scale[7:])
        expected = reference @ weight[:, 7:].T + bias
        result = ((q - torch.tensor(center)) / torch.tensor(scale)) @ new_weight.T + new_bias
        torch.testing.assert_close(result, expected, atol=1e-12, rtol=0)
        with self.assertRaisesRegex(ValueError, "Malformed legacy"):
            migrate_state_projection(new_weight, new_bias, old_center, old_scale, center, scale)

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

    def test_premature_release_before_the_reviewed_hold(self):
        reference = [{"action_index": 8, "direction": "close"}, {"action_index": 38, "direction": "open"}]
        opened = np.ones(50)
        opened[8:13] = 0
        opened[19:38] = 0
        width = .066 + .024 * opened
        signals = (("open_probability", "grip", opened), ("width_m", "grip_width_prediction", width))
        for mode, key, signal in signals:
            with self.subTest(mode=mode):
                row = {key: signal, "grip_width_target": width}
                report = timing_summary({"fixture": [row]}, {"fixture": reference}, mode=mode,
                                        hold_intervals={"fixture": [16, 34]})
                hold = report["hold_consistency"]["per_episode"]["fixture"]
                self.assertEqual(hold["premature_open_indices"], [13])

    def test_width_grip_detects_steady_ramps_in_both_directions(self):
        for speed in (.25, .5, .75, 1., 1.5, 2.25):
            for sign, label in ((1, "open"), (-1, "close")):
                with self.subTest(speed=speed, direction=label):
                    ramp = np.minimum(np.arange(1, 1 + int(np.ceil(9 / speed))) * speed, 9)
                    width = 66 + sign * np.r_[np.zeros(12), ramp, np.full(15, 9)]
                    threshold = 12 + int(np.flatnonzero(ramp >= 2)[0])
                    self.assertEqual(grip_changes(width / 1000, "width_m"), [(threshold, label)])

    def test_width_grip_ignores_jitter_and_deduplicates_staged_opening(self):
        noise = np.tile([-.4, .3, .6, -.3, .1], 5)
        impulse = np.r_[noise, 2.8, 3.1, noise]
        self.assertEqual(grip_changes((66 + impulse) / 1000, "width_m"), [])
        # The first narrow step stays below threshold. The widening then pauses
        # briefly before continuing, and constitutes one opening event.
        width = np.r_[np.full(12, 66), np.full(4, 67.2), np.full(5, 69), np.full(13, 75)]
        self.assertEqual(grip_changes(width / 1000, "width_m"), [(16, "open")])

    def test_observation_only_prefix_and_rejections(self):
        task = "pick_place_green_beans"
        observation = Observation("demo", 0, task, 0, MODEL_CAMERAS,
                                  np.zeros((2, 480, 640, 3), np.uint8), np.zeros(PROPRIO_DIM, np.float32))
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
        center = np.linspace(-1, 1, PROPRIO_DIM, dtype=np.float32)
        scale = np.linspace(0.1, 1, PROPRIO_DIM, dtype=np.float32)
        source = make_tree(copy.deepcopy(bar), center, scale, seed=101, checkpoint=False).eval()
        model = make_tree(bar, center, scale, seed=101, joint=True, parent_state=source.state_dict(),
                          checkpoint=False).eval()
        state = torch.ones(2, PROPRIO_DIM)
        self.assertEqual(model.state_proj.in_features, PROPRIO_DIM)
        self.assertEqual(model.state_indices, list(range(PROPRIO_DIM)))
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
