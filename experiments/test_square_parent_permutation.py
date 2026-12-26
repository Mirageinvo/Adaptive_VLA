import copy
import unittest

import numpy as np
import torch

import k26_model
import k34_model
from k34_progressive_flat import build as build_progressive
from square_geometry_intervention import geometry_override
from square_parent_permutation import contract, install, record_visual_maps, replay_visual_maps


class ParentPermutationTest(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(101)
        self.bar = k26_model.fake_bar(torch)
        self.batch = k26_model.fake_batch(torch, B=2, pad=2)
        self.state = torch.randn(2, 11)

    def models(self):
        for model_type in (*[k34_model.build(torch)[name] for name in ("K34Parents", "K34Flat")],
                           build_progressive(torch)):
            model = model_type(copy.deepcopy(self.bar), -np.ones(6), np.ones(6)).eval()
            model.attach_exits()
            with torch.no_grad():
                model.router.Wo.weight.normal_(0, .01)
            yield model

    def test_half_shift_matches_original_p01(self):
        original = contract("P01", 0)
        shifted = contract("distance", 4)
        self.assertEqual(original["permutations"], shifted["permutations"])
        self.assertEqual(shifted["mean_absolute_slot_distance"], 4)
        self.assertEqual(contract("local", 0)["mean_absolute_slot_distance"], 1)

    def test_reverse_shifts_keep_distance_and_tree_query_control_uses_child_pairs(self):
        for shift in (1, 2, 3):
            forward = contract("distance", shift)
            reverse = contract("distance", 8 - shift)
            inverse = [forward["parent_order"].index(i) for i in range(8)]
            self.assertEqual(reverse["parent_order"], inverse)
            self.assertEqual(reverse["mean_absolute_slot_distance"], forward["mean_absolute_slot_distance"])
        plan = contract("distance", 7, after_expand=True)
        self.assertEqual(plan["site"], "before_layer17")
        self.assertEqual(plan["flat_query_order"], contract("distance", 7, flat=True)["flat_query_order"])

    def test_partial_swaps_preserve_unselected_slots_and_match_flat_pairs(self):
        partial = [1, 0, 2, 3, 4, 5, 6, 7]
        plan = contract("custom", 0, partial, flat=True)
        self.assertEqual(plan["moved_parent_slots"], 2)
        self.assertEqual(plan["flat_query_order"], [2, 3, 0, 1, *range(4, 16)])
        with self.assertRaises(ValueError):
            contract("custom", 0, [0] * 8)

    def test_identity_replays_actions_and_nonzero_shift_preserves_geometry(self):
        for model in self.models():
            with self.subTest(mode=model.mode), torch.inference_mode():
                before = model(self.batch, 1, self.state, exit_depth=24)
                original = model.forward
                install(model, "distance", 0)
                output = model(self.batch, 1, self.state, exit_depth=24)
                self.assertTrue(torch.equal(output["arm"], before["arm"]))
                model.forward = original
                install(model, "distance", 2)
                output = model(self.batch, 1, self.state, exit_depth=24)
                self.assertFalse(torch.equal(output["arm"], before["arm"]))
                self.assertTrue(torch.equal(output["leaves"], before["leaves"]))
                self.assertTrue(torch.equal(output["weights"], before["weights"]))
                if model.hierarchical:
                    model.forward = original
                    install(model, "distance", 7, after_expand=True)
                    swapped = model(self.batch, 1, self.state, exit_depth=24)
                    self.assertFalse(torch.equal(swapped["arm"], before["arm"]))
                    self.assertTrue(torch.equal(swapped["leaves"], before["leaves"]))

    def test_own_geometry_replays_actions_with_live_and_frozen_router(self):
        model = next(self.models())
        with torch.inference_mode():
            single = {key: value[:1] for key, value in self.batch.items()}
            with record_visual_maps(model) as single_maps:
                own = model(single, 1, self.state[:1], exit_depth=24)
            grid = torch.cat([own[key][0] for key in ("root", "mid", "leaves")]).numpy()
            with geometry_override(model, "G00_replay", grid):
                live = model(single, 1, self.state[:1], exit_depth=24)
                with replay_visual_maps(model, single_maps):
                    frozen = model(single, 1, self.state[:1], exit_depth=24)
            for key in ("arm", "grip_logit", "leaves", "weights"):
                torch.testing.assert_close(own[key], live[key], rtol=0, atol=0)
                torch.testing.assert_close(own[key], frozen[key], rtol=0, atol=0)
