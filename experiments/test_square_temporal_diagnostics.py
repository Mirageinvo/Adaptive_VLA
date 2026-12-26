import unittest
from types import SimpleNamespace

import numpy as np
import torch

import k21_tree
from square_geometry_intervention import action_errors, geometry_override
from square_temporal_diagnostics import geometry_analysis, influence_metrics, temporal_density
from square_geometry_statistics import analyze, holm, paired_geometry


class TemporalDiagnosticsTest(unittest.TestCase):
    def test_zero_response_has_no_locality_fraction(self):
        metrics = influence_metrics(np.array([[0., 0.], [0., 2.]]),
                                    np.array([[0., 1.], [1., 2.]]))
        self.assertEqual(metrics["inside_fraction"], [None, 1.])
        self.assertEqual(metrics["excess_fraction"], [None, .5])
        self.assertEqual(metrics["uniform_fraction"], [.5, .5])
        self.assertEqual(metrics["defined"], [False, True])
        self.assertEqual(metrics["zero_response_count"], 1)

    def test_geometry_matches_motion_better_than_permuted_donor(self):
        rows = []
        for index, intervals in enumerate(([[0., 1.], [1., 4.]], [[0., 3.], [3., 4.]])):
            density = temporal_density(np.array(intervals), 4).tolist()
            rows.append(dict(index=index, demo=f"demo_{index}", intervals=intervals, density=density,
                             translation=density, rotation_rad=density, translation_change=density,
                             grip_switch=[None] * 4))
        own, controls = geometry_analysis(rows, 101)
        self.assertAlmostEqual(own["translation"]["mean_demo_spearman"], 1.)
        self.assertEqual([row["geometry_donor_index"] for row in rows], [1, 0])
        self.assertAlmostEqual(controls["own_minus_permuted"]["translation"]["mean_demo_spearman"], 4 / 3)
        self.assertEqual(controls["own_minus_mean"]["grip_switch"]["windows"], 0)

    def test_many_donors_exclude_entire_demonstrations(self):
        demos = np.array(["a", "a", "b", "b", "c", "c"])
        grid = np.arange(6, dtype=float)[:, None, None]
        mean, donors = paired_geometry(grid, demos, 101, 1000)
        np.testing.assert_allclose(mean[:, 0, 0], [3.5, 3.5, 2.5, 2.5, 1.5, 1.5])
        self.assertTrue(np.all(demos[donors] != demos))
        np.testing.assert_array_equal(np.sort(donors, axis=1), np.tile(np.arange(6), (1000, 1)))

    def test_rotation_analysis_and_holm(self):
        grids = ([[0., 1.], [1., 4.]], [[0., 3.], [3., 4.]])
        rows = [dict(index=i, demo=str(i), intervals=grid, density=temporal_density(np.array(grid), 4),
                     rotation_rad=temporal_density(np.array(grid), 4), translation=[0.] * 4,
                     translation_change=[None] * 4, grip_switch=[0.] * 4)
                for i, grid in enumerate(grids)]
        result = analyze(rows, 101, 1000)
        self.assertAlmostEqual(result["rotation_rad"]["own"]["estimate"], 1.)
        self.assertAlmostEqual(result["rotation_rad"]["own_minus_permuted"]["estimate"], 4 / 3)
        self.assertIsNone(result["translation"]["own"]["estimate"])
        self.assertEqual(holm({"a": .01, "b": .03, "c": None}), {"a": .02, "b": .03})

    def test_fixed_grid_has_exactly_zero_geometry_contrasts(self):
        grid = [[0., 1.], [1., 4.]]
        density = temporal_density(np.array(grid), 4)
        rows = [dict(index=i, demo=str(i), intervals=grid, density=density, rotation_rad=density,
                     translation=density, translation_change=density, grip_switch=[0.] * 4)
                for i in range(6)]
        rotation = analyze(rows, 101, 16)["rotation_rad"]
        for contrast in ("own_minus_leave_demo_out", "own_minus_permuted"):
            self.assertEqual(rotation[contrast]["ci95"], [0., 0.])
            self.assertEqual(rotation[contrast]["p_two_sided"], 1.)

    def test_negligible_response_is_distinct_from_zero(self):
        result = influence_metrics(np.array([[1e-8, 0.], [0., 1.]]),
                                   np.array([[0., 1.], [1., 2.]]))
        self.assertEqual(result["zero_response_count"], 0)
        self.assertEqual(result["negligible_response_count"], 1)
        self.assertEqual(result["normalized_locality"], [None, 1.])

    def test_geometry_override_replays_the_full_grid_and_restores_model(self):
        ops = k21_tree.build(torch)
        logits = torch.tensor([[1., -1., .5, -.5]])
        roots = ops["root"](logits)
        mids, _ = ops["split"](roots, logits)
        leaves, _ = ops["split"](mids, torch.zeros(1, 8))
        geometry = torch.cat((roots, mids, leaves), dim=1)[0].numpy()
        model = SimpleNamespace(T=ops)
        with geometry_override(model, "G02", geometry):
            actual_roots = model.T["root"](torch.zeros(1, 4))
            actual_mids, midpoint = model.T["split"](actual_roots, torch.zeros(1, 4))
            actual_leaves, _ = model.T["split"](actual_mids, torch.ones(1, 8))
            torch.testing.assert_close(actual_roots, roots)
            torch.testing.assert_close(actual_mids, mids)
            torch.testing.assert_close(actual_leaves, leaves)
            torch.testing.assert_close(midpoint, mids[:, ::2, 1])
        self.assertIs(model.T, ops)

    def test_action_errors_use_physical_units(self):
        action = np.array([[1., 0., 0., 1., 0., 0.]])
        motion, angle = action_errors(action, np.zeros_like(action), np.array([.05] * 3 + [.5] * 3))
        np.testing.assert_allclose(motion, [50.])
        np.testing.assert_allclose(angle, np.rad2deg([.5]))
