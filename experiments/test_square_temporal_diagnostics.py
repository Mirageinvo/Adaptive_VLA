import unittest

import numpy as np

from square_temporal_diagnostics import geometry_analysis, influence_metrics, temporal_density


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
