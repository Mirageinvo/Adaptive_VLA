"""Validation selects the true minimum and respects minimum training steps."""

import unittest

from .schedule import Budget, Validation


class ValidationTests(unittest.TestCase):
    def test_plateau_does_not_hide_best_checkpoint(self):
        budget = Budget(steps=16_000, eval_every=500, min_steps=8_000, patience=3, min_delta=.0005)
        validation = Validation(budget)
        self.assertEqual(validation.update(500, .051), (True, False))
        for step in range(1000, 8000, 500):
            self.assertEqual(validation.update(step, .0511), (False, False))
        self.assertEqual(validation.update(8000, .0509), (True, False))
        self.assertEqual(validation.update(8500, .0508), (True, False))
        self.assertEqual(validation.update(9000, .0509), (False, True))
        self.assertEqual(validation.best_step, 8500)

    def test_meaningful_improvement_resets_patience(self):
        validation = Validation(Budget(200, 25, min_steps=50, patience=2, min_delta=.01))
        validation.update(25, .1)
        validation.update(50, .102)
        self.assertEqual(validation.update(75, .089), (True, False))
        self.assertEqual(validation.update(100, .09), (False, False))
        self.assertEqual(validation.update(125, .09), (False, True))


if __name__ == "__main__":
    unittest.main()
