"""CPU checks of paired timing without ROS or a CUDA device."""
from collections import Counter
import unittest

from .piper_latency import ARMS, schedule, summarize


class TimingTests(unittest.TestCase):
    def test_balanced_positions_and_predecessors(self):
        rows = list(schedule(565, 1000, 791))
        self.assertEqual(len(rows), 1000)
        self.assertEqual(len({index for index, _ in rows}), 565)
        for position in range(4):
            self.assertEqual(Counter(order[position] for _, order in rows), dict.fromkeys(ARMS, 250))
        transitions = Counter((a, b) for _, order in rows for a, b in zip(order, order[1:]))
        self.assertEqual(transitions, {(a, b): 250 for a in ARMS for b in ARMS if a != b})

    def test_latency_bootstrap_keeps_episodes_and_depths_paired(self):
        rows = [dict(episode=i, ms={arm: 10 * i + j for j, arm in enumerate(ARMS)}) for i in (1, 1, 2, 3, 3)]
        result = summarize(rows)
        self.assertEqual(result["tree_L8"]["mean"], 21.)
        self.assertEqual(result["tree_L8"]["minus_tree_L24"]["mean_ci95"], [-2., -2.])
        self.assertEqual(result["tree_L16"]["minus_bar"]["mean_ci95"], [2., 2.])
