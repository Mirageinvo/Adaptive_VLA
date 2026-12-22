from collections import Counter
from pathlib import Path
from types import SimpleNamespace
import unittest

import numpy as np
import torch
from torch import nn

import k26_model
import k34_model
from profile_tree_cost import Operations
from robomimic_measurements import policy_contract
from smolvla_flat4 import Flat4Joint
from smolvla_tree import Temporal
from square_tree_variants import configure, contract, feature_diagnostics, frozen_geometry, parent_input
from test_smolvla import FakeExpert, FakeNative
from tree_ablation import queue, smolvla_commands
from tree_ablation_smolvla import audit_reserve
from tree_ablation_statistics import CONTRASTS, bootstrap


class TreeAblationTests(unittest.TestCase):
    def test_flat_four_shares_root_initialization_and_geometry(self):
        torch.manual_seed(101)
        tree = Temporal(FakeNative(), "tree")
        torch.manual_seed(101)
        flat = Flat4Joint(FakeNative())
        common = dict(tree.named_parameters())
        for name, p in flat.named_parameters():
            self.assertTrue(torch.equal(p, common[name]), name)
        root = tree.decode(FakeExpert(), nn.Identity(), 2, 6)
        outputs = flat.decode(FakeExpert(), nn.Identity(), 2, None)
        self.assertTrue(torch.equal(root, outputs[6]))
        self.assertEqual(flat.counters, dict(prefix_layers=16, active=[4] * 16, heads=[6, 10, 16]))
        for depth in (6, 10, 16):
            self.assertTrue(torch.equal(outputs[depth], flat.decode(FakeExpert(), nn.Identity(), 2, depth)))
        outputs[16].square().mean().backward()
        self.assertGreater(flat.duration.lin.weight.grad.norm(), 0)
        self.assertFalse(any(name.startswith(("expand", "split")) for name, _ in flat.named_parameters()))

    def test_square_variants_keep_exits_and_uniform_interval_gradients(self):
        torch.manual_seed(101)
        model = k34_model.build(torch)["make"]("parents_attn24", k26_model.fake_bar(torch),
                                               -np.ones(6), np.ones(6), seed=101)
        model.attach_exits()
        model.eval()
        with torch.no_grad():
            model.dur.lin.weight.normal_(std=.1)
            model.readout.mlp[-1].weight.normal_(std=.1)
        inputs = k26_model.fake_batch(torch, B=2, pad=2)
        state = torch.randn(2, 11)
        prefix = torch.full((2,), 4, dtype=torch.long)
        base = model(inputs, prefix, state, all_exits=True)
        for parent, geometry in (("own", "uniform"), ("level_mean", "learned"), ("level_mean", "uniform")):
            configure(model, contract(parent, geometry))
            with feature_diagnostics(model) as diagnostics:
                result = model(inputs, prefix, state, all_exits=True)
            self.assertEqual(set(result["exits"]), {8, 16, 24})
            self.assertEqual(set(diagnostics), {"1", "2"})
            self.assertFalse(torch.equal(result["exits"][24]["arm"], base["exits"][24]["arm"]))
            if geometry == "uniform":
                self.assertGreater(len(frozen_geometry(model)), 0)
                self.assertTrue(all(not p.requires_grad for name, p in model.named_parameters()
                                    if name in frozen_geometry(model)))
                intervals = result["leaves"]
                torch.testing.assert_close(intervals[..., 1] - intervals[..., 0], torch.full_like(intervals[..., 0], 1.25))
        configure(model, {})
        self.assertTrue(torch.equal(base["arm"], model(inputs, prefix, state)["arm"]))
        h = torch.randn(2, 4, 3, requires_grad=True)
        parent_input(h, "level_mean").sum().backward()
        torch.testing.assert_close(h.grad, torch.ones_like(h))

    def test_legacy_geometry_and_signed_variants_have_separate_contracts(self):
        self.assertEqual(policy_contract({}), policy_contract({"temporal_geometry": "fixed_ratio_mean"}))
        variant = contract("own", "uniform")
        self.assertTrue(variant.items() <= policy_contract(variant).items())
        with self.assertRaises(ValueError):
            policy_contract({"variant_sha256": variant["variant_sha256"]})

    def test_scene_average_preserves_antialigned_seed_pairs_and_task_weights(self):
        outcomes = {("T", 101): [1, 0, 0], ("R", 101): [0, 1, 1],
                    ("T", 102): [0, 1, 1], ("R", 102): [1, 0, 0]}
        seeds, avg, _ = bootstrap(outcomes, [0, 1, 1], CONTRASTS["smolvla"], ("T-R",))
        self.assertEqual([(row["wins"], row["losses"]) for row in seeds], [(1, 2), (2, 1)])
        self.assertEqual([row["delta_pp"] for row in seeds], [0, 0])
        self.assertEqual(avg[0]["ci98_75_low_pp"], 0)
        self.assertTrue(avg[0]["degenerate_bootstrap"])
        one_seed = {key: value for key, value in outcomes.items() if key[1] == 102}
        seeds, avg, _ = bootstrap(one_seed, [0, 1, 1], CONTRASTS["smolvla"], ("T-R",))
        self.assertEqual([row["seed"] for row in seeds], [102])
        self.assertEqual(avg, [])

    def test_reserve_excludes_poses_even_when_env_seeds_differ(self):
        known = [dict(task_id=task, raw_init_sha256=f"{task}-dev") for task in range(10)]
        unused = [dict(task_id=task, raw_init_sha256=f"{task}-{i}", env_seed=i) for task in range(10) for i in range(3)]
        bank = dict(dev=known, confirm=[], reserve=[*unused, dict(known[0], env_seed=8)])
        result = audit_reserve(bank, [{"episodes": [dict(unused[0], env_seed=29)]}])
        self.assertEqual(result["balanced_count"], 20)
        self.assertEqual(Counter(row["task_id"] for row in result["selected"]), {task: 2 for task in range(10)})
        self.assertEqual(len(result["overlap"]), 2)

    def test_queue_and_flat_four_training_command(self):
        self.assertEqual(len(queue()), 95)
        args = SimpleNamespace(data=Path("data"), results=Path("reports"), suite="smolvla", arm="J4", seed=102,
                               action="fit", stage="long", device="cuda:0")
        command, = smolvla_commands(args, {})
        self.assertIn("flat4_joint", command)
        self.assertIn("30000", command)
        self.assertEqual(command.count("--verify-start"), 3)

    def test_cost_counts_linear_and_attention_matmuls(self):
        matrix = torch.ones(2, 4, 8)
        projected = torch.ones(2, 8, 3)
        layer = nn.Linear(8, 6)
        with Operations() as counter:
            matrix @ projected
            layer(matrix)
        self.assertEqual(counter.covered["bmm"], 2 * 2 * 4 * 8 * 3)
        self.assertEqual(counter.covered["addmm"], 2 * 2 * 4 * 8 * 6)
