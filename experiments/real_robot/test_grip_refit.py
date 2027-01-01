"""CPU checks for the isolated Stack Cans gripper experiment."""
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest

import torch

from .data import sha256_file
from .grip_refit import GripHead, install_observer, restore, targets
from .grip_refit_cache import patch_train
from .piper_robot import check_policy_info
from .protocol import MODEL_CAMERAS


class GripRefitTests(unittest.TestCase):
    def test_only_unknown_training_rows_change(self):
        labels = {"a": [0]*50, "b": [0]*50, "c": [0]*50}
        labels["a"][14] = -1
        split = dict(partitions=dict(train=[dict(file=i, sha256=i) for i in "ab"],
                                     dev=[dict(file="c", sha256="c")]))
        events = dict(episodes={"a": dict(sha256="a", candidates={"close": [10], "open": [30]})})
        reviews = {"b": dict(partition="train", episode_sha256="b", accepted_events=[])}
        new, edits, _ = patch_train(split, labels, reviews, events)
        self.assertEqual(new["a"][10:15], [-1]*5)
        self.assertEqual(new["a"][30:38], [1]*8)
        self.assertEqual(edits[0]["stop"], 14)
        self.assertEqual(labels["a"][10], 0)
        for key in ("b", "c"):
            self.assertEqual(labels[key], new[key])
        events["episodes"]["a"]["candidates"]["open"].append(31)
        with self.assertRaises(ValueError):
            patch_train(split, labels, reviews, events)

    def test_no_gradient_to_frozen_readout(self):
        x = torch.randn(2, 20, 1024, requires_grad=True)
        prior = torch.randn(2, 20, requires_grad=True)
        head = GripHead()
        out = head(x, prior)
        self.assertTrue(torch.equal(prior, out))
        out.sum().backward()
        self.assertIsNone(prior.grad)
        self.assertIsNone(x.grad)
        self.assertGreater(head.net[-1].bias.grad.item(), 0)

    def test_weighting_does_not_unmask_or_unpad(self):
        y, w = targets(dict(rows=8, starts=[0], events=[dict(action_index=2)]), [-1, -1, 1, 0, 1, 0, 0, 0])
        self.assertEqual(w[0].tolist(), [1, 1, 4, 0, 4]+[0]*15)
        self.assertEqual(y.sum(), 2)

    def test_sidecar_checks_and_unchanged_arm(self):
        class Readout(torch.nn.Module):
            def __init__(self):
                super().__init__()
                self.ln = torch.nn.LayerNorm(1024)

            def forward(self, x, intervals, weights):
                y = weights @ self.ln(x)
                return dict(arm=y[..., :6], grip_logit=y[..., 6])
        tree = torch.nn.Module()
        tree.readout8 = Readout()
        policy = SimpleNamespace(mode="tree", depth=8, manifest=dict(stage="joint"), digest="parent",
                                 bar_config=dict(task="stack_cans"), device=torch.device("cpu"), model=tree)
        with TemporaryDirectory() as temp:
            path = Path(temp) / "model.pt"
            head = GripHead()
            with torch.no_grad():
                head.net[-1].bias.fill_(2.)
            torch.save(dict(parent="parent", mode="observe", schema="stack_grip_v1", heads={8: head.state_dict()}), path)
            sha = sha256_file(path)
            with self.assertRaises(ValueError):
                restore(path, sha, "wrong", 8, "cpu")
            with self.assertRaises(ValueError):
                restore(path, "wrong", "parent", 8, "cpu")
            inputs = torch.randn(1, 4, 1024), None, torch.ones(1, 20, 4)/4
            before = tree.readout8(*inputs)
            install_observer(policy, path, sha)
            after = tree.readout8(*inputs)
            self.assertTrue(torch.equal(before["arm"], after["arm"]))
            torch.testing.assert_close(before["grip_logit"]+2, after["grip_logit"])

    def test_observer_cannot_be_used_by_execute(self):
        info = SimpleNamespace(schema_version=2, stage="joint_observe", depth=8, task="stack_cans", policy="tree",
                               cameras=MODEL_CAMERAS, frequency_hz=30, horizon=20, execute=8,
                               checkpoint_id="id", grip_mode="open_probability",
                               provenance_json='{"observe_only":true,"grip_head_sha256":"id"}')
        args = SimpleNamespace(stage="joint", depth=8, task="stack_cans", policy="tree", checkpoint="id", execute=False)
        check_policy_info(info, args)
        args.execute = True
        with self.assertRaisesRegex(ValueError, "restricted"):
            check_policy_info(info, args)
