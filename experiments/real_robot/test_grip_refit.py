"""CPU checks for the isolated Stack Cans gripper experiment."""
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import json
import unittest

import torch

from .data import MODEL_CONTRACT, MODEL_SCHEMA, sha256_file
from .grip_refit import GRIP_SCHEMA, GripHead, install_observer, restore, switch_loss, targets
from .grip_refit_cache import STATE_CONTRACT, patch_train
from .piper_robot import check_policy_info
from .protocol import MODEL_CAMERAS, PROPRIO_DIM, SCHEMA_VERSION


def restore_head(path, digest, parent, depth, device):
    return restore(path, digest, parent, depth, device, task="stack_cans", split="split")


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

    def test_timing_penalty_only_on_known_approach_and_hold(self):
        row = dict(rows=65, starts=[0, 20, 40, 60], events=[
            dict(direction="close", action_index=26), dict(direction="open", action_index=60)])
        labels = [1]*25 + [0] + [-1]*34 + [1]*5
        labels[42] = 0
        y, w = targets(row, labels, timing=True)
        self.assertTrue(torch.equal(y, targets(row, labels)[0]))
        self.assertEqual(w.flatten().tolist(), [1]*2 + [5]*23 + [0] + [4]*8 +
                         [3]*8 + [0] + [3]*9 + [1]*8 + [4]*5 + [0]*15)

    def test_release_emphasizes_predictions_before_observed_onset(self):
        row = dict(rows=35, starts=[11, 12, 19, 20], events=[dict(direction="open", action_index=20)])
        labels = [-1]*20 + [1, 0] + [1]*13
        _, w = targets(row, labels, timing=True)
        self.assertEqual([w[i, 20-t:25-t].tolist() for i, t in enumerate(row["starts"])],
                         [[4, 0, 4, 4, 4], [16, 0, 16, 16, 4], [16, 0, 16, 16, 4], [4, 0, 4, 4, 4]])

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
                                 bar_config=dict(task="stack_cans", split_sha256="split"),
                                 device=torch.device("cpu"), model=tree)
        with TemporaryDirectory() as temp:
            path = Path(temp) / "model.pt"
            head = GripHead()
            with torch.no_grad():
                head.net[-1].bias.fill_(2.)
            torch.save(dict(parent="parent", mode="observe", schema=GRIP_SCHEMA, model_schema=MODEL_SCHEMA,
                            **STATE_CONTRACT, task="stack_cans", split="split", heads={8: head.state_dict()}), path)
            sha = sha256_file(path)
            with self.assertRaises(ValueError):
                restore_head(path, sha, "wrong", 8, "cpu")
            with self.assertRaises(ValueError):
                restore_head(path, "wrong", "parent", 8, "cpu")
            inputs = torch.randn(1, 4, 1024), None, torch.ones(1, 20, 4)/4
            before = tree.readout8(*inputs)
            install_observer(policy, path, sha)
            after = tree.readout8(*inputs)
            self.assertTrue(torch.equal(before["arm"], after["arm"]))
            torch.testing.assert_close(before["grip_logit"]+2, after["grip_logit"])

    def test_transition_loss_masks_and_orders_both_directions(self):
        y = torch.tensor([[1., 0., 0.], [0., 0., 1.]])
        w = torch.tensor([[1., 0., 1.], [1., 0., 1.]])
        logits = (4*y-2).requires_grad_()
        loss = switch_loss(logits, y, w)
        self.assertLess(loss, switch_loss(-logits, y, w))
        loss.backward()
        self.assertTrue(torch.all(logits.grad[:, 1] == 0))
        self.assertTrue(torch.all(logits.grad[y == 1] < 0))
        self.assertEqual(switch_loss(logits, y, w*0).item(), 0.)
        y = torch.eye(1, 10)
        w = torch.zeros_like(y)
        w[:, [0, 9]] = 1
        self.assertEqual(switch_loss(y, y, w).item(), 0.)
        w[:, 8] = 1
        self.assertGreater(switch_loss(y, y, w).item(), 0.)

    def test_transition_head_is_isolated_and_round_trips(self):
        x = torch.randn(2, 20, 1024, requires_grad=True)
        prior = torch.randn(2, 20, requires_grad=True)
        head = GripHead(transition=True).eval()
        self.assertTrue(torch.equal(head(x, prior), prior))
        with torch.no_grad():
            head.slope.bias.fill_(1)
        result = head(x, prior)
        (result[:, 7] - result[:, 0]).sum().backward()
        self.assertIsNone(x.grad)
        self.assertIsNone(prior.grad)
        self.assertGreater(head.slope.bias.grad.item(), 0)
        with TemporaryDirectory() as temp:
            path = Path(temp) / "model.pt"
            torch.save(dict(parent="p", mode="observe", schema="stack_grip_transition_v1",
                            heads={8: head.state_dict()}), path)
            with self.assertRaises(ValueError):
                restore_head(path, sha256_file(path), "p", 8, "cpu")

    def test_direct_head_does_not_add_frozen_logit_on_reload(self):
        head = GripHead(transition=True, direct=True).eval()
        x, prior = torch.randn(2, 20, 1024), torch.full((2, 20), -12.)
        with torch.no_grad():
            head.net[-1].bias.fill_(2)
        with TemporaryDirectory() as temp:
            path = Path(temp) / "direct.pt"
            torch.save(dict(parent="p", mode="observe", schema="stack_grip_direct_v1",
                            heads={8: head.state_dict()}), path)
            torch.testing.assert_close(head(x, prior), torch.full_like(prior, 2.))
            with self.assertRaises(ValueError):
                restore_head(path, sha256_file(path), "p", 8, "cpu")

    def test_observer_cannot_be_used_by_execute(self):
        info = SimpleNamespace(schema_version=SCHEMA_VERSION, proprio_dim=PROPRIO_DIM,
                               stage="joint_observe", depth=8, task="stack_cans", policy="tree",
                               cameras=MODEL_CAMERAS, frequency_hz=30, horizon=20, execute=8,
                               checkpoint_id="id", grip_mode="open_probability",
                               provenance_json='{"observe_only":true,"grip_head_sha256":"id"}')
        args = SimpleNamespace(stage="joint", depth=8, task="stack_cans", policy="tree", checkpoint="id", execute=False)
        check_policy_info(info, args)
        args.execute = True
        with self.assertRaisesRegex(ValueError, "restricted"):
            check_policy_info(info, args)

    def test_candidate_artifact_is_pinned_to_right7_tree_and_task(self):
        from safetensors.torch import save_file
        from .stack_policy import descriptor, install_candidate

        class Readout(torch.nn.Module):
            def __init__(self):
                super().__init__()
                self.ln = torch.nn.LayerNorm(1024)

            def forward(self, x, intervals, weights):
                out = weights @ self.ln(x)
                return dict(arm=out[..., :6], grip_logit=out[..., 6])

        tree = torch.nn.Module()
        tree.readout8 = Readout()
        task, parent, split = "stack_cans", "1"*64, "2"*64
        name, source = "L8-right7", "3"*64
        cfg = dict(MODEL_CONTRACT, task=task, split_sha256=split, state_center=[0.]*7, state_scale=[1.]*7)
        policy = SimpleNamespace(mode="tree", depth=8, manifest=dict(stage="joint"), digest=parent,
                                 model=tree, bar_config=cfg, device=torch.device("cpu"))
        head = GripHead()
        with torch.no_grad():
            head.net[-1].bias.fill_(1.)
        with TemporaryDirectory() as temp:
            path = Path(temp) / "candidate.safetensors"
            save_file(head.state_dict(), path, metadata=dict(contract=json.dumps(
                descriptor(name, task, parent, split, source))))
            digest = sha256_file(path)
            with self.assertRaises(ValueError):
                install_candidate(policy, "L16-right7", path, digest)
            with self.assertRaises(ValueError):
                install_candidate(policy, name, path, "0"*64)
            args = (torch.rand(1, 4, 1024), None, torch.full((1, 20, 4), .25))
            original = tree.readout8(*args)
            install_candidate(policy, name, path, digest)
            after = tree.readout8(*args)
            self.assertEqual(policy.digest, digest)
            self.assertTrue(torch.equal(original["arm"], after["arm"]))
            torch.testing.assert_close(original["grip_logit"] + 1., after["grip_logit"])
