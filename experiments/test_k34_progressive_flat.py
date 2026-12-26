import copy
import unittest
from unittest.mock import patch

import numpy as np
import torch

import k26_model
from k34_progressive_flat import READOUT_QUERIES, build


class ProgressiveFlatTest(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(53)
        self.bar = k26_model.fake_bar(torch)
        self.batch = k26_model.fake_batch(torch, B=2, pad=2)
        self.state = torch.randn(2, 11)
        self.model_type = build(torch)

    def model(self):
        model = self.model_type(copy.deepcopy(self.bar), -np.ones(6), np.ones(6), seed=101)
        model.attach_exits()
        return model.eval()

    def test_exit_counters_and_checkpoint_roundtrip(self):
        model = self.model()
        restored = self.model()
        restored.load_state_dict(model.state_dict(), strict=True)
        with torch.inference_mode():
            combined = model.forward_all(self.batch, 1, self.state)["exits"]
            for depth, queries, layers in zip((8, 16, 24), READOUT_QUERIES, (32, 128, 352), strict=True):
                result = restored(self.batch, 1, self.state, exit_depth=depth)
                self.assertEqual(sum(restored.counters["active"]), layers)
                self.assertEqual(restored.counters["heads"], [depth])
                self.assertEqual(result["arm"].shape, (2, 20, 6))
                self.assertEqual(result["weights"].shape, (2, 20, queries))
                torch.testing.assert_close(result["weights"].sum(dim=-1), torch.ones(2, 20))
                for key in ("arm", "grip_logit", "weights"):
                    torch.testing.assert_close(result[key], combined[depth][key], rtol=0, atol=0)

    def test_new_queries_ignore_previous_node_features_and_receive_gradients(self):
        model = self.model()
        original = model._layer
        inputs = {}

        def trace(layer, text, actions, *args):
            if layer in (8, 16):
                inputs[layer] = actions.detach().clone()
            return original(layer, text, actions, *args)

        with patch.object(model, "_layer", trace), torch.inference_mode():
            model(self.batch, 1, self.state)
            before = inputs.copy()
            model.slot.add_(10)
            model(self.batch, 1, self.state)
        self.assertFalse(torch.equal(before[8][:, :4], inputs[8][:, :4]))
        torch.testing.assert_close(before[8][:, 4:], inputs[8][:, 4:], rtol=0, atol=0)
        torch.testing.assert_close(before[16][:, 12:], inputs[16][:, 12:], rtol=0, atol=0)

        model.train()
        result = model(self.batch, 1, self.state)
        result["arm"].square().mean().backward()
        for parameter in model.inserted_queries:
            self.assertGreater(parameter.grad.abs().sum().item(), 0)
