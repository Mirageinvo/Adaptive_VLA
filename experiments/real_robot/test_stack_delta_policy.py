"""Check independent FP32 reconstruction and frozen-head framing."""
import unittest

import torch

from .stack_delta_policy import DeltaReadout, anchored_targets, decode_delta


class AnchoredDeltaTests(unittest.TestCase):
    def test_h20_anchor_uses_float32_and_no_accumulation(self):
        state = torch.tensor([[1.12507, .9, -.8, 0., .1, -.2, .08]], dtype=torch.float32)
        norm = torch.ones(1, 20, 6)
        center = torch.zeros(20, 6)
        scale = torch.full((20, 6), .00025)
        with torch.autocast("cpu", dtype=torch.bfloat16):
            absolute = decode_delta(state, norm, center, scale)
        self.assertEqual(absolute.dtype, torch.float32)
        self.assertEqual(tuple(absolute.shape), (1, 20, 6))
        torch.testing.assert_close(absolute[0, 0], absolute[0, -1], rtol=0., atol=0.)
        torch.testing.assert_close(absolute, (state[:, None, :6]+.00025).expand_as(absolute))

    def test_training_target_independent_of_jaw_and_roundtrip(self):
        obs = torch.tensor([[1.7, .6, -.2, 0., .1, -.2, .09]])
        targets = obs[:, None].repeat(1, 20, 1)
        targets[:, :, :6] += torch.linspace(0, .010, 20)[None,:,None]
        targets[:, :, 6] = .048
        delta = anchored_targets(obs, targets)
        torch.testing.assert_close(decode_delta(obs, delta, torch.zeros_like(delta), torch.ones_like(delta)),
                                   targets[:, :, :6])

    def test_readout_returns_separate_motion_and_grip(self):
        model = DeltaReadout([0.]*7, [1.]*7, [[0.]*6]*20, [[.01]*6]*20).eval()
        q = torch.ones(2, 7)
        delta, grip = model(torch.randn(2, 20, 1024), q, torch.ones(2, 20, 6), torch.zeros(2, 20))
        self.assertEqual(tuple(delta.shape), (2, 20, 6))
        self.assertEqual(tuple(grip.shape), (2, 20))
        torch.testing.assert_close(delta, torch.zeros_like(delta))
