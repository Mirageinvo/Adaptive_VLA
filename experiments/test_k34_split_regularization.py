import unittest

import numpy as np
import torch

import k21_tree
import k34_split_regularization as reg
from robomimic_square_temporal import freeze_split_ratios


class SplitRegularizationTests(unittest.TestCase):
    def test_examples_and_independent_parents(self):
        examples = (([.5] * 4, 1., .990025), ([.4] * 4, 0., .990025), ([.47, .53] * 2, .16, 0.))
        for values, asym, adaptive in examples:
            r = torch.tensor(values)[:, None]
            self.assertAlmostEqual(reg.penalty((r, r), "asymmetry")[0].item(), asym, places=5)
            self.assertAlmostEqual(reg.penalty((r, r), "adaptive")[0].item(), adaptive, places=5)
        constants = torch.tensor([.35, .5, .65]).repeat(4, 1)
        self.assertAlmostEqual(reg.penalty((constants, constants), "adaptive")[0].item(), .990025, places=5)
        with self.assertRaises(ValueError):
            reg.penalty((constants[:1], constants[:1]), "adaptive")

    def test_signed_gradients_and_stable_symmetry(self):
        r = torch.tensor([[.49, .5, .51]], requires_grad=True)
        p = reg.penalty((r, r), "asymmetry")[0]
        grad, = torch.autograd.grad(p, r)
        self.assertGreater(grad[0, 0], 0.)
        self.assertEqual(grad[0, 1], 0.)
        self.assertLess(grad[0, 2], 0.)
        r = r.detach().repeat(4, 1).requires_grad_(True)
        grad, = torch.autograd.grad(reg.penalty((r, r), "adaptive")[0], r)
        torch.testing.assert_close(grad, torch.zeros_like(r))

    def test_ratios_restore_scaling_and_fixed_fractions(self):
        ops = k21_tree.build(torch)
        root = torch.tensor([[[0., 2.], [2., 7.], [7., 15.], [15., 20.]]])
        logits1, logits2 = torch.randn(1, 4), torch.randn(1, 8)
        mid, a = ops["split"](root, logits1)
        _, b = ops["split"](mid, logits2)
        for scale, shift in ((1., 0.), (2., 10.)):
            r1, r2 = reg.ratios(dict(root=scale*root+shift, mid=scale*mid+shift,
                                    split1=scale*a+shift, split2=scale*b+shift))
            torch.testing.assert_close(r1, .25 + .5 * logits1.sigmoid(), atol=1e-6, rtol=0)
            torch.testing.assert_close(r2, .25 + .5 * logits2.sigmoid(), atol=1e-6, rtol=0)
        class Model:
            hierarchical = True
            T = ops
        model = Model()
        with freeze_split_ratios(model, (torch.full((4,), .5), torch.full((8,), .5))):
            children, cut = model.T["split"](root, logits1, False)
            torch.testing.assert_close(cut, root.mean(-1))
            torch.testing.assert_close(children[:, ::2, 0], root[..., 0])
        self.assertIs(model.T, ops)

    def test_microbatch_gradients_match_with_dropout(self):
        torch.manual_seed(5)
        trunk = torch.nn.Sequential(torch.nn.Linear(3, 5), torch.nn.Dropout(.15))
        first, second = torch.nn.Linear(5, 4), torch.nn.Linear(5, 8)
        parameters = [*trunk.parameters(), *first.parameters(), *second.parameters()]
        inputs = .05 * torch.randn(4, 3)

        def forward(x):
            h = trunk(x)
            return first(h).sigmoid(), second(h).sigmoid()

        def collect(f):
            return tuple(torch.cat(r) for r in zip(*(f(x[None]) for x in inputs), strict=True))

        rng = torch.get_rng_state()
        for mode in ("adaptive", "asymmetry"):
            torch.set_rng_state(rng)
            exact = reg.penalty(collect(forward), mode)[0]
            full = torch.autograd.grad(exact, parameters)
            torch.set_rng_state(rng)
            with torch.random.fork_rng(devices=[]), torch.no_grad():
                detached = collect(forward)
            p, _, gradient = reg.detached_gradient(detached, mode)
            torch.testing.assert_close(p, exact)
            for i, x in enumerate(inputs):
                current = forward(x[None])
                for a, b in zip(current, detached, strict=True):
                    torch.testing.assert_close(a, b[i:i+1], rtol=0, atol=0)
                reg.vjp(current, (g[i:i+1] for g in gradient)).backward()
            for param, expected in zip(parameters, full, strict=True):
                torch.testing.assert_close(param.grad, expected, atol=1e-6, rtol=1e-4)
                param.grad = None

    def test_both_live_tree_splits_receive_regularizer_gradient(self):
        import k26_model
        import k34_model

        torch.manual_seed(41)
        model = k34_model.build(torch)["make"]("parents_attn24", k26_model.fake_bar(torch),
                                             -np.ones(6), np.ones(6), seed=101)
        model.attach_exits()
        with torch.no_grad():
            model.split1.lin.weight.normal_(0, .1)
            model.split2.lin.weight.normal_(0, .1)
        batch = k26_model.fake_batch(torch, B=4, pad=2)
        state = torch.randn(4, 11)
        output = model.forward_all(batch, 0, state)
        levels = reg.ratios(output)
        self.assertEqual([tuple(r.shape) for r in levels], [(4, 4), (4, 8)])
        value = reg.penalty(levels, "adaptive", std_min=.5)[0]
        value.backward()
        for module in (model.split1, model.split2):
            grads = [p.grad for p in module.parameters()]
            self.assertTrue(all(g is not None and torch.isfinite(g).all() for g in grads))
            self.assertGreater(sum(float(g.norm()) for g in grads), 0.)


if __name__ == "__main__":
    unittest.main()
