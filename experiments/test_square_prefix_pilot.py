import unittest

import numpy as np
import torch

import k21_model
import k21_tree
import square_prefix_pilot as pilot
from robomimic_square_tree_exits import compatible_sources, source_hashes
from square_selfroll_collect import edit_plan, noise_shifts


class SquarePrefixPilotTests(unittest.TestCase):
    def test_geometry_matches_flat_and_tree(self):
        ops = k21_tree.build(torch)
        first = pilot.root_intervals(torch.zeros(1, 4))
        self.assertEqual(first.flatten().tolist(), [0, 4, 4, 8, 8, 14, 14, 20])
        leaves, mass = pilot.flat_intervals(ops, "cpu")
        self.assertEqual(leaves[0, 7, 1].item(), 8.)
        torch.testing.assert_close(mass.sum(-1), torch.ones(1, 20))

    def test_weighted_tail_masks(self):
        target = torch.zeros(2, 20, 7)
        arm = torch.ones(2, 20, 6)
        arm[:, :8] = 2.
        arm.requires_grad_()
        prediction = dict(arm=arm, grip_logit=torch.zeros(2, 20))
        valid = torch.arange(20)[None] < torch.tensor([[20], [4]])

        def base(prediction, target, valid):
            return k21_model.loss_fn(torch, prediction, target, valid)

        loss, _, _ = pilot.weighted_loss(base, prediction, target, valid, 8, .7)
        torch.testing.assert_close(loss, torch.tensor([1.7, 2.]))
        loss.sum().backward()
        self.assertEqual(arm.grad[1, 4:].abs().sum().item(), 0.)

    def test_old_source_hash_set(self):
        hashes = source_hashes()
        hashes["k34_model.py"] = "e2250ac1d36332dbaedd67ad00d2d46177db16c0f2418c9ee2960d5f5a63f944"
        hashes["robomimic_square_tree_exits.py"] = "b4a8f200695bd101c0f5a4e07b9ccaa7feeb906eaa14974c249dd851eaa832fc"
        self.assertTrue(compatible_sources(hashes))
        hashes["k34_train.py"] = "changed"
        self.assertFalse(compatible_sources(hashes))

    def test_shapes_and_noise_intensity(self):
        base = torch.linspace(-.91, .97, 140).reshape(1, 20, 7)
        weights = pilot.flat_intervals(k21_tree.build(torch), "cpu")[1]
        features = dict(base=base, weights=weights)
        shifts = noise_shifts(features, 88, 120)
        rms = torch.stack([value.square().mean().sqrt() for value in shifts.values()])
        torch.testing.assert_close(rms, rms[0].expand_as(rms))
        torch.testing.assert_close(shifts["leaf"].abs().max(), shifts["permuted_leaf"].abs().max())
        for branch in shifts:
            out = edit_plan(features, 88, 120, branch)
            np.testing.assert_array_equal(out[8:], base[0, 8:].numpy())
            np.testing.assert_array_equal(out[:, 6], base[0, :, 6].numpy())

    def test_mix_endpoints_and_gradient(self):
        hidden = torch.randn(2, 4, 6)
        torch.testing.assert_close(pilot.blend_parents(hidden, 0.), hidden.mean(1, keepdim=True).expand_as(hidden))
        torch.testing.assert_close(pilot.blend_parents(hidden, 1.), hidden)
        logit = torch.tensor(-1., requires_grad=True)
        pilot.blend_parents(hidden, logit.sigmoid()).square().sum().backward()
        self.assertGreater(logit.grad.abs().item(), 0.)

    def test_single_exit_matches_joint_with_pilot(self):
        from types import SimpleNamespace

        import k26_model
        import k34_model
        from robomimic_square_tree_exits import check_initial_outputs
        from square_tree_variants import configure, contract

        for mode, options in [
            ("flat_attn24", dict(prefix50=True, prefix_weight=.7)),
            ("parents_attn24", dict(prefix50=True, visual_parent=0.)),
            ("parents_attn24", dict(parent_mix=(.25, .25), learn_parent_mix=True, residual24=True)),
        ]:
            with self.subTest(mode=mode, options=options):
                model = k34_model.build(torch)["make"](mode, k26_model.fake_bar(torch),
                                                        -np.ones(6), np.ones(6), seed=101)
                model.attach_exits()
                if mode == "parents_attn24" and options.get("prefix50"):
                    configure(model, contract("level_mean", "uniform"))
                else:
                    configure(model, {})
                pilot.configure(model, pilot.spec(**options), initialize=True)
                model.eval()
                policy = SimpleNamespace(model=model, device=torch.device("cpu"), dtype=torch.float32)
                check_initial_outputs(policy, k26_model.fake_batch(torch, B=2, pad=2),
                                      np.zeros((2, 8)), verify_source=False)

    def test_paired_analysis_rejects_seed_and_start_mismatch(self):
        import json
        from pathlib import Path
        from tempfile import TemporaryDirectory

        from analyze_square_prefix_pilot import compare

        with TemporaryDirectory() as folder:
            left, right = Path(folder) / "base.json", Path(folder) / "pilot.json"

            def report(path, successes, seed=102, rgb="rgb", weight=None):
                plan = dict(seeds=[10, 11], study_bank_sha256="bank", study_renderer="osmesa",
                            training_seed=seed, gpu="A100", simulator_versions={}, horizon=400,
                            execute=8, temporal_ensemble=False, exit_depth=24)
                plan["square_trial"] = dict(
                    architecture="tree", policy_mode="tree", parent_feature="own", temporal_geometry="uniform",
                    prefix_pilot=dict(prefix_weight=weight), visual_parent_override=None, effective_loss="base",
                    training=dict(step=4500), batch_schedule_sha256="a" * 64,
                )
                rows = [dict(seed=i, success=x, state_sha256=f"state{i}",
                             rgb_sha256=rgb, proprio_sha256="proprio")
                        for i, x in zip(plan["seeds"], successes)]
                path.write_text(json.dumps(dict(status="completed", plan=plan, episodes=rows)))

            report(left, [0, 1])
            report(right, [1, 1])
            self.assertEqual(compare([left], [right], name="pilot-base")["mean"][0]["delta_pp"], 50.)
            report(right, [1, 1], seed=101)
            with self.assertRaisesRegex(ValueError, "training seeds"):
                compare([left], [right], name="pilot-base")
            report(right, [1, 1], rgb="changed")
            with self.assertRaisesRegex(ValueError, "identical physical"):
                compare([left], [right], name="pilot-base")

            left101, right101 = Path(folder) / "base101.json", Path(folder) / "pilot101.json"
            report(left101, [0, 1], seed=101)
            report(right101, [1, 1], seed=101, weight=.7)
            report(right, [1, 1])
            with self.assertRaisesRegex(ValueError, "Mixed experimental"):
                compare([left101, left], [right101, right], name="pilot-base")

    def test_weighted_grip_uses_only_valid_labels(self):
        target = torch.zeros(1, 20, 7)
        target[:, 8:, 6] = 1.
        arm = torch.zeros(1, 20, 6)
        grip = torch.zeros(1, 20, requires_grad=True)
        loss, _, bce = pilot.weighted_loss(
            lambda out, y, mask: k21_model.loss_fn(torch, out, y, mask),
            dict(arm=arm, grip_logit=grip), target, torch.ones(1, 20, dtype=torch.bool), 8, .7,
        )
        torch.testing.assert_close(bce, torch.tensor([np.log(2)], dtype=torch.float32))
        loss.sum().backward()
        self.assertEqual(grip.grad[:, :8].abs().sum().item(), 0.)
        torch.testing.assert_close(grip.grad.sum(), torch.tensor(-.05))

    def test_noise_direction_with_saturated_commands(self):
        features = dict(base=torch.ones(1, 20, 7), weights=pilot.flat_intervals(k21_tree.build(torch), "cpu")[1])
        for candidates, positive in ((1, False), (32, True)):
            log = {}
            shifts = noise_shifts(features, 88, 120, candidates=candidates, diagnostics=log)
            self.assertEqual(log["shared_rms"] > 0, positive)
            for shift in shifts.values():
                self.assertTrue(torch.all(features["base"][:, :8, :6] + shift <= 1.))
                self.assertLessEqual(shift.abs().max().item(), .080001)

    def test_prefix_checkpoint_parity_and_leaf_weights(self):
        from pathlib import Path
        from tempfile import TemporaryDirectory

        import k26_model
        import k34_model
        from robomimic_can_bar_eval import restore_trainable
        from robomimic_can_bar_train import save_trainable
        from robomimic_square_tree_exits import geometry_weights
        from square_tree_variants import configure

        outputs = []
        with TemporaryDirectory() as folder, torch.no_grad():
            for mode in ("flat_attn24", "parents_attn24"):
                def make_model():
                    torch.manual_seed(2981)  # Recreate identical frozen source weights.
                    model = k34_model.build(torch)["make"](mode, k26_model.fake_bar(torch),
                                                            -np.ones(6), np.ones(6), seed=101)
                    model.attach_exits()
                    configure(model, {})
                    pilot.configure(model, pilot.spec(prefix50=True))
                    return model.eval()

                model = make_model()
                weights = Path(folder) / f"{mode}.pt"
                save_trainable(model, weights, include_frozen=geometry_weights(model))
                other = make_model()
                restore_trainable(other, weights, include_frozen=geometry_weights(other))
                batch = k26_model.fake_batch(torch, B=2, pad=2)
                state = torch.zeros(2, 11)
                a, b = model(batch, 0, state), other(batch, 0, state)
                for key in ("arm", "grip_logit", "weights", "leaves"):
                    torch.testing.assert_close(a[key], b[key], rtol=0, atol=0)
                outputs.append(a)
        for key in ("leaves", "weights"):
            torch.testing.assert_close(outputs[0][key], outputs[1][key], rtol=0, atol=0)

    def test_trainable_mix_updates_and_residual_is_bounded(self):
        import k26_model
        import k34_model
        from robomimic_square_tree_exits import parameter_groups
        from square_tree_variants import configure

        model = k34_model.build(torch)["make"]("parents_attn24", k26_model.fake_bar(torch),
                                                -np.ones(6), np.ones(6), seed=101)
        model.attach_exits()
        configure(model, {})
        pilot.configure(model, pilot.spec(parent_mix=(.25, .25), learn_parent_mix=True, gated24=True))
        group = parameter_groups(model)["new"]
        self.assertTrue(any(value is model.pilot_parent_logits for value in group))
        optimizer = torch.optim.SGD(group, .1)
        old = model.pilot_parent_logits.detach().clone()
        h = torch.arange(2 * 4 * model.q0.shape[-1], dtype=torch.float32).reshape(2, 4, -1) / 100
        iv = torch.linspace(0., 20., 9).unfold(0, 2, 1).expand(2, -1, -1)
        model.exp1(h, iv).square().mean().backward()
        optimizer.step()
        self.assertNotEqual(model.pilot_parent_logits[0].detach().item(), float(old[0]))
        base = torch.tensor([-1., 1.])
        torch.testing.assert_close(pilot.residual_arm(base, torch.tensor([-100., 100.]), -1., 1.), base)
