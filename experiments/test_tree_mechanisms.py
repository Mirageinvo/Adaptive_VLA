from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest

import numpy as np
import torch

import k21_model
import k26_model
import k34_model
import k35_model
from tree_mechanisms import archive_scan, stages
from tree_mechanisms_cache import capture
from tree_mechanisms_probes import ParentDelta, PoseProbe, pose_errors
from tree_mechanisms_routes import balanced_cuts
from tree_mechanisms_square import compact_from_square, masked_reference


def fake_square():
    model = k34_model.build(torch)["make"]("parents_attn24", k26_model.fake_bar(torch), -np.ones(6), np.ones(6))
    model.attach_exits()
    return model.eval()


def fake_cache():
    data = {}
    for d, n in ((8, 4), (16, 8), (24, 16)):
        grid = torch.linspace(0, 20, n + 1)
        data[f"h{d}"] = torch.randn(2, n, 8)
        data[f"iv{d}"] = torch.stack((grid[:-1], grid[1:]), dim=-1)[None].expand(2, -1, -1)
    data.update(w24=torch.rand(2, 20, 16).softmax(-1), position=torch.zeros(2, 21, 3),
                rotation=torch.eye(3)[None, None].expand(2, 21, 3, 3))
    data["dense_y"] = torch.randn(2, 20, 7)
    data["dense_arm"] = data["dense_y"][..., :6].tanh()
    return data


class FollowUp(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(101)

    def test_square_conversion_is_exact_for_dense_path_and_compact_uses_expected_budget(self):
        square = fake_square()
        routed = compact_from_square(square)
        batch = k26_model.fake_batch(torch, B=1, pad=0)
        raw = np.zeros((1, 8), dtype=np.float32)
        state = k21_model.state11(raw)
        with torch.no_grad():
            parent = square(batch, 1, state, exit_depth=24)
            dense = routed.source_forward(batch, 1, state)
            for key in ("y", "arm", "grip_logit"):
                self.assertTrue(torch.equal(parent[key], dense[key]))
            first = routed(batch, 1, state, cuts=[12])
            second = routed(batch, 1, state, cuts=[13])
            masked = masked_reference(routed, batch, 1, state, 12)
            self.assertEqual(k35_model.counters_problems(routed.counters, decisions=0), [])
            torch.testing.assert_close(first["snap"]["roots_n"], second["snap"]["roots_n"], atol=0, rtol=0)
            torch.testing.assert_close(first["w_sum"], torch.ones_like(first["w_sum"]), atol=1e-6, rtol=0)
            torch.testing.assert_close(first["y"], masked["y"], atol=1e-5, rtol=0)

    def test_square_cache_has_features_from_each_depth_and_pre_activation(self):
        model = fake_square()
        policy = SimpleNamespace(model=model, device=torch.device("cpu"), dtype=torch.float32)
        features = capture(policy, k26_model.fake_batch(torch, B=1, pad=0), np.zeros((1, 8), np.float32))
        self.assertEqual([features[f"h{d}"].shape[1] for d in (8, 16, 24)], [4, 8, 16])
        self.assertEqual(tuple(features["leaf_hidden"].shape[:3]), (1, 16, 20))
        with torch.no_grad():
            values = model.readout.mlp[-1](features["leaf_hidden"])
            rebuilt = torch.einsum("btn,bntc->btc", features["w24"], values)
            torch.testing.assert_close(rebuilt, features["dense_y"])

    def test_native_flat_pose_preserves_queries_and_uses_only_current_pose(self):
        from tree_mechanisms_native_flat_pose import NativeFlatPose

        batch = fake_cache()
        for depth in (8, 16, 24):
            batch[f"h{depth}"] = torch.randn(2, 16, 8)
        for multilayer, parameters in ((False, 400902), (True, 400914)):
            model = NativeFlatPose((8, 8, 8), multilayer=multilayer)
            standard = NativeFlatPose((1024, 1024, 1024), multilayer=multilayer)
            self.assertEqual(sum(p.numel() for p in standard.parameters()), parameters)
            changed = {**batch, "position": batch["position"].clone(), "rotation": batch["rotation"].clone()}
            changed["position"][:, 1:] = float("nan")
            changed["rotation"][:, 1:] = float("nan")
            for baseline, actual in zip(model(batch), model(changed), strict=True):
                torch.testing.assert_close(actual, baseline, atol=0, rtol=0)

            changed["h24"] = batch["h24"].clone()
            changed["h24"][:, 3] += 3
            times, position, rotation = model.landmarks(batch)
            _, edited_position, edited_rotation = model.landmarks(changed)
            untouched = [i for i in range(17) if i != 4]
            torch.testing.assert_close(edited_position[:, untouched], position[:, untouched], atol=0, rtol=0)
            torch.testing.assert_close(edited_rotation[:, untouched], rotation[:, untouched], atol=0, rtol=0)
            self.assertFalse(torch.equal(edited_position[:, 4], position[:, 4]))
            torch.testing.assert_close(times[0], torch.arange(17) * 1.25)
            torch.testing.assert_close(rotation.transpose(-1, -2) @ rotation,
                                       torch.eye(3).expand_as(rotation), atol=1e-6, rtol=0)
            with torch.no_grad():
                for parameter in model.parameters():
                    parameter.zero_()
            positions, rotations = model(batch)
            torch.testing.assert_close(positions, batch["position"][:, :1].expand_as(positions))
            torch.testing.assert_close(rotations, batch["rotation"][:, :1].expand_as(rotations))

    def test_native_flat_binds_cache_and_checkpoint_to_requested_policy_seed(self):
        from unittest.mock import patch
        from tree_mechanisms_native_flat_pose import check_cached_seed
        from tree_mechanisms_pose_controls import load_flat

        check_cached_seed({"source": {"seed": 102}}, 102)
        check_cached_seed({"source": {"seed": 102}, "expected_policy_seed": 102}, 102)
        for record, expected in (({"source": {"seed": 101}, "expected_policy_seed": 102}, 102),
                                 ({"source": {"seed": 102}, "expected_policy_seed": 101}, 102)):
            with self.assertRaisesRegex(ValueError, "not bound to policy seed"):
                check_cached_seed(record, expected)
        with patch("tree_mechanisms_pose_controls.read"), patch("tree_mechanisms_pose_controls.freeze_arm",
                                                                return_value={"seed": 101}):
            with self.assertRaisesRegex(ValueError, "Expected Flat policy seed 102"):
                load_flat(Path("run"), "cpu", Path("data"), {}, expected_policy_seed=102)

    def test_tree_multilayer_uses_leaf_ancestors_on_the_native_flat_grid(self):
        from tree_mechanisms_native_flat_pose import NativeFlatPose
        from tree_mechanisms_tree_multilayer_pose import TreeMultilayerPose

        tree = TreeMultilayerPose((8, 8, 8))
        flat = NativeFlatPose((8, 8, 8), multilayer=True)
        flat.load_state_dict(tree.state_dict(), strict=True)
        batch = fake_cache()
        expanded = dict(batch, h8=batch["h8"][:, [0, 0, 0, 0, 1, 1, 1, 1, 2, 2, 2, 2, 3, 3, 3, 3]],
                        h16=batch["h16"][:, [0, 0, 1, 1, 2, 2, 3, 3, 4, 4, 5, 5, 6, 6, 7, 7]])
        for observed, expected in zip(tree.landmarks(batch), flat.landmarks(expanded), strict=True):
            torch.testing.assert_close(observed, expected, rtol=0, atol=0)
        times, position, _ = tree.landmarks(batch)
        torch.testing.assert_close(times[0], torch.arange(17) * 1.25)
        edited = dict(batch, h16=batch["h16"].clone())
        edited["h16"][:, 2] += 2
        _, changed, _ = tree.landmarks(edited)
        unchanged = [i for i in range(17) if i not in (5, 6)]
        torch.testing.assert_close(position[:, unchanged], changed[:, unchanged], rtol=0, atol=0)
        self.assertFalse(torch.equal(position[:, 5:7], changed[:, 5:7]))
        with self.assertRaisesRegex(ValueError, "8 Tree nodes"):
            tree.landmarks(dict(batch, h16=expanded["h16"]))

    def test_tree_multilayer_comparison_averages_paired_seed_effects(self):
        from tree_mechanisms_tree_multilayer_pose import paired_multilayer

        flat = np.broadcast_to(np.arange(20)[None, :, None, None], (2, 20, 20, 2)).copy()
        tree = flat + np.array([3, -1])[:, None, None, None]
        result = paired_multilayer(tree, flat, np.arange(20), draws=32)
        for scope in ("first8", "full"):
            self.assertEqual(result[scope]["delta_by_seed"], [[3., 3.], [-1., -1.]])
            self.assertEqual(result[scope]["mean_delta"], [1., 1.])
            self.assertEqual(result[scope]["ci95"], [[1., 1.], [1., 1.]])

    def test_tree_multilayer_rejects_flat_cache_from_different_training_windows(self):
        from robomimic_can_replay import sha256, write_json
        from tree_mechanisms_tree_multilayer_pose import check_flat_cache

        training = dict(demo=np.array(["demo_1", "demo_2"]), start=np.array([4, 7]),
                        position=np.zeros((2, 21, 3)), rotation=np.zeros((2, 21, 3, 3)))
        windows = {"train": training, "valid": {**training, "demo": np.array(["demo_3", "demo_4"])}}
        with TemporaryDirectory() as directory:
            root = Path(directory)
            cache = root / "cache_manifest.json"
            shards = {}
            source = dict(seed=101)
            for split, data in windows.items():
                path = root / f"{split}.npz"
                np.savez(path, **data)
                shards[split] = dict(path=path.name, sha256=sha256(path))
            manifest = dict(status="completed", source=source, reference_cache_sha256="reference", shards=shards)
            write_json(cache, manifest)
            contract = dict(source=source, expected_policy_seed=101, cache_sha256=sha256(cache))
            check_flat_cache(cache, contract, "reference", windows)
            with self.assertRaisesRegex(ValueError, "registered pose bank"):
                check_flat_cache(cache, contract, "different-reference", windows)
            path = root / "train.npz"
            np.savez(path, **{**training, "start": np.array([5, 7])})
            shards["train"]["sha256"] = sha256(path)
            write_json(cache, manifest)
            contract["cache_sha256"] = sha256(cache)
            with self.assertRaisesRegex(ValueError, "train: start differs from the frozen pose bank"):
                check_flat_cache(cache, contract, "reference", windows)

    def test_square_local_residual_preserves_inputs_and_matches_global_at_gate_one(self):
        from k32_operator import CLIP, RMS_CAP
        from square_selfroll_operator import LocalGate, LocalResidual

        latent = torch.zeros(2, 20, 6)
        base = torch.cat((latent, torch.ones(2, 20, 1)), dim=-1)
        hidden = torch.randn(2, 16, 20, 7)
        weights = torch.randn(2, 20, 16).softmax(dim=-1)
        valid = torch.arange(8)[None] < torch.tensor([[8], [3]])
        operator = LocalResidual(7)
        initial = operator(base, latent, hidden, weights, valid)
        torch.testing.assert_close(initial, base, atol=0, rtol=0)
        initial[..., :6].sum().backward()
        gradient = operator.projection.weight.grad
        self.assertTrue(torch.isfinite(gradient).all())
        self.assertGreater(gradient.norm().item(), 0)
        with torch.no_grad():
            operator.projection.weight[:, 0] = 1.
            global_edit = operator(base, latent, hidden, weights, valid)
            one = torch.ones(2, 1, 16)
            leaf_edit = operator(base, latent, hidden, weights, valid, gates=one)
            off = operator(base, latent, hidden, weights, valid, gates=torch.zeros_like(one))
            torch.testing.assert_close(off, base, atol=0, rtol=0)
            torch.testing.assert_close(leaf_edit, global_edit, atol=0, rtol=0)
            torch.testing.assert_close(leaf_edit[..., 6], base[..., 6], atol=0, rtol=0)
            torch.testing.assert_close(leaf_edit[1, 3:], base[1, 3:], atol=0, rtol=0)
            for row, mask in zip(leaf_edit[:, :8, :6], valid, strict=True):
                self.assertLessEqual(row[mask].abs().max().item(), CLIP + 1e-7)
                self.assertAlmostEqual(row[mask].square().mean().sqrt().item(), RMS_CAP, places=6)
            gates = [LocalGate(7, mode) for mode in ("scalar", "time", "leaf", "branch")]
            self.assertEqual(len({sum(p.numel() for p in gate.parameters()) for gate in gates}), 1)
            branch = gates[-1](hidden, weights, valid).unflatten(-1, (4, 4))
            torch.testing.assert_close(branch, branch[..., :1].expand_as(branch))

    def test_square_selfroll_parity_checks_the_real_readout_path(self):
        from robomimic_actions import simulator_actions
        from robomimic_bar_fitcheck import POSITION_OFFSET
        from square_selfroll_parity import ParityPlans, checked_readout

        model = fake_square()
        inputs = k26_model.fake_batch(torch, B=1, pad=0)
        state = np.zeros(8, dtype=np.float32)

        @torch.inference_mode()
        def plan(batch, observation):
            output = model(batch, POSITION_OFFSET, k21_model.state11(observation[None]), exit_depth=24)
            grip = torch.where(output["grip_logit"].gt(0), 1., -1.)
            actions = torch.cat((output["arm"], grip[..., None]), dim=-1)
            return simulator_actions(actions[0].numpy())

        baseline = plan(inputs, state)
        policy = SimpleNamespace(model=model, device=torch.device("cpu"), dtype=torch.float32,
                                 plan_chunk=plan, start_episode=lambda: None)
        parity = ParityPlans(policy)
        policy.start_episode()
        self.assertEqual(policy.plan_chunk(inputs, state).tobytes(), baseline.tobytes())
        self.assertIsNotNone(policy.first_plan_sha256)
        changed = baseline.copy()
        changed[0, 6] *= -1
        with self.assertRaisesRegex(ValueError, "captured readout differs"):
            checked_readout(parity.policy, inputs, state, changed)

    def test_square_selfroll_four_edits_share_the_bounded_prefix(self):
        from square_selfroll_collect import BRANCHES, bank_prefix, edit_plan

        base = torch.zeros(1, 20, 7)
        base[..., 6] = 1
        weights = torch.zeros(1, 20, 16)
        weights[:, :, 3] = 1
        features = dict(base=base, weights=weights)
        with torch.inference_mode():
            plans = [edit_plan(features, 72000, 64, branch) for branch in BRANCHES]
        self.assertEqual(plans[0].tobytes(), base[0].numpy().tobytes())
        np.testing.assert_allclose(plans[1][:8, :6], -plans[2][:8, :6], atol=0, rtol=0)
        np.testing.assert_allclose(plans[3][:8, :6], -plans[4][:8, :6], atol=0, rtol=0)
        self.assertFalse(np.array_equal(plans[1], plans[3]))
        for plan in plans:
            np.testing.assert_array_equal(plan[:, 6], base[0, :, 6].numpy())
            np.testing.assert_array_equal(plan[8:], base[0, 8:].numpy())
        rows = [dict(seed=72000 + i, state_sha256=str(i)) for i in range(256)]
        self.assertEqual(bank_prefix(dict(rows=rows), [], 128), rows[:128])
        with self.assertRaisesRegex(ValueError, "repeats state_sha256"):
            bank_prefix(dict(rows=rows), [dict(rows=[dict(seed=70100, state_sha256="0")])], 128)

    def test_square_selfroll_replays_the_fork_and_checks_the_placebo(self):
        from contextlib import contextmanager
        from tempfile import TemporaryDirectory
        from unittest.mock import patch

        from square_selfroll_collect import CAMERAS, PROPRIO, BRANCHES, collect_scene
        from robomimic_can_bar_eval import observation_fingerprint

        class Environment:
            def __init__(self):
                self.position = 0.

            def observation(self):
                return {key: np.array([self.position]) for key in (*CAMERAS, *PROPRIO)}

            def get_state(self):
                return {"states": np.array([self.position])}

            def step(self, action):
                self.position += 1 + float(action[0])
                action[0] = 999
                return self.observation(), 0., False, {}

            def is_success(self):
                return {"task": False}

        class Policy:
            def start_episode(self):
                self.step = 0

            def plan_chunk(self, _, state):
                command = np.zeros((20, 7), dtype=np.float32)
                command[:, 0] = state[0] / 100
                return command

            def __call__(self, *, ob):
                if self.step % 8 == 0:
                    self.plan = self.plan_chunk(None, ob[PROPRIO[0]])
                action = self.plan[self.step % 8]
                self.step += 1
                return action

        @contextmanager
        def scene(create, seed):
            env = create()
            yield env, env.observation(), "original"

        def capture(_, inputs, state, command):
            weights = torch.zeros(1, 20, 16)
            weights[:, :, 4] = 1
            return dict(base=torch.as_tensor(command)[None], weights=weights)

        row = dict(seed=72000, state_sha256="original",
                   **observation_fingerprint(Environment().observation(), CAMERAS, PROPRIO))
        with TemporaryDirectory() as tmp, patch("square_selfroll_collect.seeded_scene", side_effect=scene), \
                patch("square_selfroll_collect.checked_readout", side_effect=capture):
            path = Path(tmp) / "scene.npz"
            result = collect_scene(Policy(), Environment, row, 24, 8, path)
            self.assertEqual(tuple(result["branches"]), BRANCHES)
            with np.load(path, allow_pickle=False) as data:
                np.testing.assert_array_equal(data["keep_actions"], data["placebo_actions"])
                self.assertFalse(np.array_equal(data["keep_actions"][8:16], data["edit0_actions"][8:16]))
                for branch in BRANCHES:
                    np.testing.assert_array_equal(data[f"{branch}_actions"][:8], data["prefix_actions"])

    def test_square_selfroll_rejects_changed_fork_features_and_invalid_resume(self):
        from robomimic_can_replay import sha256
        from square_selfroll_collect import check_fork_evidence, validate_prefix

        features = dict(base=np.zeros((20, 7)), weights=np.zeros((20, 16)))
        check_fork_evidence(features, features)
        changed = dict(features, weights=features["weights"].copy())
        changed["weights"][0, 0] = .1
        with self.assertRaisesRegex(ValueError, "different K-34 readout"):
            check_fork_evidence(changed, features)

        with TemporaryDirectory() as tmp:
            out = Path(tmp)
            archive = out / "scene_72000.npz"
            archive.write_bytes(b"recorded")
            row = dict(seed=72000, state_sha256="state")
            contract = dict(bank="frozen")
            episode = dict(row, file=archive.name, sha256=sha256(archive), eligible=False, branches={})
            report = dict(status="incomplete", contract=contract, target=128, episodes=[episode])
            validate_prefix(report, contract, [row], out, 256)
            with self.assertRaisesRegex(ValueError, "not a valid prefix"):
                validate_prefix(dict(report, status="completed"), contract, [row], out, 256)
            with self.assertRaisesRegex(ValueError, "episode archive is invalid"):
                validate_prefix(dict(report, episodes=[dict(episode, file="../scene_72000.npz")]),
                                contract, [row], out, 256)
            archive.write_bytes(b"modified")
            with self.assertRaisesRegex(ValueError, "episode archive is invalid"):
                validate_prefix(report, contract, [row], out, 256)

    def test_square_ppo_pilot_resumes_and_honors_physical_budget(self):
        from types import SimpleNamespace
        from unittest.mock import patch

        import run_square_residual_ppo as runner
        import torch
        from smolvla_prepare import read

        args = SimpleNamespace(mode="hierarchical", seed=101, budget=34)
        policy = SimpleNamespace(device=torch.device("cpu"), center=[0., 0.])
        train = [{"seed": n} for n in range(8)]
        evaluation = [{"seed": 80}, {"seed": 81}]
        baseline = {"evaluation": [dict(seed=80, success=False), dict(seed=81, success=True)]}

        def play(_policy, _factory, row, limit, actor, mode, generator, *, train=False):
            steps, success = limit, row["seed"] % 2 == (1 if train else 0)
            episode = dict(seed=row["seed"], success=success, steps=steps, done=False)
            context = torch.zeros((1, 2 + 8 * 7))
            profile = torch.ones((1, 8, 3)) / 3
            with torch.no_grad():
                dist, value = actor(context, profile)
                sample = dist.mean + torch.randn(dist.mean.shape, generator=generator)
                trajectory = [(context[0], profile[0], sample[0], dist.log_prob(sample)[0], value[0])]
            return episode, trajectory

        def interrupted(*args, **kwargs):
            if args[2]["seed"] == 4:
                raise RuntimeError("interrupted between updates")
            return play(*args, **kwargs)

        with TemporaryDirectory() as directory:
            root = Path(directory)
            out, resume = root / "pilot.json", root / "resume.pt"
            common = (args, policy, None, train, evaluation, 8, {"test": 1}, baseline, out, resume)
            with patch.object(runner, "play", side_effect=interrupted):
                with self.assertRaisesRegex(RuntimeError, "interrupted"):
                    runner.train_and_evaluate(*common)
            self.assertEqual(read(out)["physical_steps"], 32)
            with patch.object(runner, "play", side_effect=play) as replay:
                runner.train_and_evaluate(*common)
            self.assertEqual([call.args[2]["seed"] for call in replay.call_args_list], [4, 80, 81])
            final = read(out)
            self.assertEqual(final["status"], "completed")
            self.assertEqual(final["physical_steps"], 34)
            self.assertTrue(final["episodes"][-1]["budget_truncated"])
            self.assertEqual(final["paired"], {"wins": 1, "losses": 1, "baseline_successes": 1})

    def test_square_ppo_controls_share_capacity_and_action_limits(self):
        from k32_operator import CLIP, RMS_CAP
        from square_residual_ppo import ResidualActorCritic, clipped_loss, correction_profiles, edited_plan

        base = torch.zeros(2, 20, 7)
        base[..., 6] = -1
        plan = dict(base=base, **{f"w{depth}": torch.rand(2, 20, n) for depth, n in ((8, 4), (16, 8), (24, 16))})
        valid = torch.arange(8)[None] < torch.tensor([[8], [3]])
        model = ResidualActorCritic(10)
        for mode, nodes in (("time", 8), ("leaf", 16), ("hierarchical", 28)):
            profiles = correction_profiles(plan, mode)
            self.assertEqual(profiles.shape, (2, 8, nodes))
            torch.testing.assert_close(profiles.sum(-1), torch.ones(2, 8))
            distribution, value = model(torch.zeros(2, 10), profiles)
            sample = 100 * torch.ones(2, nodes, 6)
            zero = torch.zeros_like(sample)
            torch.testing.assert_close(edited_plan(base, profiles, zero, valid), base, atol=0, rtol=0)
            corrected = edited_plan(base, profiles, sample, valid)
            torch.testing.assert_close(corrected[..., 6], base[..., 6], atol=0, rtol=0)
            torch.testing.assert_close(corrected[1, 3:], base[1, 3:], atol=0, rtol=0)
            self.assertLessEqual(corrected[..., :6].abs().max().item(), CLIP + 1e-7)
            self.assertAlmostEqual(corrected[0, :8, :6].square().mean().sqrt().item(), RMS_CAP, places=6)
            example = distribution.sample()
            logp = distribution.log_prob(example).detach()
            policy, critic = clipped_loss(distribution, value, example, logp, torch.tensor([1., -1.]), torch.ones(2))
            (policy + critic).backward()
        self.assertTrue(torch.isfinite(model.actor[-1].weight.grad).all())

    def test_square_ppo_clipping_keeps_saturated_ratio_gradient_finite(self):
        from torch.distributions import Independent, Normal
        from square_residual_ppo import clipped_loss

        means = torch.zeros(2, 1, 1, requires_grad=True)
        distribution = Independent(Normal(means, 1), 2)
        sample = torch.ones_like(means, requires_grad=True)
        old = distribution.log_prob(sample).detach() + torch.tensor([-1000., 1000.])
        policy, critic = clipped_loss(distribution, torch.zeros(2, requires_grad=True), sample, old,
                                      torch.tensor([1., -1.]), torch.zeros(2))
        self.assertAlmostEqual(policy.item(), -.2, places=6)
        (policy + critic).backward()
        self.assertTrue(torch.isfinite(means.grad).all())
        self.assertIsNone(sample.grad)

    def test_square_ppo_inactive_nodes_do_not_change_the_policy_ratio(self):
        from square_residual_ppo import ResidualActorCritic

        model = ResidualActorCritic(2)
        context = torch.zeros(1, 2)
        profiles = torch.zeros(1, 8, 2)
        profiles[:, :, 0] = 1
        old, _ = model(context, profiles)
        with torch.no_grad():
            model.actor[-1].bias.fill_(1)
            model.log_std.fill_(-1)
        current, _ = model(context, profiles)
        sample = torch.ones(1, 2, 6)
        old_terms = old.base_dist.log_prob(sample)
        current_terms = current.base_dist.log_prob(sample)
        torch.testing.assert_close(old_terms[:, 1], current_terms[:, 1], atol=0, rtol=0)
        self.assertFalse(torch.equal(old_terms[:, 0], current_terms[:, 0]))

    def test_conditional_edits_affect_only_the_selected_subtree(self):
        batch = fake_cache()
        model = ParentDelta([8, 8, 8])
        node = torch.ones(2, dtype=torch.int64)
        edit = torch.full((2, 6), .1)
        _, original = model(batch)
        for level in range(3):
            _, revised = model(batch, (level, node, edit))
            width = 4 >> level
            self.assertTrue(torch.equal(original[:, :, :width], revised[:, :, :width]))
            self.assertTrue(torch.equal(original[:, :, 2*width:], revised[:, :, 2*width:]))
            torch.testing.assert_close(*model.interventions(batch, level, node, edit, inherit=False), atol=1e-6, rtol=0)
            torch.testing.assert_close(*model.interventions(batch, level, node, edit * 0), atol=0, rtol=0)
            t, p = model.interventions(batch, level, node, edit)
            if level == 2:
                torch.testing.assert_close(t, p, atol=1e-6, rtol=0)
            else:
                self.assertGreater(float((t - p).abs().max().detach()), 1e-5)
            for commands in model.edited_actions(batch, level, node, edit * 0):
                self.assertTrue(torch.equal(commands[..., :6], batch["dense_arm"]))
                self.assertTrue(torch.equal(commands[..., 6], batch["dense_y"][..., 6]))

    def test_pose_predictions_see_only_the_initial_pose(self):
        batch = fake_cache()
        model = PoseProbe([8, 8, 8])
        other = dict(batch, position=batch["position"].clone())
        other["position"][:, 1:] = 100
        for nested in (True, False):
            predicted = model(batch, nested=nested)
            torch.testing.assert_close(predicted, model(other, nested=nested), atol=0, rtol=0)
            distance, angle = pose_errors(predicted, batch)
            self.assertEqual(tuple(distance.shape), (2, 20))
            model.zero_grad()
            (distance + angle).mean().backward()
            self.assertTrue(all(torch.isfinite(p.grad).all() for p in model.parameters()))

    def test_route_schedule_and_archive_inventory(self):
        self.assertEqual(len(stages()), 46)
        sample = balanced_cuts(101, 108)
        for block in sample.reshape(3, 36):
            self.assertEqual(sorted(block), list(range(36)))
        with TemporaryDirectory() as temp:
            root = Path(temp)
            archive = root / "reports/k35/analysis.json"
            archive.parent.mkdir(parents=True)
            archive.write_text("{}")
            result = archive_scan(root)["files"]
            self.assertEqual(result["reports/k35/analysis.json"]["status"], "verified_bytes")
            self.assertEqual(result["data/k32/runs/T_s0/final.pt"]["status"], "missing")

    def test_initial_k35_fixed_cut_is_selected_on_train_only(self):
        from tree_mechanisms_k35_panel import summarize_panel

        a = dict(loss=1.0, arm8_mae=0.2)
        b = dict(loss=2.0, arm8_mae=0.1)
        panel = {"train": [{"routes": [a, b]}],
                 "valid": [{"routes": [b, a], "dense": {"L16": b, "L24": a}}]}
        result = summarize_panel(panel)
        self.assertEqual(result["c_train"], 0)
        self.assertEqual(result["validation"], dict(fixed=b, oracle=a, L16=b, L24=a))


class MechanismReview(unittest.TestCase):
    def test_round_robin_stops_inside_last_round(self):
        from unittest.mock import patch
        import sys
        from tree_mechanisms_cache import sampled_rows
        from contextlib import nullcontext
        obs = {"obs/robot0_eef_pos": range(30)}
        demos = {f"demo_{d}": obs for d in range(200)}
        keys = list(demos)
        splits = {s: [("square", name, t) for name in names for t in range(11)]
                  for s, names in (("train", keys[:180]), ("valid", keys[180:]))}
        w = SimpleNamespace(splits=splits)
        fake = SimpleNamespace(File=lambda *a: nullcontext({"data": demos}))
        with patch.dict(sys.modules, h5py=fake):
            for split, size in (("train", 512), ("valid", 160), ("train", 64), ("valid", 32)):
                ids = sampled_rows(w, "test", split, size, 101)
                self.assertEqual(len(set(ids)), size)
                self.assertEqual(ids, sampled_rows(w, "test", split, size, 101))
                self.assertTrue(all(w.splits[split][i][2] < 10 for i in ids))
            with self.assertRaises(ValueError):
                sampled_rows(w, "test", "valid", 201, 101)

    def test_bounded_edits_match_k32_per_example(self):
        import k32_operator
        from tree_mechanisms_probes import limited_prefix
        shift = torch.randn(4, 20, 6)
        shift[0].zero_()
        shift[1].mul_(.001)
        expected = torch.stack([k32_operator.limit(torch, d[:8])[0] for d in shift])
        torch.testing.assert_close(limited_prefix(shift), expected, atol=1e-7, rtol=0)
        batch = fake_cache()
        model = ParentDelta([8, 8, 8])
        for out in model.edited_actions(batch, 0, torch.zeros(2, dtype=torch.long), torch.ones(2, 6)):
            self.assertTrue(torch.equal(out[:, 8:, :6], batch["dense_arm"][:, 8:]))
            self.assertTrue(torch.equal(out[..., 6], batch["dense_y"][..., 6]))

    def test_gate_failure_stops_selector_stage(self):
        from unittest.mock import patch
        import json
        import k35_selector
        from tree_mechanisms_routes import selectors
        from robomimic_can_replay import sha256
        with TemporaryDirectory() as temp:
            folder = Path(temp)
            report = dict(eligible=True, c_train=0, shards={})
            for split in ("train", "valid"):
                path = folder / (split + ".npz")
                x = np.zeros((6, 36))
                np.savez(path, indices=np.arange(6), demo=[split + str(i) for i in range(6)],
                         J=x, arm8=x, roots=x, iv_root=x, iv_mid=x, mids_by_root=x)
                report["shards"][split] = dict(path=path.name, sha256=sha256(path))
            oracle_path = folder / "oracle.json"
            oracle_path.write_text(json.dumps(report))
            def save(*args):
                (folder / "selector.pt").write_bytes(b"stub")
                return "stub"
            with patch.object(k35_selector, "train_selectors", return_value={"fold_report": []}), \
                    patch.object(k35_selector, "choose", return_value=(None, None, np.zeros(6, dtype=int))), \
                    patch.object(k35_selector, "save_bundle", side_effect=save):
                result = selectors(oracle_path, folder)
                self.assertFalse(result["eligible"])
                self.assertEqual(result["status"], "stopped")

    def test_indirect_cache_receipt_is_required(self):
        from unittest.mock import patch
        import json
        import sys
        import tree_mechanisms as tm
        with TemporaryDirectory() as temp:
            folder = Path(temp)
            plan = folder / "plan.json"
            plan.write_text(json.dumps(dict(output=temp, code=tm.source_hashes())))
            files = {}
            for stage in ("X01", "X03", "X07", "D01"):
                path = folder / stage / tm.OUTPUTS[stage]
                path.parent.mkdir()
                path.write_text(json.dumps(dict(status="completed")))
                files[stage] = path
                deps = tm.stages()[stage]["requires"].split()
                receipt = dict(plan_sha256=tm.sha256(plan), result_sha256=tm.sha256(path),
                               inputs={d: tm.sha256(files[d]) for d in deps})
                path.with_name("receipt.json").write_text(json.dumps(receipt))
            files["X07"].with_name("receipt.json").unlink()
            with patch.object(sys, "argv", ["runner", "run", "--plan", str(plan), "--stage", "D02"]):
                with self.assertRaisesRegex(ValueError, "upstream receipt"):
                    tm.main()


class SquareTraceReview(unittest.TestCase):
    def test_render_drift_map_counts_pixels_and_maximum_intensity(self):
        from robomimic_square_render_probe import image_delta

        a = np.zeros((3, 2, 2, 3), dtype=np.uint8)
        b = a.copy()
        b[1, 0, 1, :] = [255, 2, 3]
        b[2, 0, 1, 1] = 17
        summary, counts, maximum = image_delta(a, b)
        self.assertEqual((summary["different_frames"], summary["first_difference"],
                          summary["max_changed_pixels"], summary["max_abs"]), (2, 1, 1, 255))
        np.testing.assert_array_equal(counts, [[0, 2], [0, 0]])
        np.testing.assert_array_equal(maximum, [[0, 255], [0, 0]])

    @staticmethod
    def pair():
        values = dict(plan_steps=np.array([0, 8]), states=np.zeros((17, 4)),
                      commands=np.zeros((16, 7)), plans=np.zeros((2, 20, 7)),
                      success_by_step=np.zeros(16, dtype=bool), pose=np.zeros((2, 3)),
                      rgb=np.zeros((2, 2, 2, 3), dtype=np.uint8))
        return {f"{side}_{k}": v.copy() for side in ("a", "b") for k, v in values.items()}

    def test_tail_difference_is_not_an_executed_command(self):
        from robomimic_square_aa_trace import diagnose_pair
        a = self.pair()
        a["b_plans"][0, 19, 0] = 1
        report = diagnose_pair(a, ("a", "b"), ("rgb",), ("pose",))
        self.assertEqual(report["first_plan_step"], 0)
        self.assertIsNone(report["first_plan_prefix8_step"])
        self.assertIsNone(report["first_executed_command_step"])
        self.assertIsNone(report["first_physics_step"])

    def test_rgb_only_before_state_divergence_includes_trigger_frame(self):
        from robomimic_square_aa_trace import diagnose_pair
        a = self.pair()
        a["b_rgb"][0, 0, 0, 1] = 1
        a["b_rgb"][1] = 255
        a["b_plans"][0, 2, 1] = a["b_commands"][2, 1] = 0.1
        a["b_states"][3:] = 1
        a["b_success_by_step"][4] = True
        report = diagnose_pair(a, ("a", "b"), ("rgb",), ("pose",))
        self.assertEqual(report["first_plan_prefix8_step"], 0)
        self.assertEqual(report["first_executed_command_step"], 2)
        self.assertEqual(report["first_physics_step"], 3)
        self.assertEqual(report["first_success_signal_step"], 5)
        self.assertEqual(report["rgb"]["rgb"]["max_abs"], 255)
        stats = report["rgb_same_prefix"]["rgb"]
        self.assertEqual((stats["frames"], stats["max_abs"], stats["zero_frames_by_side"]), (1, 1, [1, 0]))

    def test_fixed_pair_signals_length_and_proprio_are_independent(self):
        from robomimic_square_aa_trace import diagnose_pair
        a = self.pair()
        a["a_plans"] = a["b_plans"] = np.empty(0)
        a["b_pose"][1] = 1
        for key in ("b_commands", "b_states", "b_success_by_step"):
            a[key] = a[key][:-1]
        report = diagnose_pair(a, ("a", "b"), ("rgb",), ("pose",))
        self.assertEqual(report["first_termination_step"], 15)
        self.assertEqual(report["first_proprio_step"], 8)
        self.assertEqual(report["rgb_same_prefix"]["rgb"]["frames"], 1)
        a["a_plan_steps"][1] = 0
        with self.assertRaisesRegex(ValueError, "replan history"):
            diagnose_pair(a, ("a", "b"), ("rgb",), ("pose",))

    def test_archived_diagnostic_end_to_end(self):
        import json
        from robomimic_square_aa_trace import analyze_traces, sha256
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            payload = {f"{mode}_{k}": v for k, v in self.pair().items() for mode in ("closed", "fixed")}
            payload["fixed_a_plans"] = payload["fixed_b_plans"] = np.empty(0)
            payload["fixed_b_commands"][0, 0] = 1
            rows = []
            for seed in range(16):
                path = root / f"seed_{seed}.npz"
                np.savez_compressed(path, **payload)
                rows.append(dict(seed=seed, archive=path.name, archive_sha256=sha256(path)))
            report = dict(status="completed", rows=rows, observations=dict(rgb=["rgb"], proprio=["pose"]))
            (root / "summary.json").write_text(json.dumps(report))
            result = analyze_traces(root)
            json.dumps(result, allow_nan=False)
            self.assertFalse(result["rows"][0]["fixed_replay"]["matches_source_commands"])
            self.assertEqual(result["rows"][0]["fixed_replay"]["first_executed_command_step"], 0)

    def test_a02_rejects_nonfinite_grip_even_when_sign_matches(self):
        from unittest.mock import patch
        import tree_mechanisms_square as sq
        policy = SimpleNamespace(model=fake_square(), device=torch.device("cpu"), dtype=torch.float32)
        windows = SimpleNamespace(splits={"valid": [("square", "demo_0", 0)]})
        batch = k26_model.fake_batch(torch, B=1, pad=0)
        reference = sq.masked_reference

        def broken(*args):
            out = reference(*args)
            logit = out["grip_logit"]
            logit[0, 0] = float("inf") if logit[0, 0] > 0 else float("nan")
            return out

        with patch.object(sq, "window_inputs", return_value=(batch, np.zeros((1, 8), np.float32), None)), \
             patch.object(sq, "masked_reference", broken), self.assertRaisesRegex(FloatingPointError, "grip_logit"):
            sq.route_parity(policy, windows, rows=1)

    def test_square_camera_swap_replays_a_matched_prefix(self):
        from robomimic_square_rgb_probe import compare_observations, select_observations

        class FakePolicy:
            execute = 8

            def __init__(self):
                vlm = SimpleNamespace(get_image_features=lambda images: images.float())
                self.model = SimpleNamespace(bar=SimpleNamespace(vlm=vlm))

            def start_episode(self):
                pass

            def forward(self, inputs, state):
                features = self.model.bar.vlm.get_image_features(inputs["pixels"])
                return dict(arm=features[1].expand(20, 7), grip_logit=features[1].expand(20))

            def plan_chunk(self, inputs, state):
                return self.forward(inputs, state)["arm"].contiguous().numpy()

            def __call__(self, ob):
                inputs = dict(pixels=torch.tensor([ob[k][0, 0, 0] for k in ("external", "wrist")]))
                return self.plan_chunk(inputs, ob["pose"])[0]

        a = self.pair()
        for side in ("a", "b"):
            a[f"{side}_external"] = a[f"{side}_rgb"].copy()
            a[f"{side}_wrist"] = a[f"{side}_rgb"].copy()
        a["b_external"][1], a["b_wrist"][1] = 2, 3
        a["b_plans"][1], a["b_commands"][8:] = 3, 3
        archive = {f"closed_{key}": value for key, value in a.items()}
        example = select_observations(archive, ("external", "wrist"), ("pose",), 8)
        self.assertEqual((example["replan_step"], example["command_step"]), (8, 8))
        replay = compare_observations(FakePolicy(), example)
        self.assertEqual(replay["matches_archived_prefix"], {"AA": True, "BB": True})
        self.assertIsNone(replay["prefix_comparisons"]["AA-BA"]["first_different_command"])
        self.assertEqual(replay["prefix_comparisons"]["AA-AB"]["first_different_command"], 0)
        self.assertTrue(all(all(report.values()) for report in replay["repeat_stability"].values()))
        archive["closed_b_pose"][1] = 1
        with self.assertRaisesRegex(ValueError, "Proprioception"):
            select_observations(archive, ("external", "wrist"), ("pose",), 8)


class ReviewRegression(unittest.TestCase):
    def test_feedback_recovery_is_paired_by_executed_command_offset(self):
        from robomimic_square_pose_feedback import paired_recovery

        common = dict(position=[0, 0, 0], rotation=np.eye(3).tolist(), grasp=True)
        normal = [dict(common, offset=i) for i in range(1, 9)]
        disturbed = [dict(common, offset=i, position=[0.003, 0, 0], grasp=i != 2) for i in range(1, 5)]
        result = paired_recovery(normal, disturbed)
        self.assertEqual([row["offset"] for row in result["trajectory"]], [1, 4])
        self.assertEqual(result["grasp_loss_offsets"], [2])
        self.assertAlmostEqual(result["trajectory"][0]["position_mm"], 3.0)

    def test_learned_feedback_starts_at_zero_and_is_bounded(self):
        from k28_square_feedback_fit import FeedbackResidual

        model = FeedbackResidual()
        context, error = torch.randn(4, 19), torch.randn(4, 6)
        self.assertTrue(torch.equal(model(context, error), torch.zeros_like(error)))
        with torch.no_grad():
            model.head[-1].weight.fill_(100)
        self.assertTrue(torch.equal(model(context, torch.zeros_like(error)), torch.zeros_like(error)))
        self.assertLessEqual(float(model(context, error).abs().max().detach()), 0.20000001)

    def test_k28_control_preserves_bank_order_and_flat_capacity(self):
        from tree_mechanisms_pose_controls import fixed_window_indices, temporal_control

        windows = SimpleNamespace(splits={"valid": [("square", "demo_2", 3), ("square", "demo_3", 1)]})
        saved = dict(demo=np.array(["demo_3", "demo_2"]), start=np.array([1, 3]))
        self.assertEqual(fixed_window_indices(windows, "valid", saved), [1, 0])
        with self.assertRaisesRegex(ValueError, "windows missing"):
            fixed_window_indices(windows, "valid", dict(saved, start=np.array([1, 4])))
        data = {f"h{depth}": np.broadcast_to(np.arange(16, dtype=np.float32)[None, :, None], (2, 16, 8))
                for depth in (8, 16, 24)}
        flat = temporal_control(data, "flat")
        self.assertEqual([flat[f"h{depth}"].shape[1] for depth in (8, 16, 24)], [4, 8, 16])
        np.testing.assert_array_equal(flat["h8"][0, :, 0], [1.5, 5.5, 9.5, 13.5])
        np.testing.assert_array_equal(flat["iv8"][0, :, 1], [5, 10, 15, 20])
        self.assertFalse(np.shares_memory(flat["iv8"], flat["iv16"]))

    def test_pose_feedback_preserves_grip_and_uses_bounded_world_frame_delta(self):
        from scipy.spatial.transform import Rotation
        from robomimic_square_pose_feedback import corrected_action

        action = np.array([0.95, 0.0, 0.0, 0.0, 0.0, 0.0, -1], dtype=np.float32)
        p, r = np.zeros(3), np.eye(3)
        scale = np.array([.05, .05, .05, .5, .5, .5], dtype=np.float32)
        unchanged = corrected_action(action, (p, r), (p, r), scale)
        np.testing.assert_array_equal(unchanged, action)
        desired = (np.array([0.1, -0.1, 0.0]), Rotation.from_rotvec([0.05, 0, 0]).as_matrix())
        adjusted = corrected_action(action, desired, (p, r), scale)
        np.testing.assert_allclose(adjusted, [1, -.2, 0, .1, 0, 0, -1], atol=1e-7)

    def test_position_landmarks_record_successive_refinements(self):
        from tree_mechanisms_pose_controls import position_landmarks

        data = {name: value[:1] for name, value in fake_cache().items()}
        levels = position_landmarks(PoseProbe([8, 8, 8]), data)
        self.assertEqual([len(levels[depth][0]) for depth in (8, 16, 24)], [5, 9, 17])
        np.testing.assert_array_equal(levels[8][0], levels[24][0][::4])
        np.testing.assert_array_equal(levels[8][1], levels[24][1][::4])

    def test_overlay_does_not_rewrite_timed_k34(self):
        from tree_mechanisms_k35_panel import isolated_compact
        from tree_mechanisms_routes import overlay

        torch.manual_seed(101)
        dense = fake_square()
        batch = k26_model.fake_batch(torch, B=1, pad=0, seed=123)
        state = k21_model.state11(np.zeros((1, 8), np.float32))
        with torch.inference_mode(), TemporaryDirectory() as temp:
            before = dense(batch, 1, state, exit_depth=24)["arm"].clone()
            compact = isolated_compact(dense)
            params = {k: p.clone() for k, p in compact.named_parameters() if p.requires_grad}
            for name, p in params.items():
                if name.startswith("bar."):
                    p.add_(torch.randn_like(p) * .01)
            path = Path(temp) / "weights.pt"
            torch.save(dict(weights=params), path)
            overlay(compact, path)
            self.assertTrue(torch.equal(before, dense(batch, 1, state, exit_depth=24)["arm"]))
            self.assertFalse(torch.equal(before, compact.source_forward(batch, 1, state)["arm"]))

    def test_fixed_route_sign_and_root_contribution(self):
        from tree_mechanisms_k35_panel import loss_pair, verify_fixed_routes

        model = compact_from_square(fake_square())
        batch = k26_model.fake_batch(torch, B=1, pad=0)
        state = k21_model.state11(np.zeros((1, 8), np.float32))
        with torch.inference_mode():
            output = model(batch, 1, state, cuts=[12])
            verify_fixed_routes(dict(fixed_no_selector=output, fixed_with_selector=output), 12)
            altered = dict(output, grip_logit=output["grip_logit"] + 1)
            with self.assertRaisesRegex(ValueError, "grip_logit"):
                verify_fixed_routes(dict(fixed_no_selector=altered, fixed_with_selector=output), 12)
            target = torch.zeros(1, 20, 7)
            target[0, :10, 6] = torch.tensor([-1, 1, 0, -1, -1, -1, -1, -1, 1, -1])
            valid = torch.ones(1, 20, dtype=torch.bool)
            valid[:, 9:] = False
            output["grip_logit"].zero_()
            metrics = loss_pair(output, target, valid)
            self.assertEqual((metrics["switches8"], metrics["wrong_sign8"]), (1, 1))
            self.assertEqual((metrics["switches20"], metrics["wrong_sign20"]), (2, 2))
            roots = output["term_roots"][0]
            expected = output["snap"]["W0"][0, :8][:, roots].sum(-1).mean()
            self.assertAlmostEqual(metrics["terminal_root_mass8"], float(expected), places=6)

    def test_render_probe_uses_policy_orientation_without_new_render(self):
        from robomimic_square_render_probe import CAMERAS, policy_images

        class Wrapper:
            def get_observation(self, *, di):
                return {"object": di["object-state"], **{key: di[key][::-1].copy() for key in CAMERAS}}

        raw = {key: np.arange(18, dtype=np.uint8).reshape(3, 2, 3) + i for i, key in enumerate(CAMERAS)}
        for convention in (-1, 1):
            images = policy_images(Wrapper(), raw, convention, {"object": np.zeros(24)})
            for key in CAMERAS:
                np.testing.assert_array_equal(images[key], raw[key][::convention][::-1])

    def test_selector_rejects_replaced_upstream_report(self):
        import json
        from robomimic_can_replay import sha256
        from tree_mechanisms import OUTPUTS, stages
        from tree_mechanisms_k35_panel import check_stages

        with TemporaryDirectory() as temp:
            root = Path(temp)
            hashes = {}
            for stage in ("X01", "X03", "A01", "A02", "A03", "A04", "A05"):
                path = root / stage / OUTPUTS[stage]
                path.parent.mkdir()
                path.write_text(json.dumps(dict(status="completed", eligible=True, stage=stage)))
                hashes[stage] = sha256(path)
                inputs = {s: hashes[s] for s in stages()[stage]["requires"].split()}
                pin = dict(plan_sha256="plan", result_sha256=hashes[stage], inputs=inputs)
                path.with_name("receipt.json").write_text(json.dumps(pin))
            self.assertEqual(check_stages(root, "plan", "A05"), hashes)
            (root / "A02" / OUTPUTS["A02"]).write_text('{"status":"completed"}')
            with self.assertRaisesRegex(ValueError, "A02"):
                check_stages(root, "plan", "A05")


class D03Review(unittest.TestCase):
    def test_osc_delta_metadata_and_runtime_must_agree(self):
        from robomimic_square_pose_feedback import osc_scale, check_runtime_osc

        scale = [.05] * 3 + [.5] * 3
        cfg = dict(type="OSC_POSE", input_ref_frame="world", input_type="delta", input_min=-1, input_max=1,
                   output_max=scale, output_min=[-x for x in scale])
        parent = dict(env_metadata=dict(env_kwargs=dict(controller_configs=dict(body_parts=dict(right=cfg)))))
        expected = osc_scale(parent)
        osc = SimpleNamespace(**cfg, name="OSC_POSE", control_dim=6)
        env = SimpleNamespace(base_env=SimpleNamespace(robots=[SimpleNamespace(part_controllers={"right": osc})]))
        check_runtime_osc(env, expected)
        osc.input_ref_frame = "base"
        with self.assertRaisesRegex(ValueError, "live Square"):
            check_runtime_osc(env, expected)
        cfg.update(control_delta=True, input_type="absolute")
        with self.assertRaisesRegex(ValueError, "OSC"):
            osc_scale(parent)
        del cfg["input_type"]
        np.testing.assert_array_equal(osc_scale(parent), expected)

    def test_pilot_bank_rejects_reused_seeds_and_states(self):
        from robomimic_square_pose_feedback import pilot_rows

        pilot = dict(rows=[dict(seed=i, state_sha256=str(i)) for i in range(64)])
        self.assertEqual(len(pilot_rows(dict(rows=[]), pilot)), 64)
        for seed, state in ((0, "fresh"), (1000, "2")):
            with self.assertRaisesRegex(ValueError, "64 distinct"):
                pilot_rows(dict(rows=[dict(seed=seed, state_sha256=state)]), pilot)

    def test_feedback_perturbation_prefix_and_replanning(self):
        from robomimic_square_pose_feedback import FeedbackPolicy, DISTURBANCE_STEP

        class Policy:
            def start_episode(self):
                self.actions = []
                self.calls = 0

            def plan_chunk(self, inputs, state):
                return np.tile(np.array([.95, 0, 0, 0, 0, 0, -1], np.float32), (20, 1))

            def __call__(self, ob):
                if not self.actions:
                    self.actions = list(self.plan_chunk(None, None)[:self.execute])
                    self.calls += 1
                return self.actions.pop(0)

        class Feedback(FeedbackPolicy):
            def plan(self, inputs, state):
                self.plan_step, self.stale = self.step, self.current
                self.ref_positions = np.zeros((21, 3))
                self.ref_positions[:, 1] = np.arange(21) * .01
                self.ref_rotations = np.tile(np.eye(3), (21, 1, 1))
                return Policy.plan_chunk(self.policy, inputs, state)

        p = Policy()
        ob = dict(robot0_eef_pos=np.zeros(3), robot0_eef_quat=np.array([0, 0, 0, 1.]),
                  robot0_gripper_qpos=np.zeros(2))
        plans, prefixes = set(), {}
        for arm in ("base", "replan4", "direct", "nested", "stale"):
            for amplitude in (0, .2):
                w = Feedback(p, arm, {}, np.ones(6), amplitude)
                w.start_episode()
                actions = np.stack([w(ob) for _ in range(40)])
                plans.add(w.first_plan_hash)
                self.assertEqual(p.calls, 10 if arm == "replan4" else 5)
                np.testing.assert_array_equal(actions[:, 6], -1.)
                if arm not in ("base", "replan4"):
                    np.testing.assert_allclose(actions[:9, 1], [0, .01, .02, .03, .04, .05, .06, .07, 0])
                    self.assertEqual(w.correction_channels, 35 * 6)
                if amplitude:
                    np.testing.assert_array_equal(w.prefix, prefixes[arm])
                    np.testing.assert_array_equal(np.where(actions[:, 0] > .96)[0], [DISTURBANCE_STEP])
                    self.assertAlmostEqual(w.perturbation, .05, places=6)
                else:
                    prefixes[arm] = np.stack(w.prefix)
        self.assertEqual(len(plans), 1)

    def test_paired_results_preserve_direction_and_conditions(self):
        from robomimic_square_pose_feedback import ARMS, paired_results

        rows = [dict(seed=i, condition=c, arm=a, success=(a == "nested") == (c == "normal"))
                for i in range(5) for a in ARMS for c in ("normal", "perturbed")]
        out = paired_results(rows[::-1], list(range(5)))
        self.assertEqual(out["normal"]["nested_minus_direct"]["wins"], 5)
        self.assertEqual(out["perturbed"]["nested_minus_base"]["delta_pp"], -100)
        with self.assertRaisesRegex(ValueError, "duplicate"):
            paired_results(rows + rows[:1], list(range(5)))

    def test_flat_pose_rejects_24_only_and_different_training_windows(self):
        from tree_mechanisms_pose_controls import check_flat_budget
        import k34_train

        ref = dict(window_counts=dict(train=23745, valid=2609))
        parent = dict(accumulation=4, **ref)
        joint = dict(depths=[8, 16, 24], accumulation=4, loss=k34_train.LOSS)
        check_flat_budget(joint, parent, ref)
        for update in (dict(control_of="other"), dict(depths=[24]), dict(accumulation=1)):
            with self.assertRaisesRegex(ValueError, "joint Flat"):
                check_flat_budget(dict(joint, **update), parent, ref)
        with self.assertRaisesRegex(ValueError, "joint Flat"):
            check_flat_budget(joint, dict(parent, include_tail_windows=True), ref)


class D03MechanismReview(unittest.TestCase):
    def test_loss_is_a_transition_not_a_delay_or_duration(self):
        from robomimic_square_pose_feedback import paired_recovery

        def trace(states):
            return [dict(offset=i, position=[0, 0, 0], rotation=np.eye(3).tolist(), grasp=bool(g))
                    for i, g in enumerate(states)]

        delayed = paired_recovery(trace([0, 1, 1, 1]), trace([0, 0, 0, 1]))
        self.assertEqual(delayed["grasp_loss_offsets"], [])
        self.assertEqual(delayed["normal_only_grasp_offsets"], [1, 2])
        loss = paired_recovery(trace([1, 1, 1, 1]), trace([1, 0, 0, 0]))
        self.assertEqual(loss["grasp_loss_offsets"], [1])
        self.assertEqual(loss["observed_offsets"], [1, 2, 3])
        self.assertEqual(loss["at_risk_offsets"], [1])
        self.assertEqual(paired_recovery(trace([1, 0]), trace([1, 0]))["grasp_loss_offsets"], [])

    def test_exposure_reports_denominators(self):
        from robomimic_square_pose_feedback import recovery_summary

        rows = [dict(condition="perturbed", arm="nested", reached_disturbance=p is not None,
                     perturbation=p or 0, paired_recovery=dict(observed_offsets=[1, 2, 3, 4], at_risk_offsets=[1],
                                                              grasp_loss_offsets=[1]))
                for p in (None, 0, .05, -.2)]
        metrics = recovery_summary(rows)["nested"]
        self.assertEqual([metrics[k] for k in ("total", "reached", "nonzero", "full_amplitude")], [4, 3, 2, 1])
        self.assertEqual(metrics["episodes_with_loss"], 2)
        self.assertEqual(metrics["observed_pairs"], {"1": 2, "4": 2, "8": 0})

    def test_online_residual_reproduces_offline_context_and_commands(self):
        from k28_square_feedback_fit import combine, fit, learned_action, training_examples, SO3

        torch.manual_seed(28)
        data = fake_cache()
        data["rotation"] = SO3["exp_so3"](torch.randn(2, 21, 3) * .15)
        data["position"] = torch.randn(2, 21, 3) * .02
        data["valid"] = torch.ones(2, 20, dtype=torch.bool)
        data["actions"] = torch.rand(2, 20, 7) * 2 - 1
        cache = {k: v.numpy() for k, v in data.items()}
        scale = torch.tensor([.05] * 3 + [.5] * 3)
        probe = PoseProbe([8] * 3).eval()
        x = [training_examples(probe, cache, scale, "cpu", nested) for nested in [False, True]]
        paired = combine(*x)
        net, metrics = fit(paired, paired, seed=101, updates=4, paired=True)
        self.assertGreater(metrics["mean_abs_correction"], 0.)
        for nested, (ctx, error, base, target) in zip([False, True], x, strict=True):
            with torch.no_grad():
                predicted = probe(data, nested=nested)
                expected = (base + net(ctx, error)).clamp(-1, 1).numpy()
            initial = tuple(cache[key][0, 0] for key in ("position", "rotation"))
            for j in range(1, 8):
                desired = tuple(value[0, j - 1].numpy() for value in predicted)
                measured = tuple(cache[key][0, j] for key in ("position", "rotation"))
                action = np.append(base[j - 1].numpy(), np.float32(-1))
                out, _ = learned_action(net, action, desired, measured, initial, j, scale.numpy())
                self.assertEqual(out[-1], -1.)
                np.testing.assert_allclose(out[:6], expected[j - 1], rtol=0, atol=1e-6)
                zero, _ = learned_action(net, action, desired, desired, initial, j, scale.numpy())
                np.testing.assert_array_equal(zero, action)
            torch.testing.assert_close(target, data["actions"][:, 1:8, :6].reshape(-1, 6))
        with self.assertRaisesRegex(ValueError, "same uncorrected"):
            combine(x[0], (*x[1][:3], x[1][3] + 1))

    def test_pulse_interaction_subtracts_existing_advantage(self):
        from robomimic_square_pose_feedback import sr_interaction

        outcomes = {"nested": ([1, 1, 1, 0], [1, 1, 0, 0]), "direct": ([1, 1, 0, 0], [1, 0, 0, 0])}
        rows = [dict(condition=name, arm=arm, seed=i, success=ok)
                for arm, pair in outcomes.items() for name, scores in zip(("normal", "perturbed"), pair)
                for i, ok in enumerate(scores)]
        result = sr_interaction(rows[::-1], [1, 3, 0, 2])
        self.assertEqual(result["change_pp"], dict(nested=-25., direct=-25.))
        self.assertEqual(result["delta_pp"], 0.)
        for row in rows:
            if row["arm"] == "direct" and row["condition"] == "perturbed":
                row["success"] = 0
        self.assertEqual(sr_interaction(rows, [0, 1, 2, 3])["delta_pp"], 25.)
