"""Regression tests for ALOHA resume and stage transitions."""

import copy
import json
from pathlib import Path
import random
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import torch
import numpy as np

from . import bar, bar_milestones, tree
from .data import EXECUTE, HORIZON, MODEL_CONTRACT, PROPRIO_DIM, SCHEMA, sha256_file
from .resume import atomic_json, save_training_state
from .test_data import TASK, make_episode


class Interruption(Exception):
    pass


class SmallBAR(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.weight = torch.nn.Parameter(torch.tensor(1.0))
        self.vlm = torch.nn.Module()
        self.vlm.vision_model = torch.nn.Identity()
        self.vlm.text_model = torch.nn.Identity()


class SmallTree(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.bar = SmallBAR()
        self.readout = torch.nn.Linear(1, 1)
        self.readout8 = torch.nn.Linear(1, 1)
        self.readout16 = torch.nn.Linear(1, 1)

    def heads_params(self):
        return [*self.readout8.parameters(), *self.readout16.parameters()]

    def forward(self, batch, offset, state, *, exit_depth):
        value = self.readout(state[:, :1]) * self.bar.weight
        return dict(arm=value[:, None].expand(-1, 20, 6), grip_logit=value.expand(-1, 20))


def interrupted_at(output, filename):
    def write(path, values):
        if path == output / filename:
            raise Interruption()
        atomic_json(path, values)
    return write


class ResumeTests(unittest.TestCase):
    def setUp(self):
        tmp = TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.data = self.root / "data"
        self.data.mkdir()
        entries = []
        for episode, split in enumerate(("train", "dev", "test")):
            path = self.data / f"episode_{episode}.hdf5"
            make_episode(path, episode)
            entries.append((split, [dict(file=path.name, rows=5, sha256=sha256_file(path))]))
        self.partitions = dict(entries)
        self.split = self.root / "split.json"
        atomic_json(self.split, dict(schema=SCHEMA, task=TASK, partitions=self.partitions))
        self.base = self.root / "base"
        self.base.mkdir()

    def assert_states_equal(self, one, two):
        a, b = [torch.load(p / "training_state.pt", map_location="cpu", weights_only=True) for p in (one, two)]
        for key in ("weights", "optimizer", "cpu_rng"):
            torch.testing.assert_close(a[key], b[key], atol=0, rtol=0)
        for key in ("sampler", "python_rng"):
            self.assertEqual(a[key], b[key])
        for key in ("stage", "step", "global_step", "validation", "history", "best"):
            self.assertEqual(a["progress"][key], b["progress"][key])

    def test_bar_interrupted_validation_rollforward(self):
        codec = self.root / "codec"
        checkpoint = codec / "step_000001"
        checkpoint.mkdir(parents=True)
        dummy_weights = checkpoint / "model.safetensors"
        dummy_weights.write_bytes(b"fixture")
        atomic_json(checkpoint / "config.json", dict(model_type="action_codec", n_tokens=48, n_quantizers=3,
                    vq_type="rvq", vq_codebook_size=2048, vq_quantizer_dropout=0,
                    embodiment_config={"piper_right_30hz": {"action_dim": 7, "freq": 30, "duration": HORIZON / 30}}))
        metrics = dict(valid_prefix_commands=5, unique_codes=[1, 1, 1], prefix_mae=[.1] * 7, prefix_rmse=[.2] * 7)
        weights_hash = sha256_file(dummy_weights)
        config_hash = sha256_file(checkpoint / "config.json")
        atomic_json(codec / "train.json", dict(schema=SCHEMA, task=TASK, vocab=2048, horizon=20, execute=8,
                     role="training", reload_verified=True, split_sha256=sha256_file(self.split),
                     center=[0] * 7, scale=[1] * 7, best_step=1,
                     evaluations=[dict(metrics, step=1, checkpoint=checkpoint.name, weights_sha256=weights_hash)]))
        verification = dict(status="verified", schema=SCHEMA, task=TASK, role="training", best_step=1,
                            checkpoint=checkpoint.name, split_sha256=sha256_file(self.split),
                            codec_report_sha256=sha256_file(codec / "train.json"), dev_windows=1, dev_episodes=1,
                            config_sha256=config_hash, weights_sha256=weights_hash, reconstruction=metrics)
        with self.assertRaisesRegex(ValueError, "full-dev ActionCodec verification"):
            bar.load_verified_best(codec, self.split)
        atomic_json(codec / "best_verified.json", verification | {"dev_windows": 2})
        with self.assertRaisesRegex(ValueError, "frozen full-dev"):
            bar.load_verified_best(codec, self.split)
        atomic_json(codec / "best_verified.json", verification)
        model = SmallBAR()

        def fake_loss(net, processor, rvq, rows, *args):
            chosen = float(rows[0]["start"]) / 20
            noise = torch.rand(()) + random.random()
            return (net.weight - chosen + noise / 10).square()

        def fake_validate(net, *args):
            value = float(net.weight.detach().square())
            return dict(dev_loss=value, dev_count=1, reload_probe=value, dev_prefix_mae=[value] * 7,
                        dev_prefix_rmse=[value] * 7, dev_pilot_latency_ms=[1, 2])

        class CodecFixture:
            def to(self, device):
                return self

            def eval(self):
                return self

        cpu_args = dict(root=self.data, split=self.split, codec_run=codec, base=self.base, steps=4,
                        eval_every=1, schedule=None, device="cpu", batch_size=1, accumulation=2,
                        dev_batches=1, seed=101, lr=.02, wandb_config=None)
        full, resumed = self.root / "full_bar", self.root / "resumed_bar"
        import actioncodec
        with patch.object(actioncodec.ActionCodec, "from_pretrained", return_value=CodecFixture()), \
                patch("robomimic_bar_fitcheck.bar_model", side_effect=lambda *args: copy.deepcopy(model)), \
                patch("robomimic_bar_fitcheck.bar_processor", return_value=None), \
                patch.object(bar, "batch_loss", new=lambda net, *args: net.weight.square()
                      if not net.training else fake_loss(net, *args)), \
                patch.object(bar, "validate_bar", side_effect=lambda net, *args: (net.eval(), fake_validate(net, *args))[1]):
            bar.train(SimpleNamespace(**cpu_args, out=full, resume=False))
            with patch.object(bar, "atomic_json", side_effect=interrupted_at(resumed, "eval_000002.json")), \
                    self.assertRaises(Interruption):
                bar.train(SimpleNamespace(**cpu_args, out=resumed, resume=False))
            self.assertFalse((resumed / "eval_000002.json").exists())
            bar.train(SimpleNamespace(**cpu_args, out=resumed, resume=True))
        self.assert_states_equal(full, resumed)
        self.assertTrue((resumed / "eval_000002.json").is_file())
        self.assertTrue((resumed / "bar_last.pt").is_file())
        first = torch.load(full / "bar_weights.pt", weights_only=True)
        second = torch.load(resumed / "bar_weights.pt", weights_only=True)
        torch.testing.assert_close(first, second, atol=0, rtol=0)

    def test_tree_interrupted_heads_and_transitions(self):
        base_bar = SmallBAR()
        bar_run = self.root / "bar"
        bar_run.mkdir()
        base_weights = bar_run / "bar_weights.pt"
        torch.save({"weight": base_bar.weight.detach()}, base_weights)
        atomic_json(bar_run / "train.json", dict(MODEL_CONTRACT, task=TASK, reload_verified=True,
                     horizon=HORIZON, execute=EXECUTE,
                     split_sha256=sha256_file(self.split), weights_sha256=sha256_file(base_weights),
                     source_files_sha256={}, dev_indices=[99], dev_loss=9.9,
                     action_center=[0] * 7, action_scale=[1] * 7,
                     state_center=[0] * PROPRIO_DIM, state_scale=[1] * PROPRIO_DIM))
        label_path = self.root / "labels.json"
        atomic_json(label_path, {e["sha256"]: [-1, 1, 0, -1, 1]
                                for split in ("train", "dev") for e in self.partitions[split]})
        args = dict(root=self.data, split=self.split, bar_run=bar_run, base=self.base, labels=label_path,
                    device="cpu", batch_size=1, accumulation=2, eval_every=1, final_steps=2, warmup=2,
                    joint_steps=2, schedule=None, dev_count=1, seed=101, lr=.02, head_lr=.03, wandb_config=None)
        exclusions = self.root / "empty_tree_exclusions.json"
        atomic_json(exclusions, dict(split_sha256=sha256_file(self.split), episodes={}))
        args["train_exclusions"] = exclusions

        def losses(net, processor, rows, config, labels, device, dtype, depths, *, phases=None):
            if net.training:
                factor = torch.rand(()) + random.random()
            else:
                factor = torch.tensor(1.0)
            value = torch.tensor([float(rows[0]["start"]) / 10])
            heads = {8: net.readout8, 16: net.readout16, 24: net.readout}
            result = torch.stack([(heads[d](value).mean() * net.bar.weight * factor).square() for d in depths])
            if phases is None:
                return result
            # Include the same NumPy totals as real validation in every resume path.
            return result, {(d, "prefix"): np.array([3., 2., 4., 1., 2., 3.], dtype=np.float32)
                            for d in depths}

        full, resumed = self.root / "full_tree", self.root / "resumed_tree"
        with patch("robomimic_bar_fitcheck.bar_model", side_effect=lambda *args: copy.deepcopy(base_bar)), \
                patch("robomimic_bar_fitcheck.bar_processor", return_value=None), \
                patch.object(tree, "make_tree", side_effect=lambda *args, **kwargs: SmallTree()), \
                patch.object(tree, "losses", new=losses), \
                patch.object(tree, "model_inputs", return_value=({}, torch.ones(1, PROPRIO_DIM))):
            tree.train(SimpleNamespace(**args, out=full, resume=False))
            with patch.object(tree, "atomic_json", side_effect=interrupted_at(resumed, "heads_eval_000001.json")), \
                    self.assertRaises(Interruption):
                tree.train(SimpleNamespace(**args, out=resumed, resume=False))
            tree.train(SimpleNamespace(**args, out=resumed, resume=True))
        self.assert_states_equal(full, resumed)
        final_report = json.loads((full / "joint.json").read_text())
        self.assertEqual(final_report["dev_indices"], [0])
        self.assertEqual(final_report["train_exclusions_sha256"], sha256_file(exclusions))
        self.assertEqual(final_report["training_windows"], 5)
        self.assertNotIn("dev_loss", final_report)
        for stage in ("final_only", "heads", "joint"):
            filename = f"tree_{stage}.pt"
            torch.testing.assert_close(torch.load(full / filename, weights_only=True),
                                       torch.load(resumed / filename, weights_only=True), atol=0, rtol=0)
        source_report = bar_run / "train.json"
        atomic_json(source_report, json.loads(source_report.read_text()) |
                    {"run_role": "milestone", "milestone_step": 20000})
        pilot_full, pilot_paused = self.root / "pilot_full", self.root / "pilot_paused"
        with (
            patch("robomimic_bar_fitcheck.bar_model", side_effect=lambda *args: copy.deepcopy(base_bar)),
            patch("robomimic_bar_fitcheck.bar_processor", return_value=None),
            patch.object(tree, "make_tree", side_effect=lambda *args, **kwargs: SmallTree()),
            patch.object(tree, "losses", new=losses),
            patch.object(tree, "model_inputs", return_value=({}, torch.ones(1, PROPRIO_DIM))),
        ):
            tree.train(SimpleNamespace(**args, out=pilot_full, resume=False, pilot=True))
            tree.train(SimpleNamespace(**args, out=pilot_paused, resume=False, pilot=True, pause_after_validation=1))
            self.assertTrue((pilot_paused / "final_only_eval_000001.json").is_file())
            self.assertFalse((pilot_paused / "joint.json").exists())
            tree.train(SimpleNamespace(**args, out=pilot_paused, resume=True, pilot=True))
        self.assert_states_equal(pilot_full, pilot_paused)

    def test_clipping_parameters_across_stage_changes(self):
        net = SmallTree()
        heads = {id(p) for p in net.heads_params()}
        parameters = {id(p) for p in net.parameters()}
        for ids in (parameters - heads, heads, parameters):
            for p in net.parameters():
                p.grad = torch.full_like(p, 1000)
            optimizer, active = tree.stage_optimizer(net, ids, .01)
            self.assertEqual({id(p) for p in active}, ids)
            self.assertEqual({id(p) for p in optimizer.param_groups[0]["params"]}, ids)
            self.assertTrue(all(p.grad is None for p in net.parameters()))

    def test_validation_covers_short_demonstrations_and_masks_unknown_intent(self):
        class Development(list):
            bounds = [50, 51, 52, 150]

        indices = tree.validation_indices(Development(range(150)), 8)
        self.assertEqual(len(indices), 8)
        self.assertTrue({50, 51} <= set(indices))
        net = SmallTree()
        with torch.no_grad():
            net.readout.weight.zero_()
            net.readout.bias.fill_(1)
        row = dict(start=0, valid=np.arange(20) < 4, target=np.zeros((20, 7), dtype=np.float32),
                   episode_sha256="demo")
        config = dict(action_center=[0] * 7, action_scale=[1] * 7)
        phases = {"demo": {"closing_candidate": (0, 2), "hold_carry": (2, 4)}}
        with patch.object(tree, "model_inputs", return_value=({}, torch.ones(1, PROPRIO_DIM))):
            _, scores = tree.validate_tree(net, None, [row], [0], config, {"demo": [0, 0, 1, -1]},
                                           torch.device("cpu"), torch.float32, (24,), phases)
        prefix = scores["24"]["prefix"]
        # JSON accepts np.float64, but weights_only loading rejects its pickle.
        for metrics in scores["24"].values():
            for value in metrics.values():
                self.assertIn(type(value), (int, float, type(None)))
        self.assertEqual(prefix["commands"], 4)
        self.assertEqual(prefix["labeled_gripper_commands"], 2)
        self.assertAlmostEqual(prefix["joint_mae_rad"], 1)
        self.assertAlmostEqual(prefix["joint_rmse_rad"], 1)
        self.assertAlmostEqual(prefix["gripper_accuracy"], .5)
        self.assertIsNone(scores["24"]["closing_candidate"]["gripper_bce"])

    def test_exclusion_removes_overlapping_windows_on_the_original_split(self):
        exclusion = self.root / "exclusions.json"
        entry = self.partitions["train"][0]
        atomic_json(exclusion, dict(split_sha256=sha256_file(self.split),
                    episodes={entry["sha256"]: [dict(start=25, stop=27)]}))

        class Development(list):
            stride = 1
            bounds = [35]
            episodes = [dict(entry, rows=35)]

        selected = tree.tree_training_indices(Development(range(35)), self.split, exclusion)
        np.testing.assert_array_equal(selected, [*range(6), *range(27, 35)])

    def test_exact_bar_milestone_capture_and_rollover_rejection(self):
        run, output = self.root / "bar", self.root / "captured"
        run.mkdir()
        config = run / "config.json"
        atomic_json(config, {"task": TASK})
        model = SmallBAR()
        optimizer = torch.optim.AdamW(model.parameters(), lr=.01)
        sampler = np.random.default_rng(101)
        result = dict(step=5000, best_step=4000, reload_probe=.125)
        atomic_json(run / "eval_005000.json", result)
        save_training_state(run, sha256_file(config), dict(stage="bar", step=5000, history=[result]),
                            model, ["weight"], optimizer, sampler, torch.device("cpu"))
        with patch.object(bar_milestones, "disk_usage", return_value=SimpleNamespace(free=40 * 1024**3)):
            self.assertTrue(bar_milestones.capture(run, 5000, output))
        path = output / "step_005000"
        self.assertFalse((path / "train.json").exists())
        self.assertEqual(json.loads((path / "capture.json").read_text())["evaluation"], result)
        torch.testing.assert_close(torch.load(path / "bar_weights.pt", weights_only=True)["weight"], model.weight)
        save_training_state(run, sha256_file(config), dict(stage="bar", step=6000, history=[result]),
                            model, ["weight"], optimizer, sampler, torch.device("cpu"))
        with self.assertRaisesRegex(ValueError, "rolled over to 6000"):
            bar_milestones.capture(run, 5000, self.root / "rolled_over")

    def test_interrupted_serialization_keeps_previous_weights_and_optimizer(self):
        model = SmallBAR()
        device = torch.device("cpu")
        optimizer = torch.optim.AdamW(model.parameters(), lr=.1)
        sampler = np.random.default_rng(101)
        args = (self.root, "config-sha", {"step": 1}, model, ["weight"], optimizer, sampler, device)
        save_training_state(*args)
        checkpoint = self.root / "training_state.pt"
        committed_hash = sha256_file(checkpoint)
        previous_save = torch.save

        def partial_save(state, stream):
            previous_save({"truncated": 1}, stream)
            raise Interruption()

        with patch("experiments.real_robot.resume.torch.save", side_effect=partial_save), \
                self.assertRaises(Interruption):
            save_training_state(*args)
        self.assertEqual(sha256_file(checkpoint), committed_hash)
        self.assertFalse(list(self.root.glob(".training_state.pt.*")))


if __name__ == "__main__":
    unittest.main()
