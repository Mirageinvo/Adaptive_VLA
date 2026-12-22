"""CPU-only checks. No LeRobot install, GPU, simulation assets or network required."""
import json
import os
import subprocess
import sys
import tempfile
from pathlib import Path
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import numpy as np
import torch
from torch import nn

import k21_model
import k21_tree
import k26_model
import k34_model
import robomimic_measurements
from robomimic_actions import CODEC_SPECS, DEFAULT_ACTION_SPEC, action_spec, padded_action_windows
from robomimic_bar_fitcheck import DEFAULT_ORIENTATION_ENCODING, bar_action_window, bar_prompt, observation_state
from robomimic_can_bar_train import continuation
from robomimic_can_codec_eval import hybrid_commands, reconstruct, transport_rotation_commands
from robomimic_can_tail_coverage import window_coverage
from robomimic_square_diversity import capture_live, diversity
from robomimic_square_factorial import estimates
from robomimic_can_replay import sha256
from robomimic_square_tree import SINGLE_ARM_MODEL_HASHES, batch_loss, matched_windows
from robomimic_tasks import proprio_keys
from robomimic_square_tree_exits import (ExitPolicy, check_initial_outputs, compatible_sources, source_hashes,
                                         exit_losses, PRE_FLAT_SHA256, PRE_TASK_REGISTRY_TREE_SHA256,
                                         PRE_TAIL_EXITS_SHA256, PRE_TAIL_TREE_SHA256, SINGLE_ARM_K34_MODEL_SHA256)
from smolvla_analyze import DEV_STEPS, analyze, contrast, checked, matched_timings, report_name
from smolvla_eval import compatible_env, match_start_frames, save_start_frame
from smolvla_inputs import canonical_state, camera_distances
from smolvla_prepare import array_hash, sha
from smolvla_latency import plan_agreement, policy_preflight
from smolvla_train import train, validation
from smolvla_prepare import bank, make_split, digest, write
from smolvla_train import objective, schedule, window
from smolvla_tree import Temporal, children, roots
from smolvla_policy import noise_seed


class FakeNative(nn.Module):
    def __init__(self):
        super().__init__()
        self.model = SimpleNamespace(vlm_with_expert=SimpleNamespace(expert_hidden_size=32))


class FakeExpert:
    def step(self, i, x, addresses):
        assert x.shape[1] == len(addresses)
        return x + .01*x.mean(1, keepdim=True)


class Protocol(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(101)

    def test_two_arm_readout_does_not_change_smolvla_archive_protocol(self):
        from smolvla_eval import LEGACY_ROLLOUT, TWO_ARM_READOUT_ROLLOUT, rollout_protocol

        self.assertEqual(rollout_protocol(), TWO_ARM_READOUT_ROLLOUT)
        archive = dict(rollout_protocol=LEGACY_ROLLOUT, uuid="a100", device="cuda:1", egl_device="1")
        current = dict(archive, rollout_protocol=TWO_ARM_READOUT_ROLLOUT)
        self.assertTrue(compatible_env(archive, current))
        self.assertFalse(compatible_env(archive, dict(current, rollout_protocol="different")))
        self.assertFalse(compatible_env(archive, dict(current, egl_device="0")))

    def test_balanced(self):
        tasks = [(str(i),str(i),np.arange(50+i)[:,None]) for i in range(10)]
        result = bank(tasks)
        self.assertEqual(result, bank(tasks))
        self.assertEqual(len(result["dev"]), 100)
        self.assertEqual(len(result["confirm"]), 300)
        self.assertEqual(len(set((x["task_id"],x["init_id"]) for x in result["dev"]+result["confirm"])),400)
        self.assertEqual([r["task_id"] for r in result["dev"][:20]], list(range(10))*2)
        self.assertNotEqual(noise_seed(result["dev"][0], 1), noise_seed(result["dev"][0], 0))
        tasks[0] = ("0","0",np.arange(34)[:,None])
        self.assertEqual(len(bank(tasks)["confirm"]), 240)

    def test_pairing(self):
        tasks = [(str(i),str(i),np.arange(50)[:,None]) for i in range(10)]
        data = bank(tasks)
        with tempfile.TemporaryDirectory() as directory:
            a, b = (Path(directory)/s for s in ("a","b"))
            rows = [dict(row, success=True, state_sha256=str(i), rgb_sha256=["x","y"],proprio_sha256="s")
                    for i,row in enumerate(data["dev"])]
            plan = dict(smoke=False,split="dev",policy=dict(architecture="fm",steps=10,bank=digest(data)),
                        environment=dict(version=1))
            report = dict(plan=plan,episodes=rows,status="completed",target=100)
            write(a,report)
            plan["policy"]["steps"] = 5
            write(b,report)
            self.assertEqual(len(checked([a,b],data,None)[0]),2)
            rows[0]["rgb_sha256"] = ["y","x"]
            write(b,report)
            with self.assertRaises(ValueError):
                checked([a,b],data,None)
        stats = contrast([1]*10, [0]*10, np.arange(10))
        self.assertEqual(stats["ci95_pp"], [100.,100.])
        self.assertEqual(stats["wins"],10)
        a = np.array([1,0,1,0])
        self.assertEqual(estimates(dict(tree_joint=a,tree_only=1-a,flat_joint=a,flat_only=1-a))
                         ["interaction"]["ci95_pp"],[0.,0.])

    def test_already_completed_smoke(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            prepared = root / "prepared"
            write(prepared / "sources.json", {})
            write(prepared / "split.json", {})
            (root / "resume.pt").touch()
            rows = [[0]] * 30000
            saved = dict(step=4010, history=[], skipped=0, applied=digest(rows[:4010]))

            def save_plan(path, plan):
                if path.name == "plan.json":
                    saved["plan"] = plan

            a = SimpleNamespace(root=root, out=root, prepared=prepared, device="cuda:0", seed=101,
                                mode="fm", steps=30000, warm=0, micro=2, overfit=False, precision="fp32",
                                continue_from=None, stop_at=4005)
            with (patch("torch.cuda.set_device"), patch("torch.load", return_value=saved),
                  patch.multiple("smolvla_train", sources=lambda *_: {}, schedule=lambda *_: rows,
                                 Windows=lambda *_: None, load=lambda *_: (nn.Linear(1, 1), None, None),
                                 environment=lambda *_: {"commit": "test"}, groups=lambda *_: ({}, {}),
                                 immutable=save_plan), patch("smolvla_train.optimizer") as optimizer):
                train(a)
                optimizer.assert_not_called()

    def test_frozen_robomimic_policy_contract(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            args = SimpleNamespace(arm=[], exit_depth=["tree=24", "flat=24"], count=4, seed_start=1,
                                   exclude=[], out=root / "plan.json", pair=["tree:flat"])
            reports = []
            for label, mode in (("tree", "parents_attn24"), ("flat", "flat_attn24")):
                run = root / label
                run.mkdir()
                weights = run / "weights.pt"
                weights.write_text(label)
                manifest = run / "train.json"
                write(manifest, dict(status="completed", task="tool_hang", architecture=k34_model.ARCH[mode],
                                     mode=mode, depths=[8,16,24], execute=8, weights=weights.name,
                                     weights_sha256=sha(weights), step=4500, seed=101))
                args.arm.append(f"{label}={manifest}")
                p = dict(seeds=list(range(1,5)), horizon=800, checkpoint_sha256=sha(weights), train_sha256=sha(manifest),
                         architecture=k34_model.ARCH[mode], policy_mode=mode, exit_depth=24, execute=8,
                         plan_horizon=20, temporal_ensemble=False)
                rows = [dict(seed=i, state_sha256=str(i), success=i < 4, steps=step,
                             first_success_step=step if i < 4 else None)
                        for i, step in enumerate((600,700,744,800), 1)]
                replay = run / "depth_24.json"
                write(replay, dict(status="completed", plan=p, episodes=rows))
                reports.append(f"{label}={replay}")
            robomimic_measurements.freeze(args)
            a = SimpleNamespace(arm=reports, plan=args.out, train=[], timing=[], pair=[], interaction=None,
                                seed_average=None, out=root/"analysis", plot=False)
            robomimic_measurements.analyze(a)
            self.assertIn("50.00% | 75.00%", (a.out/"results.md").read_text())
            for name, value in (("exit_depth", 8), ("architecture", "wrong"), ("policy_mode", "wrong"),
                                ("execute", 4), ("plan_horizon", 8), ("temporal_ensemble", True)):
                write(replay, dict(status="completed", plan={**p, name:value}, episodes=rows))
                with self.subTest(field=name), self.assertRaises(ValueError):
                    robomimic_measurements.analyze(a)

    def test_ph_tree_confirmation_reuses_frozen_graph(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            bar = root / "bar_16k/checkpoints/step_016000"
            k26 = root / "tree/checkpoints/step_016000"
            k34 = root / "tree/k34"

            def manifest(folder, **fields):
                folder.mkdir(parents=True)
                weights = folder / "weights"
                weights.write_text(str(folder))
                path = folder / "train.json"
                weight_hash = sha(weights)
                write(path, dict(status="completed", task="lift", seed=101, dataset_sha256="fixture",
                                 weights=weights.name, weights_sha256=weight_hash, **fields))
                return sha(path), weight_hash

            bar_train, bar_weights = manifest(bar, step=16000, image_size=224, env_metadata={"env_name": "Lift"})
            k26_train, k26_weights = manifest(k26, step=16000, mode="parents_attn24",
                                              base_train_sha256=bar_train, base_weights_sha256=bar_weights)
            manifest(k34, step=4500, mode="parents_attn24", architecture=k34_model.ARCH["parents_attn24"],
                     source_train_sha256=k26_train, source_weights_sha256=k26_weights)
            for folder in (bar, k26):
                write(folder / "replay_dev32.json", dict(status="completed", plan={"seeds": [63000]},
                                                        episodes=[dict(seed=63000, state_sha256="dev", success=True)]))
            command = ["bash", "experiments/run_robomimic_ph.sh", "lift", "confirm", str(root), "tree"]
            env = dict(os.environ, ROBOMIMIC_PYTHON=sys.executable, FREEZE_ONLY="1", COUNT="2")
            subprocess.run(command, env=env, check=True, capture_output=True)
            plan_path = root / "confirm_tree_256/plan.json"
            payload = plan_path.read_bytes()
            plan = json.loads(payload)
            self.assertEqual(set(plan["arms"]), {"bar", "k26", "t08", "t16", "t24"})
            self.assertEqual(plan["parents"], {"k26": "bar", "t08": "k26", "t16": "k26", "t24": "k26"})
            subprocess.run(command, env=env, check=True, capture_output=True)
            self.assertEqual(plan_path.read_bytes(), payload)
            self.assertNotEqual(subprocess.run(command, env=dict(env, COUNT="3"), capture_output=True).returncode, 0)

    def test_cross_gpu_plan_tolerance(self):
        plan = np.ones((50,7), dtype=np.float32) * .1
        other = plan.copy()
        other[0, 0] += .001
        self.assertTrue(plan_agreement(other, plan)["grip_sign_match"])
        other[0, 0] += .003
        with self.assertRaisesRegex(ValueError, "parity failed"):
            plan_agreement(other, plan)
        other = plan.copy()
        plan[0, -1], other[0, -1] = .0001, -.0001
        with self.assertRaisesRegex(ValueError, "grip_sign_match.*False"):
            plan_agreement(other, plan)

    def test_cross_gpu_timing_requires_parity_for_all_architectures(self):
        for arch, steps, depth in (("tree", None, 6), ("flat", None, 10), ("fm", 1, 16), ("fm", 10, 16)):
            with self.subTest(architecture=arch, steps=steps, depth=depth):
                policy = dict(architecture=arch, steps=steps, depth=depth)
                row = dict(policy=policy, report="sha")
                timing = dict(environment={"uuid": "v100"}, results=[row])
                with self.assertRaisesRegex(ValueError, "require plan parity"):
                    matched_timings([timing], {"uuid": "a100"}, policy, "sha")
                counts = (dict(fm_steps=steps) if arch == "fm"
                          else dict(heads=[depth], active=[4]*depth, prefix_layers=16))
                checks = [dict(counts, fragment=i, grip_sign_match=True, max_abs=.001, rmse=.0001) for i in range(10)]
                row["preflight"] = dict(mode="numeric", reference_sha256="reference", metrics=checks)
                self.assertEqual(matched_timings([timing], {"uuid": "a100"}, policy, "sha"), [row])
                if arch == "fm":
                    checks[0]["fm_steps"] = 2
                else:
                    checks[0]["heads"] = [1]
                with self.assertRaisesRegex(ValueError, "matching execution"):
                    matched_timings([timing], {"uuid": "a100"}, policy, "sha")

    def test_lift_tail_and_transport_reconstruction_masks(self):
        actions = np.ones((22, 7), dtype=np.float32)
        padded, valid = bar_action_window(actions, 19, 20)
        np.testing.assert_array_equal(padded[:3], actions[19:])
        self.assertFalse(padded[3:].any())
        np.testing.assert_array_equal(valid, np.arange(20) < 3)
        full, valid = bar_action_window(actions, 1, 20)
        np.testing.assert_array_equal(full, actions[1:21])
        self.assertTrue(valid.all())

        spec = CODEC_SPECS["rvq20_two_arm"]
        self.assertNotIn("action_dim", DEFAULT_ACTION_SPEC.as_dict())
        self.assertEqual(action_spec({"action_spec": spec.as_dict()}), spec)
        self.assertEqual(spec.grippers, (6, 13))
        commands = np.broadcast_to(np.linspace(-1, 1, 14, dtype=np.float32), (23, 14)).copy()
        commands[:, (6, 13)] = (1, -1)
        windows, masks = padded_action_windows(commands, 20, 8, dimension=14)

        def encode(values, *, embodiment_ids, padding_mask):
            np.testing.assert_array_equal(values, windows)
            np.testing.assert_array_equal(padding_mask, masks)
            return np.zeros((len(values), 48), dtype=np.int64)

        def decode(labels, *, embodiment_ids):
            return windows, np.ones_like(masks)

        restored = reconstruct(SimpleNamespace(encode=encode, decode=decode), commands, 0, spec=spec)
        np.testing.assert_array_equal(restored, commands)
        with self.assertRaisesRegex(ValueError, "seven|7 channels"):
            reconstruct(SimpleNamespace(encode=encode, decode=decode), commands, 0)

    def test_can_phase_coverage_uses_post_command_observation(self):
        self.assertTrue(window_coverage(30, 50, 20, 8)["complete_observation_start"])
        after_last_start = window_coverage(31, 50, 20, 8)
        self.assertFalse(after_last_start["complete_observation_start"])
        self.assertTrue(after_last_start["action_observation_start"])
        self.assertTrue(after_last_start["action_in_executed_prefix"])
        self.assertTrue(window_coverage(38, 50, 20, 8)["action_in_executed_prefix"])
        self.assertFalse(window_coverage(39, 50, 20, 8)["action_in_executed_prefix"])
        self.assertFalse(window_coverage(50, 50, 20, 8)["observed_in_recording"])
        self.assertFalse(window_coverage(1, 19, 20, 8)["action_in_executed_prefix"])

    def test_can_bar_tail_continuation_rebuilds_labels_and_pins_validation(self):
        with tempfile.TemporaryDirectory() as directory:
            run = Path(directory)
            cache = run / "labels.npz"
            cache.write_bytes(b"recorded labels")
            (run / "train.json").write_text("{}")
            parent = dict(task="can", window_counts=dict(train=20, valid=3), window_horizon=20,
                          orientation_encoding=DEFAULT_ORIENTATION_ENCODING,
                          state_prompt_format="legacy_float32", train_vision_projector=False,
                          dataset_sha256="data", episode_splits={}, state_center=[], state_scale=[],
                          image_size=224, env_metadata={}, codec_weights_sha256={}, embodiment=0,
                          codec=dict(snapshot="codec", config_sha256="config"),
                          vlm=dict(snapshot="vlm", files_sha256={}), dtype="torch.float16", backend="eager",
                          action_hidden_size=224, labels_sha256=sha256(cache),
                          best=dict(step=28000, weights_sha256="weights"))
            with patch("robomimic_can_bar_train.checked_bar_run", return_value=(parent, run / "weights.pt")):
                _, _, inherited, _ = continuation(run, parent, torch.float16, "eager", None)
                self.assertEqual(inherited, cache)
                padded = dict(parent, include_tail_windows=True, window_counts=dict(train=39, valid=3))
                initial, _, inherited, _ = continuation(run, padded, torch.float16, "eager", None)
                self.assertEqual(initial["step"], 28000)
                self.assertIsNone(inherited)
                with self.assertRaisesRegex(SystemExit, "same validation bank"):
                    continuation(run, dict(padded, window_counts=dict(train=39, valid=4)),
                                 torch.float16, "eager", None)

    def test_transport_hybrids_replace_only_selected_commands(self):
        raw = np.arange(42, dtype=float).reshape(3, 14) / 42
        decoded = -raw - .01
        spec = CODEC_SPECS["rvq20_two_arm"]
        variants = hybrid_commands(raw, decoded, spec)
        groups = dict(decoded_robot0=range(7), decoded_robot1=range(7, 14), decoded_grippers=(6, 13),
                      decoded_robot0_gripper=(6,), decoded_robot1_gripper=(13,))
        self.assertEqual(variants.keys(), groups.keys())
        for name, axes in groups.items():
            keep = [i for i in range(14) if i not in axes]
            np.testing.assert_array_equal(variants[name][:, axes], decoded[:, axes])
            np.testing.assert_array_equal(variants[name][:, keep], raw[:, keep])
        one = hybrid_commands(raw[:, :7], decoded[:, :7])
        np.testing.assert_array_equal(one["decoded_arm"][:, :6], decoded[:, :6])
        np.testing.assert_array_equal(one["decoded_gripper"][:, 6], decoded[:, 6])

    def test_transport_rotation_probe_preserves_other_commands_and_raw_precision(self):
        raw = np.arange(5 * 14, dtype=np.float64).reshape(5, 14) / 71
        decoded = (-raw).astype(np.float32)
        rounded = raw.astype(np.float32).astype(np.float64)
        original = raw.copy()
        variants = transport_rotation_commands(raw, decoded, trash_step=2)
        np.testing.assert_array_equal(variants.pop("identity_rounded"), rounded)
        for name, steps, axes, source in (
            ("rotation_robot0", slice(None), [3, 4, 5], decoded),
            ("rotation_robot1", slice(None), [10, 11, 12], decoded),
            ("rotation_both", slice(None), [3, 4, 5, 10, 11, 12], decoded),
            ("rotation_robot0_before_trash", slice(None, 2), [3, 4, 5], decoded),
            ("rotation_robot0_after_trash", slice(2, None), [3, 4, 5], decoded),
            ("rounded_rotation_robot0_before_trash", slice(None, 2), [3, 4, 5], rounded),
            ("rounded_rotation_robot0_after_trash", slice(2, None), [3, 4, 5], rounded),
        ):
            with self.subTest(name=name):
                expected = raw.copy()
                expected[steps, axes] = source[steps, axes]
                np.testing.assert_array_equal(variants[name], expected, strict=True)
        np.testing.assert_array_equal(raw, original)
        with self.assertRaisesRegex(ValueError, "must split"):
            transport_rotation_commands(raw, decoded, trash_step=len(raw))

    def test_lift_tree_losses_inherit_and_mask_bar_training_tails(self):
        parent = dict(task="lift", seed=101, dataset_sha256="data", episode_splits={},
                      window_counts={"train": 2, "valid": 1}, state_center=[0.], state_scale=[1.],
                      include_tail_windows=True)
        windows = SimpleNamespace(splits={"train": [0, 1], "valid": [0]}, digests={"lift": "data"},
                                  episode_splits={"lift": parent["episode_splits"]},
                                  center=np.zeros(1), scale=np.ones(1))
        with patch("robomimic_square_tree.Windows", return_value=windows) as make_windows:
            self.assertEqual(matched_windows(parent, None)[1], parent["window_counts"])
            self.assertTrue(make_windows.call_args.kwargs["include_tail_windows"])
        target = torch.zeros(1, 20, 7)
        target[:, :3, 6] = 1
        valid = torch.arange(20)[None, :] < 3
        arm = torch.zeros(1, 20, 6, requires_grad=True)
        grip = torch.zeros(1, 20, requires_grad=True)
        output = {"arm": arm, "grip_logit": grip}
        model = SimpleNamespace(forward_all=lambda *_: {"exits": {d: output for d in (8, 16, 24)}})
        policy = SimpleNamespace(model=model, forward=lambda *_: output, device=torch.device("cpu"),
                                 dtype=torch.float32)
        states = np.zeros((1, 8), np.float32)
        altered = target.clone()
        altered[:, 3:] = 1
        for step, module in ((batch_loss, "robomimic_square_tree"), (exit_losses, "robomimic_square_tree_exits")):
            with patch(module + ".window_inputs", side_effect=[(None, states, target, valid),
                                                               (None, states, altered, valid)]) as inputs:
                a = step(policy, windows, "train", 1)
                b = step(policy, windows, "train", 1)
                if isinstance(a, tuple):
                    a, b = a[0], b[0]
                torch.testing.assert_close(a, b)
                self.assertTrue(inputs.call_args.kwargs["include_valid"])
                a.backward()
                self.assertTrue(torch.count_nonzero(grip.grad[:, :3]))
                self.assertFalse(torch.count_nonzero(grip.grad[:, 3:]))
                grip.grad = None

    def test_square_freeze_legacy_chain_and_seed_averages(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)

            def manifest(folder, **fields):
                folder.mkdir(parents=True)
                weights = folder / "weights.pt"
                weights.write_text(str(folder))
                path = folder / "train.json"
                meta = dict(weights=weights.name, weights_sha256=sha(weights))
                write(path, dict(status="completed", dataset_sha256="fixture", **fields,
                                 **(dict(best=dict(meta, step=16000)) if folder == bar else meta)))
                if folder == bar or fields.get("step") == 16000:
                    write(folder / "replay_dev32.json", dict(status="completed", plan={"seeds": [54000]},
                                                             episodes=[dict(seed=54000, state_sha256="dev", success=True)]))
                return sha(path), sha(weights)

            bar = root / "bar"
            base_train, base_weights = manifest(bar, seed=101, task="square", image_size=224,
                                                 env_metadata={"env_name": "NutAssemblySquare"})
            profiles = {}
            for seed in (101, 102):
                for arch, mode in (("tree", "parents_attn24"), ("flat", "flat_attn24")):
                    run = root / "replica" / f"seed{seed}" / arch
                    source = run / "k26"
                    task = {"task": "square"} if seed == 102 else {}
                    source_train, source_weights = manifest(
                        source, **task, step=16000, seed=seed, mode=mode, base_run=str(bar),
                        base_train_sha256=base_train, base_weights_sha256=base_weights,
                        dtype="half", accumulation=4, lr=3e-5, window_counts={}, valid_windows=[])
                    identity = {} if (seed, arch) == (101, "tree") else dict(task="square", mode=mode)
                    profile = profiles[arch, seed] = run / "k34"
                    manifest(profile, **identity, architecture=k34_model.ARCH[mode], source=str(source),
                             source_train_sha256=source_train, source_weights_sha256=source_weights,
                             source_step=16000, step=4500, seed=seed, dtype="half", accumulation=4,
                             warm_updates=500, main_updates=4000, loss="joint", warm_lr=.0003,
                             joint_lr={}, joint_lr_warm=200, joint_lr_floor=.1, val_windows=[])
            legacy = profiles["tree", 101] / "train.json"
            original = legacy.read_bytes()
            bank = root / "old_bank"
            bank.mkdir()
            (bank / "fullbar.json").write_bytes((bar / "replay_dev32.json").read_bytes())
            out = root / "confirm"
            env = dict(os.environ, ROBOMIMIC_PYTHON=sys.executable, FREEZE_ONLY="1", COUNT="2",
                       SQUARE_BAR16=str(bar), SQUARE_TREE101=str(profiles["tree", 101]),
                       SQUARE_FLAT101=str(profiles["flat", 101]), SQUARE_FRESH256=str(bank),
                       SQUARE_FRESH32=str(bank / "fullbar.json"), SQUARE_FRESH64=str(bank / "fullbar.json"))
            command = ["bash", "experiments/run_robomimic_measurements.sh", "square-confirm", str(out),
                       str(root / "replica"), "102"]
            subprocess.run(command, env=env, check=True, capture_output=True)
            plan = json.loads((out / "plan.json").read_text())
            self.assertEqual(plan["arms"]["tree101"]["task"], "square")
            self.assertEqual(plan["arms"]["tree101"]["policy"]["policy_mode"], "parents_attn24")
            self.assertEqual(plan["arms"]["tree101"]["train_sha256"], sha(legacy))
            self.assertEqual(plan["seed_averages"]["Tree vs bar16"], ["tree101:bar16", "tree102:bar16"])
            subprocess.run(command, env=env, check=True, capture_output=True)
            self.assertEqual(legacy.read_bytes(), original)
            reports = {}
            for label in ("bar16", "tree101_k26", "flat101_k26", "tree102_k26", "flat102_k26",
                          "tree101", "flat101", "tree102", "flat102"):
                arm = plan["arms"][label]
                parent = plan["parents"].get(label)
                report_plan = dict(arm["policy"], horizon=400, seeds=plan["seeds"],
                                   train_sha256=arm["train_sha256"], checkpoint_sha256=arm["weights_sha256"])
                if parent:
                    report_plan["reference_report_sha256"] = sha(reports[parent])
                rows = [dict(seed=seed, state_sha256=str(seed), rgb_sha256="rgb", proprio_sha256="prop",
                             success=label == "tree101" and i == 0) for i, seed in enumerate(plan["seeds"])]
                reports[label] = root / f"{label}.json"
                write(reports[label], dict(status="completed", plan=report_plan, episodes=rows))
            args = SimpleNamespace(arm=[f"{key}={p}" for key, p in reports.items()], plan=out/"plan.json",
                                   timing=[], train=[], pair=[], interaction=None, seed_average=None,
                                   named_seed_average=[], plot=False, out=root/"analysis")
            robomimic_measurements.analyze(args)
            self.assertIn("| Tree vs Flat | +25.00 |", (args.out/"results.md").read_text())
            args.named_seed_average = ["Tree vs Flat=tree101:bar16,tree102:bar16"]
            with self.assertRaisesRegex(ValueError, "averages differ"):
                robomimic_measurements.analyze(args)
            source = profiles["tree", 101].parent / "k26/train.json"
            source.write_bytes(source.read_bytes() + b"\n")
            rejected = subprocess.run(command, env=env, capture_output=True, text=True)
            self.assertNotEqual(rejected.returncode, 0)
            self.assertIn("signed source checkpoint does not match", rejected.stderr)

    def test_tree_timing_reference_replays_exact_depth(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "tree12_l10.json"
            path.write_text("{}")
            original = np.full((50, 7), .1, dtype=np.float32)
            plan_hash = array_hash(original)
            source = {"uuid": "a100"}
            start = dict(task_id=0, init_id=7, raw_init_sha256="init", env_seed=101)
            common = dict(start, state_sha256="state", rgb_sha256=["left", "right"], proprio_sha256="state")
            rep = dict(plan=dict(environment=source), episodes=[dict(common, plan_hashes=[plan_hash])])
            anchor = dict(episodes=[dict(common, plan_hashes=["anchor"])])
            observations = [(start, [None], {"state": "state", "plan": "anchor"})]
            policy = SimpleNamespace(last=original)

            def execution(current, *_):
                return dict(plan_sha256=array_hash(current.last), heads=[10], active=[4]*10, prefix_layers=16)

            with patch("smolvla_latency.check_execution", side_effect=execution):
                _, reference = policy_preflight(source, rep, path, policy, observations, anchor, export=True)
                reference_env = {"uuid": "v100"}
                policy.last = original.copy()
                policy.last[0, 0] += .001
                report, _ = policy_preflight(reference_env, rep, path, policy, observations, anchor, reference)
                self.assertEqual(report["mode"], "numeric")
                self.assertEqual(report["metrics"][0]["heads"], [10])
                with self.assertRaisesRegex(ValueError, "export reference plans"):
                    policy_preflight(reference_env, rep, path, policy, observations, anchor)
                policy.last[0, 0] += .003
                with self.assertRaisesRegex(ValueError, "parity failed"):
                    policy_preflight(reference_env, rep, path, policy, observations, anchor, reference)

    def test_start_frame_render_drift(self):
        row = dict(task_id=2, init_id=26, raw_init_sha256="init", env_seed=103026)
        pixels = {key: np.zeros((8, 8, 3), np.uint8) for key in ("image", "image2")}
        live = {key: array.copy() for key, array in pixels.items()}
        live["image2"][0, 0, 0] = 1
        hashes = dict(state_sha256="state", proprio_sha256="q",
                      rgb_sha256=[array_hash(array) for array in live.values()])
        ref = {**row, **hashes, "rgb_sha256": [array_hash(array) for array in pixels.values()]}
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "rgb.npz"
            save_start_frame(path, pixels)
            raw, audit = match_start_frames(row, {"pixels": live}, hashes, ref, path)
            np.testing.assert_array_equal(raw["pixels"]["image2"], pixels["image2"])
            self.assertEqual(audit["rgb_sha256"], ref["rgb_sha256"])
            self.assertEqual(audit["rendered_rgb_sha256"], hashes["rgb_sha256"])
            self.assertEqual(audit["reset_rgb_drift"]["image2"]["changed_channels"], 1)
            with self.assertRaisesRegex(ValueError, "physical start"):
                match_start_frames(row, {"pixels": live}, dict(hashes, proprio_sha256="bad"), ref, path)
            live["image2"][0, 0, 0] = 2
            with self.assertRaisesRegex(ValueError, "Different RGB"):
                match_start_frames(row, {"pixels": live}, hashes, ref, path)
            live["image2"].fill(1)
            with self.assertRaisesRegex(ValueError, "Different RGB"):
                match_start_frames(row, {"pixels": live}, hashes, ref, path)

    def test_validation(self):
        pred = torch.zeros(2, 50, 7)
        pred[1, :, :6] = 1
        truth = torch.zeros_like(pred)
        truth[:, :, 6] = -1
        truth[1, 1:, 6] = 1
        valid = torch.ones(2, 50, dtype=torch.bool)
        data = SimpleNamespace(batch=lambda ids, *_: (pred[ids], truth[ids], valid[ids]))
        model = SimpleNamespace(forward_all=lambda x: {16:x})

        def measure(micro):
            return validation(model, False, data, [0, 1], None, "cpu", micro)

        for micro in (1, 2):
            scores = measure(micro)
            for n in (10, 50):
                self.assertAlmostEqual(scores[f"16/rmse{n}"], .5**.5)
            self.assertEqual(scores["16/switch_error"], 1)
            self.assertEqual(scores["16/switch_count"], 1)
        valid[1, 1:] = False
        scores = measure(2)
        for n in (10, 50):
            self.assertAlmostEqual(scores[f"16/rmse{n}"], (1/(n+1))**.5)
        self.assertIsNone(scores["16/switch_error"])
        self.assertEqual(scores["16/switch_count"], 0)

    def test_siblings(self):
        iv = torch.arange(32.).view(1, 16, 2)
        maps = torch.eye(16).view(1, 1, 16, 16)
        maps[:, :, 2] = maps[:, :, 0]
        self.assertGreater(diversity(maps, iv, "all_temporal"), 0.)
        self.assertEqual(diversity(maps, iv, "siblings"), 0.)
        maps[:, :, 1] = maps[:, :, 0]
        self.assertAlmostEqual(float(diversity(maps, iv, "siblings")), .1/8)
        self.assertAlmostEqual(float(diversity(maps, iv*0, "siblings")), .1/8)

    def test_inputs(self):
        robot = dict(eef=dict(pos=[1, 2, 3], quat=[0., 0., .5**.5, .5**.5]),
                     gripper=dict(qpos=[.01, -.01]))
        np.testing.assert_allclose(canonical_state(robot), [1, 2, 3, 0, 0, np.pi/2, .01, -.01])
        views = torch.randn(2, 3, 8, 8)
        np.testing.assert_equal(np.argmin(camera_distances(views, views), 1), [0, 2])
        np.testing.assert_equal(np.argmin(camera_distances(views.flip(0, 2, 3), views), 1), [3, 1])

    def test_freeze_confirm(self):
        env = dict(code={"model":"x"}, uuid="a", commit="one")
        self.assertTrue(compatible_env(env, dict(env, commit="two")))
        self.assertFalse(compatible_env(env, dict(env, code={"model":"y"})))
        self.assertFalse(compatible_env(env, dict(env, uuid="b")))
        tasks = [(str(i), str(i), np.arange(50)[:, None]) for i in range(10)]
        data = bank(tasks)
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            write(root/"bank", data)
            args = SimpleNamespace(bank=root/"bank", reports=[], selection=None, freeze=True,
                                   timing=root/"timing", early=False)
            results = []
            def report(sig, split, selection=None):
                path = root/f"{split}_{len(args.reports)}"
                rows = [dict(r, success=i%2 == 0, state_sha256=r["raw_init_sha256"],
                             rgb_sha256=["a","b"], proprio_sha256="c") for i,r in enumerate(data[split])]
                plan = dict(policy=sig, environment=env, split=split, smoke=False, selection=selection)
                write(path, dict(status="completed", target=len(rows), episodes=rows, plan=plan))
                args.reports.append(path)
                return path
            for arch, steps in (("fm",10), ("fm",5), ("fm",2), ("fm",1),
                                ("tree",None), ("flat",None), ("fm",10)):
                sig = dict(architecture=arch, steps=steps, depth=16, bank=digest(data))
                if len(results) >= 4:
                    sig["adaptation"] = dict(step=4000, steps=4000, overfit=False, applied="batches")
                path = report(sig, "dev")
                results.append(dict(report=sha(path), policy=sig, plan_ms=dict(p50=steps or 1), ten_ms={}))
            write(args.timing, dict(status="completed", environment=dict(env, commit="two"), results=results))
            selection = analyze(args)
            self.assertEqual(selection["fast"], "fm1")
            self.assertEqual(len(selection["policies"]), 5)
            args.reports.pop()
            with self.assertRaises(ValueError):
                analyze(args)
            args.freeze, args.reports, args.selection = False, [], root/"selection"
            write(args.selection, selection)
            for sig in selection["policies"]:
                report(sig, "confirm", digest(selection))
            result = analyze(args)
            self.assertIn("fm10_adapt", result["comparisons"])
            self.assertEqual(result["results"]["fm10_adapt"]["plan_ms"]["p50"], 10)
            args.reports.pop(3)
            with self.assertRaises(ValueError):
                analyze(args)

    def test_joint_fixed_and_best_confirmation(self):
        env = dict(gpu="fixture")
        data = bank([(str(i), str(i), np.arange(50)[:, None]) for i in range(10)])
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            args = SimpleNamespace(bank=root/"bank.json", reports=[], selection=None, freeze=True,
                                   timing=[root/"timing.json"], early=False, budget=30000, best_grid=[])
            write(args.bank, data)
            timing = []

            def report(sig, count, split="dev", selection=None):
                rows = [dict(r, success=i < count, state_sha256=r["raw_init_sha256"],
                             rgb_sha256=["a", "b"], proprio_sha256="c") for i,r in enumerate(data[split])]
                path = root/f"{split}_{report_name(sig, True)}.json"
                write(path, dict(status="completed", target=len(rows), episodes=rows,
                                 plan=dict(policy=sig, environment=env, split=split, smoke=False, selection=selection)))
                return path

            def record_timing(sig, path):
                p50 = sig["steps"] or (1 if sig["depth"] == 16 else .75)
                timing.append(dict(report=sha(path), policy=sig, plan_ms=dict(p50=p50), ten_ms={}))

            for steps in (10, 5, 2, 1):
                sig = dict(architecture="fm", steps=steps, depth=16, weights="native", bank=digest(data))
                path = report(sig, 50)
                args.reports.append(path)
                record_timing(sig, path)
            best_steps = dict(tree=12000, flat=4000, fm=30000)
            for step in DEV_STEPS:
                for arch in best_steps:
                    recipe = dict(steps=4000 if step == 4000 else 30000, step=step, overfit=False,
                                  applied=f"batches_{step}", shared_init="fm" if arch == "fm" else "direct")
                    if step > 4000:
                        recipe["continuation"] = dict(weights=f"{arch}_4000", step=4000, batches="batches_4000")
                    sig = dict(architecture=arch, steps=10 if arch == "fm" else None, depth=16,
                               weights=f"{arch}_{step}", bank=digest(data), adaptation=recipe)
                    path = report(sig, 70 if step == best_steps[arch] or (arch == "flat" and step == 12000) else 50)
                    args.best_grid.append(path)
                    if step == 30000:
                        args.reports.append(path)
                    if step in (30000, best_steps[arch]):
                        record_timing(sig, path)
                    if step == 12000 and arch == "tree":
                        early = dict(sig, depth=10)
                        early_path = report(early, 80)
                        args.early12 = [early_path, path]
                        record_timing(early, early_path)
                    if step == 24000 and arch == "tree":
                        shallow_paths = []
                        for depth in (6, 10):
                            early = dict(sig, depth=depth)
                            early_path = report(early, 80)
                            shallow_paths.append(early_path)
                            record_timing(early, early_path)
                        args.early24 = [*shallow_paths, path]
                        record_timing(sig, path)
                    if step == 30000 and arch in ("tree", "flat"):
                        early = dict(sig, depth=10)
                        path = report(early, 70)
                        args.reports.append(path)
                        record_timing(early, path)
                    if step == 30000 and arch == "fm":
                        fm1 = dict(sig, steps=1)
                        path = report(fm1, 60)
                        args.reports.append(path)
                        record_timing(fm1, path)
            args.early = True
            args.timing.append(root/"timing_extra.json")
            write(args.timing[0], dict(status="completed", environment=env, results=timing[:-1], observation_sha256="archive"))
            write(args.timing[1], dict(status="completed", environment=env, observation_sha256="archive",
                                      results=[dict(timing[0], plan_ms={"p50":10.6}), timing[-1]]))
            selection = analyze(args)
            self.assertEqual(len(selection["policies"]), 14)
            early24 = selection["groups"]["early24"]
            self.assertEqual(set(early24), {"tree6", "tree10", "tree16", "fm1", "fm10", "fm1_adapt", "fm10_adapt"})
            for depth in (6, 10, 16):
                self.assertEqual(early24[f"tree{depth}"]["weights"], "tree_24000")
            self.assertEqual(sum(early24["fm1"] == sig for sig in selection["policies"]), 1)
            self.assertEqual(selection["groups"]["early12"]["tree16"], selection["groups"]["best_dev100"]["tree16"])
            self.assertEqual(selection["groups"]["early12"]["tree10"]["adaptation"]["step"], 12000)
            self.assertNotIn("flat10", selection["groups"]["early12"])
            for name in ("fm10_adapt", "fm1_adapt"):
                self.assertEqual(selection["groups"]["early12"][name], selection["groups"]["fixed_budget"][name])
            original = args.early12
            args.early12 = [args.reports[-1], original[1]]
            with self.assertRaisesRegex(ValueError, "Early12"):
                analyze(args)
            args.early12 = original
            original24 = args.early24
            args.early24 = [*original24[:2], original[1]]
            with self.assertRaisesRegex(ValueError, "Early24"):
                analyze(args)
            args.early24 = original24
            self.assertTrue(selection["timing_stability"]["needs_review"])
            self.assertAlmostEqual(selection["timing_stability"]["spread_pct"], 6.)
            self.assertEqual(selection["primary_group"], "fixed_budget")
            for label, step in (("tree16", 12000), ("flat16", 4000), ("fm10_adapt", 30000)):
                self.assertEqual(selection["groups"]["best_dev100"][label]["adaptation"]["step"], step)
            args.freeze, args.selection = False, root/"selection.json"
            write(args.selection, selection)
            args.reports = [report(sig, 170, "confirm", digest(selection)) for sig in selection["policies"]]
            result = analyze(args)
            self.assertEqual(result["n"], 300)
            self.assertEqual(result["tables"]["early12"]["left"], "tree10")
            self.assertEqual(result["tables"]["early24"]["left"], "tree6")
            self.assertEqual(result["tables"]["early24"]["comparisons"]["tree10_vs_fm1"]["role"], "secondary")
            self.assertIn("fm1_adapt", result["tables"]["fixed_budget"]["results"])
            primary = result["tables"]["fixed_budget"]["comparisons"]
            for pair in ("tree10_vs_flat10", "tree10_vs_tree16", "flat10_vs_flat16"):
                self.assertEqual(primary[pair]["role"], "secondary")
            self.assertNotIn("holm", primary["flat16"])
            for control in ("fm10", "fm10_adapt", "fm1", "fm1_adapt"):
                self.assertIn("holm", primary[control])
            self.assertNotIn("holm", result["tables"]["best_dev100"]["comparisons"]["flat16"])
            self.assertEqual(result["tables"]["fixed_budget"]["results"]["tree16"]["policy"]["adaptation"]["step"], 30000)
            self.assertEqual(result["tables"]["best_dev100"]["results"]["tree16"]["policy"]["adaptation"]["step"], 12000)

    def test_windows(self):
        split = make_split([dict(task_id=i//10,episode=i,length=53,start=53*i) for i in range(100)])
        self.assertEqual(len(set(split["validation"])),160)
        self.assertEqual(schedule(split,3,101),schedule(split,6,101)[:3])
        self.assertFalse(set(split["validation"]) & set(sum(schedule(split,40,101),[])))
        actions = torch.randn(70,7)
        for start in [0,1,3,51,52]:
            target, valid = window(actions,start,53)
            self.assertTrue(torch.equal(target[valid],actions[start:min(start+50,53)]))
            pred = torch.randn_like(target)
            original = objective(pred[None],target[None],valid[None])
            target[~valid] = 100.
            self.assertEqual(original, objective(pred[None],target[None],valid[None]))

    def test_geometry(self):
        legacy = k21_tree.build(torch)
        for h in (20,50):
            durations = torch.randn(4,4)
            iv,w = roots(durations,h)
            if h == 20:
                torch.testing.assert_close(w,legacy["root_weights"](legacy["root"](durations)))
            for _ in range(2):
                prev = w
                logits = torch.randn(iv.shape[:2])
                old = iv
                iv,w = children(iv,w,logits,h)
                if h == 20:
                    expected,cut = legacy["split"](old,logits)
                    torch.testing.assert_close(iv,expected)
                    torch.testing.assert_close(w,legacy["split_weights"](prev,old,cut))
                torch.testing.assert_close(w.unflatten(-1,(-1,2)).sum(-1),prev)
                torch.testing.assert_close(w.sum(-1),torch.ones(4,h))
                self.assertTrue((w>=0).all() and (iv[...,1]>iv[...,0]).all())
                self.assertTrue((iv[:,0,0]==0).all() and (iv[:,-1,1]==h).all())

    def test_exits(self):
        template = None
        for mode, counts in (("tree",[24,72,240]),("flat",[96,160,256])):
            torch.manual_seed(101)
            model = Temporal(FakeNative(),mode)
            head = model.heads["6"].mlp[0].weight
            if template is not None:
                self.assertTrue(torch.equal(template,head))
            template = head
            self.assertNotEqual(head.data_ptr(),model.heads["10"].mlp[0].weight.data_ptr())
            all_outputs = model.decode(FakeExpert(),nn.Identity(),2,None)
            self.assertEqual(model.counters["heads"],[6,10,16])
            for d,count in zip((6,10,16),counts):
                pred = model.decode(FakeExpert(),nn.Identity(),2,d)
                self.assertEqual(pred.shape,(2,50,7))
                torch.testing.assert_close(pred,all_outputs[d])
                self.assertEqual(model.counters["heads"],[d])
                self.assertEqual(sum(model.counters["active"]),count)
                model.zero_grad()
                pred.square().mean().backward()
                self.assertGreater(model.query.grad.norm(),0)
                if mode=="tree" and d==16:
                    self.assertGreater(model.split[1].lin.weight.grad.norm(),0)

    def test_transport_tree_joint_plan(self):
        keys = proprio_keys("transport")
        obs = dict(zip(keys, (np.ones(3), [0, 0, 0, 1], [0.1, 0.2],
                              -np.ones(3), [0, 0, 0, 1], [0.3, 0.4]), strict=True))
        state = observation_state("transport", obs, DEFAULT_ORIENTATION_ENCODING)
        np.testing.assert_array_equal(state[[0, 8]], [1, -1])
        self.assertEqual(k21_model.state11(state[None]).shape, (1, 22))
        prompt = bar_prompt("transport", state, np.zeros(16), np.ones(16))
        self.assertEqual(sum(part["type"] == "image" for part in prompt[1]["content"]), 3)

        spec = CODEC_SPECS["rvq20_two_arm"]
        model = k34_model.build(torch)["make"]("parents_attn24", k26_model.fake_bar(torch),
                                             -np.ones(12), np.ones(12), np.zeros(10), np.ones(10), seed=101)
        model.attach_exits()
        model.eval()
        train = dict(task="transport", action_spec=spec.as_dict(), embodiment=0, image_size=224,
                     state_center=[0.] * 16, state_scale=[1.] * 16)
        policy = ExitPolicy(model, None, None, train, torch.device("cpu"), torch.float32)
        inputs = k26_model.fake_batch(torch, B=1, pad=0)
        check_initial_outputs(policy, inputs, state[None])
        for depth in (8, 16, 24):
            model.exit_depth = depth
            out = policy.forward(inputs, state[None])
            self.assertEqual(tuple(out["arm"].shape), (1, 20, 12))
            self.assertEqual(tuple(out["grip_logit"].shape), (1, 20, 2))
            commands = policy.plan_chunk(inputs, state)
            self.assertEqual(commands.shape, (20, 14))
            np.testing.assert_allclose(commands[:, spec.arm_axes], out["arm"][0].detach().numpy())
            np.testing.assert_array_equal(commands[:, spec.grippers],
                                          np.where(out["grip_logit"][0].detach().numpy() > 0, 1, -1))
        target = torch.zeros(1, 20, 14)
        target[:, :3, 6] = 1
        target[:, :3, 13] = -1
        grip = torch.zeros(1, 20, 2, requires_grad=True)
        arm = torch.zeros(1, 20, 12, requires_grad=True)
        loss, _, _ = k21_model.loss_fn(torch, dict(arm=arm, grip_logit=grip), target,
                                       torch.arange(20)[None, :] < 3)
        loss.backward()
        self.assertTrue((grip.grad[0, :3, 0] < 0).all())
        self.assertTrue((grip.grad[0, :3, 1] > 0).all())
        self.assertFalse(grip.grad[0, 3:].any())

    def test_square(self):
        legacy = {**source_hashes(), **SINGLE_ARM_MODEL_HASHES, "k34_model.py": SINGLE_ARM_K34_MODEL_SHA256}
        legacy.pop("k34_split_regularization.py")
        old = legacy.copy()
        old["robomimic_square_tree_exits.py"] = PRE_FLAT_SHA256
        old["robomimic_square_tree.py"] = PRE_TASK_REGISTRY_TREE_SHA256
        self.assertTrue(compatible_sources(old))
        old["k34_model.py"] = "wrong"
        self.assertFalse(compatible_sources(old))

        pre_tail = legacy.copy()
        pre_tail["robomimic_square_tree_exits.py"] = PRE_TAIL_EXITS_SHA256
        pre_tail["robomimic_square_tree.py"] = PRE_TAIL_TREE_SHA256
        self.assertTrue(compatible_sources(pre_tail))
        pre_tail["robomimic_square_tree.py"] = PRE_TASK_REGISTRY_TREE_SHA256
        self.assertFalse(compatible_sources(pre_tail))
        for mode in k26_model.MODES:
            model = k34_model.build(torch)["make"](mode,k26_model.fake_bar(torch),-np.ones(6),np.ones(6),seed=101)
            model.attach_exits()
            model.eval()
            policy = SimpleNamespace(model=model,device=torch.device("cpu"),dtype=torch.float32)
            check_initial_outputs(policy,k26_model.fake_batch(torch,B=2,pad=2),np.zeros((2,8)))
            self.assertFalse(ExitPolicy.counter_problems(policy))
            if mode == "parents_attn24":
                router = model.router
                q = torch.randn(2,28,router.H)
                image = torch.randn(2,13,router.Dv)
                valid = torch.ones(2,13,dtype=torch.bool)
                keys,values = router.project_bank(image,valid)
                args = (q,keys,values,valid,(4,8,16),True)
                before = router(*args)[0]
                capture_live(router)
                self.assertTrue(torch.equal(before,router(*args)[0]))
                iv = torch.arange(32.).view(1,16,2).requires_grad_()
                loss = diversity(router.live,iv)
                loss.backward()
                self.assertIsNone(iv.grad)
                self.assertGreater(router.Wq.weight.grad.norm(),0)
                self.assertGreater(router.Wk.weight.grad.norm(),0)

    def test_smolvla_root_groups(self):
        from smolvla_train import groups, optimizer

        class Model(torch.nn.Module):
            def __init__(self):
                super().__init__()
                self.query = torch.nn.Parameter(torch.ones(4, 2))
                self.duration = torch.nn.Linear(2, 1)
                self.split = torch.nn.Linear(2, 1)
                self.expand = torch.nn.Linear(2, 2)
                self.heads = torch.nn.ModuleDict({str(d): torch.nn.Linear(2, 7) for d in (6, 10, 16)})
                self.native = torch.nn.Module()
                self.native.vlm_with_expert = torch.nn.Module()
                self.native.vlm_with_expert.lm_expert = expert = torch.nn.Module()
                expert.layers = torch.nn.ModuleList(torch.nn.Linear(2, 2) for _ in range(16))
                expert.norm = torch.nn.LayerNorm(2)

        model = Model()
        new, expert = groups(model, False, "root_only")
        self.assertEqual(set(new), {"query", "duration.weight", "duration.bias", "heads.6.weight", "heads.6.bias"})
        self.assertEqual(len(expert), 14)
        self.assertEqual(len(optimizer(new, expert, True).param_groups), 1)
        self.assertFalse(any(p.requires_grad for p in expert.values()))
        self.assertEqual(len(optimizer(new, expert, False).param_groups), 2)
        self.assertTrue(all(p.requires_grad for p in expert.values()))
        self.assertTrue(all(not p.requires_grad for n, p in model.named_parameters() if n not in new | expert))


if __name__ == "__main__":
    torch.set_num_threads(2)
    unittest.main()
