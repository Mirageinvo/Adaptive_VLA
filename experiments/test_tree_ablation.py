from collections import Counter
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import patch
from uuid import uuid4

import numpy as np
import torch
from torch import nn

import k26_model
import k34_model
from profile_tree_cost import Operations
from robomimic_square_aa_trace import compare_archived_pair, first_difference, needs_independent_repeat, trace
from robomimic_measurements import policy_contract
from smolvla_flat4 import Flat4Joint
from smolvla_prepare import read, sha, write
from smolvla_tree import Temporal
from square_tree_variants import configure, contract, feature_diagnostics, frozen_geometry, parent_input
from test_smolvla import FakeExpert, FakeNative
from tree_ablation import GRID, SMOL, SQUARE, protocol, queue, smolvla_commands
from tree_ablation_io import validate_analysis_stage
from tree_ablation_jobs import Job, command_artifacts, command_job, complete, refresh, require_dependencies
from tree_ablation_manifest import freeze_json
from tree_ablation_measurements import import_measurements
from tree_ablation_reserve import qpos_matches
from tree_ablation_smolvla import audit_reserve, paired_rows
from tree_ablation_square import freeze_weights, recipe_matches, verify_aa
from tree_ablation_statistics import CONTRASTS, SQUARE_MAIN_EFFECTS, bootstrap


class TreeAblationTests(unittest.TestCase):
    def test_smolvla_pairing_supports_json_camera_hash_lists(self):
        with TemporaryDirectory() as directory:
            root = Path(directory)
            policy = {"weights": "test"}
            rows = [dict(task_id=i, init_id=0, raw_init_sha256=str(i), env_seed=i, state_sha256=str(i),
                         proprio_sha256="p", rgb_sha256=["camera-a", "camera-b"], success=True)
                    for i in range(10)]
            plan = dict(policy=policy, split="confirm", smoke=False, environment={})
            anchor, output = root / "reference.json", root / "result.json"
            write(anchor, dict(status="completed", plan=plan, episodes=rows))
            plan = dict(plan, reference_report_sha256=sha(anchor))
            selection = dict(split="confirm", anchor=policy, dev_states=[],
                             confirm_states=[(row["task_id"], row["state_sha256"]) for row in rows])
            write(output, dict(status="completed", plan=plan, episodes=rows))
            self.assertEqual(paired_rows(output, policy, selection, anchor), rows)
            rows[0]["rgb_sha256"].reverse()
            write(output, dict(status="completed", plan=plan, episodes=rows))
            with self.assertRaisesRegex(ValueError, "weights and starts"):
                paired_rows(output, policy, selection, anchor)

    def test_cu_requires_its_own_smoke_on_the_training_host(self):
        with TemporaryDirectory() as directory:
            root = Path(directory)
            artifact = root / "report.json"
            write(artifact, dict(status="completed"))
            rows = queue()
            expected = tuple(SQUARE)
            complete(root, rows, Job("SQ_SMOKE_101", "S00", expected), [artifact])
            with self.assertRaisesRegex(ValueError, "SQ_SMOKE_101/CU"):
                require_dependencies(root, rows, Job("CU_101_K26"))
            complete(root, rows, Job("SQ_SMOKE_101", "CU", expected), [artifact])
            require_dependencies(root, rows, Job("CU_101_K26"))
            with self.assertRaisesRegex(ValueError, "SQ_SMOKE_101"):
                require_dependencies(root, rows, Job("S10_101_K34"))
            artifact.unlink()
            with self.assertRaisesRegex(ValueError, "SQ_SMOKE_101/CU"):
                require_dependencies(root, rows, Job("CU_101_K26"))

    def test_factorial_effects_average_seeds_within_start(self):
        arms = {"S00": [1, 1], "S10": [0, 1], "S01": [1, 0], "S11": [0, 0]}
        outcomes = {(arm, seed): (v if seed == 101 else v[::-1])
                    for seed in (101, 102) for arm, v in arms.items()}
        contrasts = {**SQUARE_MAIN_EFFECTS, "interaction": CONTRASTS["square"]["interaction"]}
        _, means, _ = bootstrap(outcomes, [0, 0], contrasts, samples=128)
        self.assertEqual({row["contrast"]: row["delta_pp"] for row in means},
                         {"parent_main": 50., "interval_main": 50., "interaction": 0.})
        self.assertTrue(all(row["degenerate_bootstrap"] for row in means))

    def test_square_renderer_change_requires_a_separate_sensor_bank(self):
        from tree_ablation_square import renderer_contract, require_renderer

        with patch.dict("os.environ", {"MUJOCO_GL": "osmesa", "PYOPENGL_PLATFORM": "osmesa",
                                      "GALLIUM_DRIVER": "llvmpipe", "LP_NUM_THREADS": "2"}, clear=True):
            with self.assertRaisesRegex(ValueError, "freshly recorded"):
                require_renderer({})
            bank = {"renderer": renderer_contract()}
            self.assertEqual(require_renderer(bank), bank["renderer"])
            with patch.dict("os.environ", {"LP_NUM_THREADS": "4"}):
                with self.assertRaisesRegex(ValueError, "recorded in the bank"):
                    require_renderer(bank)

    def test_square_smoke_receipt_survives_temporary_manifest_removal(self):
        with TemporaryDirectory() as directory, TemporaryDirectory() as scratch:
            r = Path(directory)
            tmp = Path(scratch) / "train.json"
            write(tmp, dict(status="completed", step=3))
            job = Job("SQ_SMOKE_101", "S10", ("S10", "S00"))
            complete(r, queue(), job, [tmp])
            original = sha(tmp)
            tmp.unlink()
            receipt = read(r / "queue_receipts/SQ_SMOKE_101/S10.json")
            saved, = receipt["artifacts"]
            self.assertEqual(sha(Path(saved["path"])), original)
            self.assertEqual(refresh(r, queue())[job.name]["status"], "partial")

    def test_square_trace_separates_physics_rendering_and_model(self):
        class Env:
            def __init__(self, drift=0):
                self.state = np.zeros(1)
                self.drift = drift

            def get_state(self):
                return {"states": self.state}

            def step(self, action):
                self.state += action + self.drift
                return {"rgb": self.state.copy(), "proprio": self.state.copy()}, 0, False, {}

            def is_success(self):
                return {"task": False}

        observations = dict(rgb=np.zeros(1), proprio=np.zeros(1))
        fixed = np.ones((3, 1))
        cameras, proprio = ("rgb",), ("proprio",)
        left, _ = trace(Env(), observations, 3, cameras, proprio, fixed=fixed, plan_steps=(0, 2))
        right, _ = trace(Env(.001), observations, 3, cameras, proprio, fixed=fixed, plan_steps=(0, 2))
        diff = first_difference(left, right, cameras, proprio)
        self.assertEqual((diff["event"], diff["commands_applied"]), ("physics", 1))
        self.assertEqual(left["states"][:, 0].tolist(), [0, 1, 2, 3])
        self.assertIsNone(first_difference(left, left, cameras, proprio))
        drift = dict(left, rgb=np.array([[0.], [1.]]))
        self.assertEqual(first_difference(left, drift, cameras, proprio)["event"], "rgb")
        a = dict(left, plans=np.zeros((2, 20, 7)))
        b = dict(left, plans=np.ones((2, 20, 7)))
        self.assertEqual(first_difference(a, b, cameras, proprio)["event"], "model_plan")

    def test_fixed_square_replay_preserves_transient_success(self):
        class Env:
            step_number = 0

            def get_state(self):
                return {"states": np.zeros(1)}

            def step(self, action):
                self.step_number += 1
                return {}, 0, False, {}

            def is_success(self):
                return {"task": self.step_number == 1}

        data, summary = trace(Env(), {}, 3, (), (), fixed=np.ones((3, 1)))
        self.assertEqual(data["success_by_step"].tolist(), [True, False, False])
        self.assertEqual(summary, dict(steps=3, first_success_step=1, ever_success=True, final_success=False, done=False))
        other = dict(data, success_by_step=np.array([False, True, False]))
        self.assertEqual(first_difference(data, other, (), ()),
                         dict(event="success_signal", commands_applied=1, left=True, right=False))
        self.assertTrue(needs_independent_repeat([dict(closed_loop=None, terminal=[summary, summary])]))
        self.assertFalse(needs_independent_repeat([dict(closed_loop=None, terminal=[summary, dict(summary, done=True)])]))

    def test_archived_rgb_drift_matches_commands_and_counts_pixels(self):
        rgb = np.zeros((2, 1, 2, 3), dtype=np.uint8)
        changed = rgb.copy()
        changed[1, 0, 0, :] = [255, 10, 0]
        archive = dict(a_rgb=rgb, b_rgb=changed, a_plan_steps=[0, 16], b_plan_steps=[8, 16],
                       a_states=np.zeros((2, 1)), b_states=np.array([[0.], [1.]]),
                       a_plans=np.array([[0], [1]]), b_plans=np.array([[0], [2]]))
        comparison = compare_archived_pair(archive, ("a", "b"), ("rgb",))
        delta = comparison["rgb"]["rgb"]
        self.assertEqual((delta["frames"], delta["changed_frames"], delta["max_changed_pixels"]), (1, 1, 1))
        self.assertEqual((delta["max_abs"], delta["first"]["commands_applied"]), (255, 16))
        self.assertAlmostEqual(delta["rmse"], np.sqrt((255**2 + 10**2) / 6))
        self.assertEqual((comparison["first_plan_step"], comparison["first_physics_step"]), (16, 1))

    def test_primary_stages_require_verified_reserve_contrasts(self):
        smol = [dict(suite="smolvla", bank="confirm", depth=6, bank_split="confirm", role="exploratory", contrast=contrast)
                for contrast in CONTRASTS["smolvla"]]
        square = [dict(suite="square", bank="square", depth=24, contrast=contrast) for contrast in CONTRASTS["square"]]
        for stage in ("smolvla-paired", "primary", "final"):
            with self.assertRaisesRegex(ValueError, "independent reserve"):
                validate_analysis_stage(stage, smol + square)
            with self.assertRaisesRegex(ValueError, "independent reserve"):
                validate_analysis_stage(stage, [dict(row, role="primary_bank") for row in smol] + square)
            validate_analysis_stage(stage, [dict(row, bank="reserve", bank_split="reserve", role="primary_bank")
                                            for row in smol] + square)

    def test_import_requires_the_exact_frozen_profile_suite(self):
        with TemporaryDirectory() as directory:
            root = Path(directory)
            selection = root / "selection.json"
            arms = {f"{arm}_{seed}": {"policies": {"6": dict(weights=f"{arm}-{seed}", depth=6)}}
                    for arm in ("T", "R", "J4", "F16") for seed in (101, 102)}
            write(selection, dict(arms=arms, anchor={"weights": "anchor"}))
            paths = []
            for label, arm in arms.items():
                for section in ("model", "decoder"):
                    path = root / f"{label}_{section}.json"
                    write(path, dict(status="completed", suite="smolvla", section=section, batch=1, report_sha256="sr",
                                     policy=arm["policies"]["6"], execution={"heads": [6]}, estimated_flops=1,
                                     vram_bytes={"peak_allocated": 10, "peak_reserved": 12}))
                    paths.append(path)
            cfg = dict(selection=selection, reports=paths[:-1])
            output = root / "import.json"
            with self.assertRaisesRegex(ValueError, "measurements are still missing"):
                import_measurements("MS_COST", cfg, output)
            self.assertFalse(output.exists())
            cfg["reports"] = paths
            import_measurements("MS_COST", cfg, output)
            row = read(paths[-1])
            row["policy"]["depth"] = 16
            write(paths[-1], row)
            with self.assertRaisesRegex(ValueError, "differs from the study lock"):
                import_measurements("MS_COST", cfg, output)

    def test_square_reuse_resolves_to_the_matching_fit_job(self):
        args = SimpleNamespace(action="reuse", suite="square", arm="CL", seed=102, stage="k26", job_id=None)
        self.assertEqual(command_job(args, queue(), SMOL, SQUARE, GRID), Job("CL_102_K26"))
        args.arm = "CU"
        with self.assertRaisesRegex(ValueError, "Reuse supports"):
            command_job(args, queue(), SMOL, SQUARE, GRID)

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
        result = audit_reserve(bank, [dict(status="completed", target=1,
                                          episodes=[dict(unused[0], env_seed=29, state_sha256="settled")])])
        self.assertEqual(result["balanced_count"], 20)
        self.assertEqual(Counter(row["task_id"] for row in result["selected"]), {task: 2 for task in range(10)})
        self.assertEqual(len(result["overlap"]), 2)
        self.assertFalse(result["independence_ready"])
        with self.assertRaisesRegex(ValueError, "lacks completed"):
            audit_reserve(bank, [dict(episodes=[])])

    def test_archive_comparison_uses_the_original_joint_values(self):
        official = np.array([0., 1., 2., 3., 4.], dtype=np.float32)
        legacy = np.array([[.05, 1.0000005, 2., 9., 8.], [0., 4., 5., 3., 4.]])
        np.testing.assert_array_equal(qpos_matches(official, legacy, 2, 2), [0])
        with self.assertRaisesRegex(ValueError, "Incompatible"):
            qpos_matches(official, legacy[:, :4], 2, 2)

    def test_repeat_protocol_and_selection_preserve_the_original_bytes(self):
        with TemporaryDirectory() as folder:
            path = Path(folder) / "protocol.json"
            written = protocol()
            write(path, written)
            start = path.read_bytes()
            freeze_json(path, protocol())
            self.assertEqual(path.read_bytes(), start)
            selection = Path(folder) / "selection.json"
            values = dict(dev_states=[(2, "dev")], confirm_states=[(3, "confirm")], historical_states=[(4, "old")])
            freeze_json(selection, values)
            start = selection.read_bytes()
            freeze_json(selection, values)
            self.assertEqual(selection.read_bytes(), start)
            with self.assertRaises(ValueError):
                freeze_json(selection, dict(values, dev_states=[]))

    def test_smoke_anchors_all_probes_on_the_selected_gpu(self):
        args = SimpleNamespace(data=Path("data"), results=Path("reports"), suite="smolvla", arm="J4", seed=102,
                               action="smoke", device="cuda:0")
        commands = smolvla_commands(args, {})
        evals = [command for command in commands if any(part.endswith("smolvla_eval.py") for part in command)]
        anchor, *heads = evals
        self.assertNotIn("--checkpoint", anchor)
        self.assertNotIn("--reference", anchor)
        self.assertEqual(len(heads), 3)
        for command in heads:
            self.assertEqual(command[command.index("--reference") + 1], anchor[anchor.index("--out") + 1])
        self.assertTrue(all(command[command.index("--device") + 1] == "cuda:0" for command in evals))

    def test_square_freeze_rejects_flat_k34_and_flat_k26(self):
        with TemporaryDirectory() as folder:
            root = Path(folder)
            bank = root / "bank.json"
            write(bank, {})
            paths = {(arm, seed): root / f"{arm}_{seed}" for arm in ("CL", "CU") for seed in (101, 102)}
            for path in paths.values():
                write(path / "train.json", {})
            valid_arch = "k34_parents_attn24_exits"
            for arch, mode in (("k34_flat_attn24_exits", "flat_attn24"), (valid_arch, "flat_attn24")):
                with patch("tree_ablation_square.freeze_arm", return_value={"policy": dict(architecture=arch, policy_mode="parents_attn24")}), \
                     patch("tree_ablation_square.linked_parent", return_value=(root / "parent.json", {"mode": mode})):
                    with self.assertRaisesRegex(ValueError, "requires a routed K-34"):
                        freeze_weights(paths, bank, root / "lock.json")

    def test_square_legacy_manifests_default_to_complete_windows(self):
        for recipe_key in ("batch_schedule_sha256", "window_counts"):
            fields = (recipe_key, "include_tail_windows")
            legacy = {recipe_key: "matched"}
            complete = dict(legacy, include_tail_windows=False)
            padded = dict(legacy, include_tail_windows=True)
            self.assertTrue(recipe_matches(legacy, complete, fields))
            self.assertTrue(recipe_matches(complete, legacy, fields))
            self.assertFalse(recipe_matches(legacy, padded, fields))
            self.assertFalse(recipe_matches(legacy, dict(complete, **{recipe_key: "different"}), fields))

    def test_square_aa_requires_two_trial_ids_and_tree_architecture(self):
        with TemporaryDirectory() as folder:
            root = Path(folder)
            bank, a, b, out = (root / name for name in ("bank", "a", "b", "out"))
            rows = [dict(seed=i, state_sha256=f"p{i}", rgb_sha256="rgb", proprio_sha256="state", success=True,
                         first_plan_sha256="plan", replans=1, steps=4, first_success_step=4, termination="success")
                    for i in range(16)]
            write(bank, dict(rows=rows))
            plan = dict(seeds=list(range(16)), architecture="k34_parents_attn24_exits", policy_mode="parents_attn24",
                        study_k26_mode="parents_attn24", study_bank_sha256=sha(bank), exit_depth=24,
                        aa_run_id=uuid4().hex)
            report = dict(status="completed", plan=plan, episodes=rows)
            write(a, report)
            write(b, report)
            with self.assertRaisesRegex(ValueError, "independent A/A"):
                verify_aa(bank, a, b, out)
            write(b, dict(report, plan=dict(plan, aa_run_id=uuid4().hex)))
            self.assertEqual(verify_aa(bank, a, b, out)["count"], 16)
            for path in (a, b):
                row = read(path)
                row["plan"]["architecture"] = "k34_flat_attn24_exits"
                write(path, row)
            with self.assertRaisesRegex(ValueError, "requires a routed K-34"):
                verify_aa(bank, a, b, out)

    def test_queue_infers_job_and_waits_for_every_unit_and_output(self):
        rows = queue()
        args = SimpleNamespace(action="dev", suite="square", arm="S10", seed=101, step=2500, job_id=None)
        phase = command_job(args, rows, SMOL, SQUARE, GRID)
        self.assertEqual(phase, Job("S10_101_DEV", "2500", ("2500", "4500")))
        args.job_id = "S00_101_DEV"
        with self.assertRaisesRegex(ValueError, "does not match"):
            command_job(args, rows, SMOL, SQUARE, GRID)
        with TemporaryDirectory() as folder:
            results = Path(folder)
            evidence = results / "depth_24.json"
            write(evidence, dict(status="completed"))
            complete(results, rows, phase, [evidence])
            self.assertEqual(refresh(results, rows)[phase.name]["status"], "partial")
            with self.assertRaisesRegex(ValueError, "S10_101_DEV"):
                require_dependencies(results, rows, Job("FINAL"))
            command = ["python", "robomimic_square_tree_exits.py", "evaluate", "--out", folder, "--depths", "8", "16", "24"]
            with self.assertRaises(FileNotFoundError):
                command_artifacts([command])
            write(results / "depth_08.json", dict(status="completed"))
            write(results / "depth_16.json", dict(status="completed"))
            complete(results, rows, Job(phase.name, "4500", phase.expected), command_artifacts([command]))
            self.assertEqual(refresh(results, rows)[phase.name]["status"], "verified")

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
