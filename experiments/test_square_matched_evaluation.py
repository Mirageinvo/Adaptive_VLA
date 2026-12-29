import json
import hashlib
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest

import k34_model
from robomimic_square_progress import ContactHistory
from square_progressive_flat_eval import ARMS, MatchedPolicy, compare_aa, phase_cases, reuse_audit_prefix
from square_libero_joint_sr import libero, paired_sr, square
from square_continue_matched import END, START, WARM, continuation_lr, publish, schedule
from square_final_summary import depth_interaction, matched_training, training_gain
from robomimic_can_replay import sha256, write_json
from square_temporal_distance_probe import distance_probe_patterns
from square_temporal_distance_statistics import (
    ACTION_ARMS, action_additivity_by_demo, analyze_report, compare_far_two_seeds, compare_matched,
    compare_two_seeds, far_exchange_order,
)


class MatchedSquareEvaluationTest(unittest.TestCase):
    def test_square_contact_requires_sustained_loss_and_tracks_regrasp(self):
        timeline = ContactHistory(release_steps=3)
        timeline.update(0, True, .01, .04)
        timeline.update(1, False, .01, .04, True)
        timeline.update(2, True, .01, .04)
        self.assertEqual(timeline.events, [])
        for index in range(3, 6):
            timeline.update(index, False, .01, .04, opening=index == 3)
        self.assertEqual(timeline.events, [dict(kind="commanded_release_near_peg", step=3, confirmed_at=5)])
        timeline.update(6, True, .1, .04)
        for index in range(7, 10):
            timeline.update(index, False, .1, .04)
        self.assertEqual(timeline.events[-2:], [dict(kind="regrasp", step=6),
                                                dict(kind="loss_away_from_peg", step=7, confirmed_at=9)])

    def test_joint_square_rejects_two_reports_from_the_tree_architecture(self):
        plan = dict(seeds=[101], policy_mode="parents_attn24", matched_readout=True,
                    study_bank_sha256="bank", study_renderer={}, gpu="GPU", simulator_versions={},
                    horizon=400, execute=8, plan_horizon=20, temporal_ensemble=False,
                    exit_depth=24, query_layers=352, readout_geometry_sha256="grid",
                    pilot_manifest_sha256="pilot", batch_schedule_sha256="schedule")
        rows = [dict(seed=101, state_sha256="state", rgb_sha256="rgb", proprio_sha256="proprio", success=1)]
        with TemporaryDirectory() as root:
            paths = [Path(root) / f"{i}.json" for i in range(4)]
            for i, path in enumerate(paths):
                mode = "progressive_flat_attn24" if i >= 2 else "parents_attn24"
                path.write_text(json.dumps(dict(status="completed", episodes=rows,
                                                plan=dict(plan, policy_mode=mode, training_seed=101 + i % 2))))
            self.assertEqual(square(paths[:2], paths[2:])["depth"], 24)
            with self.assertRaisesRegex(ValueError, "Progressive Flat"):
                square(paths[:2], paths[:2])

    def test_libero_l24_uses_l24_arm_and_checkpoint_metadata(self):
        starts = [dict(init_state_id=i, init_hash=str(i), init_hash_full=str(i), rollout_seed=101, success=1)
                  for i in range(5)]
        with TemporaryDirectory() as root:
            roots = [Path(root) / label for label in ("tree", "flat")]
            for folder, mode in zip(roots, ("parents_attn24", "flat_attn24"), strict=True):
                folder.mkdir()
                arms = {f"{mode}_s{seed}_d24": dict(spec=dict(ckpt_sha1="weight", source=dict(ckpt_sha1="source")))
                        for seed in (0, 1)}
                plan = dict(arms=arms, starts={"0": [0]}, source_plan_sha1="source-plan",
                            archive_contract="protocol", bar_revision="BAR", n_envs=5, env_seed=101, bounds=[],
                            bank=dict(bank_id="bank", files=[]), setup={}, baseline={"0:0": dict(episodes=starts)})
                raw = json.dumps(plan).encode()
                (folder / "plan.json").write_bytes(raw)
                for arm in arms:
                    block = folder / "rollouts" / arm / "t0_i0.json"
                    block.parent.mkdir(parents=True)
                    block.write_text(json.dumps(dict(episodes=starts, joint=dict(label=arm, k34_depth=24,
                        k34_plan_sha1=hashlib.sha1(raw).hexdigest(), k34_ckpt_sha1="weight", k34_source_sha1="source"))))
            result = libero(*roots, depth=24)
            self.assertEqual((result["depth"], result["common_starts"]), (24, 5))

    def test_depth_interaction_resamples_whole_starts_across_both_seeds(self):
        panel = {}
        with TemporaryDirectory() as root:
            for depth in (16, 24):
                plan = dict(seeds=[800, 801], matched_readout=True, study_bank_sha256="bank",
                            study_renderer={}, gpu="gpu", simulator_versions={}, horizon=400,
                            execute=8, plan_horizon=20, temporal_ensemble=False, exit_depth=depth,
                            query_layers=depth, readout_geometry_sha256="grid",
                            pilot_manifest_sha256="pilot", batch_schedule_sha256="schedule")
                for mode in ARMS:
                    for seed in (101, 102):
                        path = Path(root) / f"{mode}_{seed}_{depth}.json"
                        success = [int((depth == 16) == (seed == 101)), int((depth == 24) == (seed == 101))]
                        if mode == ARMS[1]:
                            success = [0, 0]
                        rows = [dict(seed=key, state_sha256=str(key), rgb_sha256="rgb", proprio_sha256="proprio",
                                     success=value) for key, value in zip(plan["seeds"], success, strict=True)]
                        path.write_text(json.dumps(dict(status="completed", episodes=rows,
                                                        plan=dict(plan, policy_mode=mode, training_seed=seed,
                                                                  checkpoint_sha256=f"{mode}:{seed}"))))
                        panel.setdefault((depth, mode), []).append(path)
            args = [panel[depth, mode] for depth in (16, 24) for mode in ARMS]
            self.assertEqual(depth_interaction(*args, 2)["joint"], dict(delta_pp=0., ci95_pp=[0., 0.]))
            with self.assertRaisesRegex(ValueError, "complete common bank"):
                depth_interaction(*args, 1024)

    def test_runtime_checks_every_exit_in_both_architectures(self):
        for mode in ARMS:
            for depth, layers in ((8, 32), (16, 128), (24, 352)):
                counters = k34_model.expected_counters("parents_attn24", depth)
                policy = SimpleNamespace(model=SimpleNamespace(mode=mode, exit_depth=depth, counters=counters))
                self.assertEqual(sum(counters["active"]), layers)
                self.assertEqual(MatchedPolicy.counter_problems(policy), [])
                counters["heads"] = [24] if depth != 24 else [16]
                self.assertTrue(MatchedPolicy.counter_problems(policy))

    def test_aa_rejects_changed_first_plan_on_the_same_start(self):
        episode = dict(seed=101, state_sha256="state", rgb_sha256="rgb", proprio_sha256="proprio",
                       first_plan_sha256="actions", success=0, first_success_step=None,
                       replans=50, termination="horizon")
        with TemporaryDirectory() as root:
            first, second = (Path(root) / f"{replica}.json" for replica in ("a", "b"))
            report = dict(status="completed", plan=dict(seeds=[101], depth=16, device="cuda:0", aa_run_id="first"),
                          episodes=[episode])
            first.write_text(json.dumps(report))
            report["plan"]["aa_run_id"] = "second"
            second.write_text(json.dumps(report))
            self.assertEqual(compare_aa(first, second)["count"], 1)
            episode["first_plan_sha256"] = "different"
            second.write_text(json.dumps(report))
            with self.assertRaises(ValueError):
                compare_aa(first, second)

    def test_audited_episodes_seed_the_larger_run_with_its_own_plan(self):
        episode = dict(seed=101, state_sha256="state", rgb_sha256="rgb", proprio_sha256="proprio",
                       first_plan_sha256="actions", success=0, first_success_step=None,
                       replans=50, termination="horizon")
        mode, depth = ARMS[0], 24
        with TemporaryDirectory() as root:
            root = Path(root)
            replicas = [root / f"{mode}_L{depth}_{suffix}.json" for suffix in ("a", "b")]
            for i, path in enumerate(replicas):
                path.write_text(json.dumps(dict(status="completed", episodes=[episode],
                                                 plan=dict(seeds=[101], device="cuda:0", aa_run_id=str(i)))))
            checked = compare_aa(*replicas)
            out = root / "full" / "rollout.json"
            rows = [episode, dict(episode, seed=102, state_sha256="other")]
            reuse_audit_prefix(root / "aa.json", checked, mode, depth, rows, SimpleNamespace(device="cuda:1"), out)
            self.assertFalse(out.exists())
            reuse_audit_prefix(root / "aa.json", checked, mode, depth, rows, SimpleNamespace(device="cuda:0"), out)
            seeded = json.loads(out.read_text())
            self.assertEqual(seeded["episodes"], [episode])
            self.assertEqual(seeded["status"], "incomplete")
            self.assertEqual(seeded["plan"], dict(seeds=[101, 102], device="cuda:0"))

    def test_all_far_subsets_and_both_shift_directions(self):
        patterns = distance_probe_patterns(far_subsets=True, after_expand=True)
        self.assertIn("query_shift7", patterns)
        self.assertEqual(sum(k.startswith("far_") for k in patterns), 16)
        self.assertEqual(patterns["far_15"][2], [4, 5, 6, 7, 0, 1, 2, 3])

    def test_joint_sr_resamples_starts_and_preserves_cross_seed_cancellation(self):
        result = paired_sr([[1, 0, 1], [0, 1, 0]], [[0, 1, 0], [1, 0, 1]], [0, 0, 1])
        self.assertEqual(result["joint"], dict(delta_pp=0., wins=3, losses=3, ci95_pp=[0., 0.]))

    def test_three_seed_panel_keeps_all_outcomes_on_the_same_start(self):
        result = paired_sr([[1, 0], [0, 1], [1, 1]], [[0, 1], [1, 0], [0, 0]], [0, 0])
        self.assertEqual(result["joint"]["ci95_pp"], [100 / 3, 100 / 3])
        self.assertEqual(len(result["per_seed"]), 3)

    def test_continuation_preserves_batch_prefix_and_restarts_lr_from_final_value(self):
        import numpy as np

        expected = np.random.default_rng(102).integers(31, size=(START, 4))
        np.testing.assert_array_equal(schedule(102, 31, 4)[:START], expected)
        peak, final = 2e-5, 2.000003e-6
        self.assertEqual(continuation_lr(0, peak, final), final)
        self.assertAlmostEqual(continuation_lr(WARM, peak, final), peak * .5, delta=1e-16)
        self.assertEqual(continuation_lr(END - START - 1, peak, final), final)

    def test_continuation_publication_rejects_mixed_launches_and_recovers_missing_manifest(self):
        start = dict(seed=101, warm_updates=500, accumulation=4, matched_readout=True, full=True,
                     source_revision="test", implementation_sha256={})
        shared = dict(seed=101, start_update=4500, start_manifest_sha256="baseline", training_code_sha256="v2")
        with TemporaryDirectory() as root:
            out = Path(root)
            step = out / "step_09000"
            step.mkdir()
            baseline = out / "base.json"
            base_arm = dict(initial_validation=[], final_validation=[], updates=[], batch_schedule_sha256="batches",
                            validation_windows=[0], dataset_sha256="data")
            write_json(baseline, dict(start, status="completed", updates=4500, **dict.fromkeys(ARMS, base_arm)))
            shared["start_manifest_sha256"] = sha256(baseline)
            records = []
            for mode in ARMS:
                weights = step / f"{mode}.pt"
                weights.write_bytes(mode.encode())
                records.append(dict(step=9000, policy_mode=mode, continuation=shared,
                                    batch_schedule_sha256="batches", validation_windows=[0], dataset_sha256="data",
                                    bar_weights_sha256="bar", readout_geometry_sha256="uniform", query_layers=352,
                                    weights_sha256=sha256(weights), validation={"valid": {"16": .2}}))
            tree = SimpleNamespace(out=out, arm=ARMS[0])
            flat = SimpleNamespace(out=out, arm=ARMS[1])
            publish(tree, start, 9000, records[0])
            with self.assertRaisesRegex(ValueError, "differs on continuation"):
                publish(flat, start, 9000, dict(records[1], continuation=dict(shared, training_code_sha256="other")))
            manifest = step / "pilot.json"
            self.assertFalse(manifest.exists())
            # Simulate both valid receipts written before the shared write was interrupted.
            write_json(step / f"{ARMS[1]}.json", records[1])
            publish(flat, start, 9000, None)
            self.assertEqual(json.loads(manifest.read_text())["continuation"], shared)
            with self.assertRaisesRegex(ValueError, "starting manifest"):
                matched_training([manifest])
            result = matched_training([baseline, manifest])["101"]["continuations"]["9000"]
            self.assertFalse(result["traces_available"])
            self.assertEqual(result["variants"]["tree"]["validation"]["9000"], records[0]["validation"])
            for arm in ARMS:
                write_json(out / f"{arm}_trace.json", dict(
                    config=shared, validation={"4500": {}, "9000": records[0]["validation"]},
                    updates=[dict(step=4502)]))
            with self.assertRaisesRegex(ValueError, "nonconsecutive"):
                matched_training([baseline, manifest], [out])

    def test_training_gain_compares_matched_rollouts_against_exact_parent_manifests(self):
        with TemporaryDirectory() as root:
            out = Path(root)
            paths = {}
            pilots = {}
            for seed in (101, 102):
                for update in (4500, 9000):
                    p = out / f"pilot_{seed}_{update}.json"
                    manifest = dict(seed=seed, updates=update, full=True, status="completed", matched_readout=True)
                    if update == 9000:
                        manifest["continuation"] = dict(start_manifest_sha256=sha256(pilots[4500][-1]))
                    for mode in ARMS:
                        manifest[mode] = dict(weights_sha256=f"{mode}:{seed}:{update}", batch_schedule_sha256=str(update))
                    write_json(p, manifest)
                    pilots.setdefault(update, []).append(p)
                    for mode in ARMS:
                        report = manifest[mode]
                        plan = dict(seeds=[800, 801], matched_readout=True, study_bank_sha256="bank",
                                    study_renderer={}, gpu="gpu", simulator_versions={}, horizon=400, execute=8,
                                    plan_horizon=20, temporal_ensemble=False, exit_depth=16, query_layers=128,
                                    readout_geometry_sha256="grid", policy_mode=mode, training_seed=seed,
                                    pilot_manifest_sha256=sha256(p), checkpoint_sha256=report["weights_sha256"],
                                    batch_schedule_sha256=report["batch_schedule_sha256"])
                        rows = [dict(seed=key, state_sha256=str(key), rgb_sha256="rgb", proprio_sha256="p",
                                     success=int(mode == ARMS[0] and update == 9000)) for key in plan["seeds"]]
                        arm = out / f"{mode}_{seed}_{update}.json"
                        write_json(arm, dict(status="completed", plan=plan, episodes=rows))
                        paths.setdefault((update, mode), []).append(arm)
            panels = [paths[step, mode] for step in (4500, 9000) for mode in ARMS]
            result = training_gain(*panels, pilots[4500], pilots[9000], 2)
            self.assertEqual(result["difference_in_gain"]["joint"],
                             dict(delta_pp=100., ci95_pp=[100., 100.], wins=4, losses=0, agreement=0.))
            with self.assertRaisesRegex(ValueError, "wrong training budget"):
                training_gain(*panels, pilots[4500], pilots[4500], 2)

    def test_stage_analysis_selects_only_paired_disagreements(self):
        bank = [dict(seed=i, state_sha256=str(i), rgb_sha256="rgb", proprio_sha256="proprio")
                for i in range(4)]
        with TemporaryDirectory() as root:
            paths = [Path(root) / f"{mode}.json" for mode in ARMS]
            for path, mode, outcomes in zip(paths, ARMS, ([0, 1, 0, 1], [0, 0, 1, 1]), strict=True):
                plan = dict(seeds=list(range(4)), policy_mode=mode, study_bank_sha256="bank",
                            pilot_manifest_sha256="pilot", exit_depth=16)
                write_json(path, dict(status="completed", plan=plan,
                                      episodes=[dict(row, success=outcome)
                                                for row, outcome in zip(bank, outcomes, strict=True)]))
            starts, labels, archive = phase_cases(paths, bank, "bank", "pilot", 16, 1)
            self.assertEqual(starts, bank[1:3])
            self.assertEqual(labels, {"1": "tree_win", "2": "progressive_flat_win"})
            self.assertEqual([row["success"] for row in archive[ARMS[0]]], [1, 0])

    def test_far_exchange_contrasts_preserve_demo_pairing_between_seeds(self):
        def report(seed, coefficients):
            arms = {f"far_{mask:02d}": dict(parent_order=far_exchange_order(mask),
                                          moved_parent_slots=2 * mask.bit_count())
                    for mask in range(16)}
            rows = []
            for demo, coefficient in enumerate(coefficients):
                observations = {}
                for label, arm in arms.items():
                    exchanges = arm["moved_parent_slots"] // 2
                    observations[label] = dict(prefix_mae_delta=exchanges + coefficient * exchanges**2,
                                               tail_mae_delta=exchanges)
                rows.append(dict(demo=demo, start=0, index=demo, arms=observations))
            return dict(training_seed=seed, model_mode=ARMS[0], dataset_sha256="data", sample_seed=14,
                        rows=rows, arms=arms)

        left, right = report(101, (0., 4.)), report(102, (4., 0.))
        _, contrasts = compare_far_two_seeds(left, right)
        excess = contrasts["full_minus_four_single_exchanges"]
        self.assertEqual(excess["prefix_mae_delta"]["ci95"], [24., 24.])
        self.assertEqual(excess["tail_mae_delta"]["ci95"], [0., 0.])
        quadratic = contrasts["quadratic_coefficient_per_exchange_squared"]["prefix_mae_delta"]
        self.assertAlmostEqual(quadratic["estimate"], 2.)
        adjacent = contrasts["adjacent_levels"]["prefix_mae_delta"]
        self.assertEqual([contrast["estimate"] for contrast in adjacent.values()], [3., 7., 11., 15.])

        # Both inputs still have matching labels and the right number of arms at each dose.
        for data in (left, right):
            data["arms"]["far_02"]["parent_order"] = data["arms"]["far_01"]["parent_order"]
        with self.assertRaisesRegex(ValueError, "distinct distant exchanges"):
            compare_far_two_seeds(left, right)

    def test_action_additivity_combines_signed_movements_before_taking_norm(self):
        plans = [[2., 2.], [0., 0.], [5., 5.], [1., 1.], [8., 8.], [8., 9.]]
        arms = {label: dict(predicted_movement=[[value] * 6 for value in plan])
                for label, plan in zip(ACTION_ARMS, plans, strict=True)}
        report = dict(action_additivity=dict(executed_steps=1), rows=[dict(demo=0, arms=arms)])
        result = action_additivity_by_demo(report)
        self.assertEqual(result["nonadditive_residual"]["prefix"].tolist(), [0.])
        self.assertEqual(result["nonadditive_residual"]["tail"].tolist(), [1.])

    def test_matched_slope_uses_common_windows_and_demo_weights(self):
        def data(mode, prefix, factor):
            arms = {f"{prefix}shift{i}": {"mean_circular_slot_distance": min(i, 8 - i)} for i in range(8)}
            rows = []
            for index, (demo, scale) in enumerate((("a", 1.), ("a", 1.), ("a", 1.), ("b", 3.))):
                observations = {}
                for label, record in arms.items():
                    distance = record["mean_circular_slot_distance"]
                    observations[label] = dict(prefix_mae_delta=distance * scale * factor, tail_mae_delta=0.,
                                               mean_distance_steps=distance, prefix_distance_steps=2 * distance)
                rows.append(dict(demo=demo, start=index, index=index, arms=observations))
            return dict(model_mode=mode, dataset_sha256="data", source_manifest_sha256="same_pair",
                        training_seed=101, matched_pair=True, sample_seed=14, rows=rows, arms=arms)

        tree = data(ARMS[0], "query_", 2.)
        flat = data(ARMS[1], "", 1.)
        self.assertEqual(analyze_report(tree)["contrasts"]["query_shift4_minus_shift1"]["prefix_mae_delta"]["estimate"],
                         12.)
        contrast = compare_matched(tree, flat)
        self.assertEqual(contrast["circular_slots"]["prefix_mae_delta"]["estimate"], 2.)
        self.assertEqual(contrast["prefix_distance_steps"]["prefix_mae_delta"]["estimate"], 1.)
        other_tree = dict(data(ARMS[0], "query_", 1.), training_seed=102)
        other_flat = dict(data(ARMS[1], "", 2.), training_seed=102)
        joint = compare_two_seeds([tree, flat, other_tree, other_flat])
        self.assertEqual(joint["circular_slots"]["prefix_mae_delta"]["ci95"], [0., 0.])
        flat["rows"][1]["start"] = 99
        with self.assertRaises(ValueError):
            compare_matched(tree, flat)
