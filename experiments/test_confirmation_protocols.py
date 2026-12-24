"""Regression tests for the Lift, Square and SmolVLA confirmation gates."""
from contextlib import nullcontext
from copy import deepcopy
import json
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import numpy as np
import torch

import robomimic_square_split_geometry as split_geometry
import robomimic_transport_anchor_replay as anchor_replay
from k34_k33_confirm import depth_comparisons, timing_result_path
from robomimic_can_bar_eval import observation_fingerprint
from robomimic_can_replay import sha256, write_json
from robomimic_lift_rgb_audit import verify_audit_pair
from robomimic_measurements import policy_contract
from robomimic_square_split_confirm import freeze_bank, merge
from robomimic_start_frames import StartFrames, camera_drift
from robomimic_tasks import camera_keys, proprio_keys
from smolvla_prepare import digest
from smolvla_tree_replication import check_budgets, check_report


class ConfirmationProtocols(unittest.TestCase):
    def test_transport_progress_tracks_first_events_on_live_buffer(self):
        group = SimpleNamespace(payload_pos=np.zeros(3), payload=object(),
                                trash_in_trash_bin=False, payload_in_target_bin=False)
        held = [True, False]
        sim = SimpleNamespace(transport=group, robots=[SimpleNamespace(gripper=arm) for arm in (0, 1)],
                              _check_grasp=lambda hand, target: held[hand])
        progress = anchor_replay.TransportProgress(sim)
        progress.step(1)
        group.payload_pos[0] = .01
        group.trash_in_trash_bin = True
        progress.step(2)
        held[:] = [False, True]
        group.payload_pos[0] = .025
        progress.step(3)
        group.payload_in_target_bin = True
        progress.step(4)
        self.assertEqual(progress.phases, dict(trash=2, payload=4, payload_grasp=1, payload_carry=3,
                                               payload_grasp_by_arm=[1, 3]))

    def test_transport_recorded_state_segments_measure_error_before_the_next_reset(self):
        class TransportEnv:
            def __init__(self, *, remembers_history=False):
                self.env = self
                self.sim = SimpleNamespace(get_state=lambda: np.array([self.position]))
                self.robots = [SimpleNamespace(gripper=0), SimpleNamespace(gripper=1)]
                self.transport = self
                self.position_buffer = np.zeros(3)
                self.remembers_history = remembers_history
                self.steps_after_resets = []

            @property
            def payload_pos(self):
                self.position_buffer[0] = self.position / 1000.
                return self.position_buffer

            payload_quat = np.array([0., 0., 0., 1.])
            payload = False

            @property
            def trash_in_trash_bin(self):
                return self.position >= 6

            @property
            def payload_in_target_bin(self):
                return self.position >= 34

            def _check_grasp(self, gripper, _payload):
                return gripper == 0 and self.position >= 4

            def reset_to(self, state):
                self.position = state["states"][0]
                self.steps_after_resets.append(0)

            def step(self, action):
                if self.remembers_history:
                    self.position += self.steps_after_resets[-1] / 8.
                self.position += action[0]
                self.steps_after_resets[-1] += 1
                return None, 0., False, {}

        raw = np.ones((41, 1))
        states = np.arange(len(raw), dtype=float)[:, None]
        with patch.object(anchor_replay, "environment", return_value=nullcontext(TransportEnv())):
            result = anchor_replay.analyze_demo({}, {}, states, raw, raw + .25, seed=101)
        self.assertEqual(result["phases"], dict(trash=6, payload=34, payload_grasp=4,
                                                payload_carry=24, payload_grasp_by_arm=[4, None]))
        segment = next(row for row in result["segments"] if (row["start"], row["end"]) == (32, 40))
        self.assertEqual(segment["raw"]["state_max_abs"], 0.)
        self.assertEqual(segment["decoded"]["state_max_abs"], 2.)
        self.assertEqual(segment["continuous_decoded"]["state_max_abs"], 10.)
        self.assertAlmostEqual(segment["decoded"]["payload_position_mm"], 2.)
        summary = anchor_replay.summarize([result])
        for period, observations in ((8, 5), (16, 2), (32, 1)):
            self.assertEqual(summary[period]["planned_endpoints"], observations)
            self.assertEqual(summary[period]["variants"]["decoded"]["state_max_abs"]["p50"], period / 4)

        states += states * (states - 1) / 16.
        states[1:] += .5
        stateful_env = TransportEnv(remembers_history=True)
        with patch.object(anchor_replay, "environment", return_value=nullcontext(stateful_env)):
            replayed = anchor_replay.analyze_demo({}, {}, states, raw, raw + .25, seed=101, replay_prefix=True)
        segment = next(row for row in replayed["segments"] if (row["start"], row["end"]) == (32, 40))
        self.assertEqual(replayed["original_vs_recorded"][40]["state_max_abs"], .5)
        self.assertEqual(segment["raw"]["state_max_abs"], 0.)
        self.assertEqual(segment["decoded"]["state_max_abs"], 2.)
        self.assertEqual(segment["continuous_decoded"]["state_max_abs"], 10.)
        self.assertEqual(stateful_env.steps_after_resets[-2:], [40, 40])
        self.assertEqual(replayed["raw_action_dtype"], "float64")
        self.assertEqual((segment["grasp_steps"], segment["carry_steps"]), (8, 8))
        self.assertEqual(replayed["endpoints_after_original_termination"], 0)
        summary = anchor_replay.summarize([replayed], replay_prefix=True)
        self.assertEqual(summary[16]["variants"]["decoded"]["state_max_abs"]["p50"], 4.)
        controls = summary[8]["by_phase"]["carry"]["variants"]["raw"]
        self.assertEqual(controls["exact_state_endpoints"], controls["endpoints"])
        self.assertGreater(controls["grasp_by_arm"]["robot0"]["reference_stable"], 0)
        self.assertEqual(controls["grasp_by_arm"]["robot1"]["reference_stable"], 0)
        self.assertEqual(controls["subtasks"]["payload"]["reference_completed"], controls["subtasks"]["payload"]["retained"])
        with self.assertRaisesRegex(ValueError, "original float64"):
            anchor_replay.analyze_demo({}, {}, states, raw.astype(np.float32), raw, seed=101, replay_prefix=True)

    def test_libero_depth_comparisons_keep_seed_outcomes_paired_in_the_bootstrap(self):
        labels = ["BAR", *[f"parents_attn24_s{seed}_d{depth}" for seed in (0, 1) for depth in (8, 16, 24)]]
        observed = np.array([[1, 0, 1, 0, 1, 0, 1], [1, 0, 0, 1, 1, 1, 0]])
        comparisons = depth_comparisons(labels, observed, observed)
        self.assertEqual(set(comparisons), {"L8-L16", "L8-L24", "L16-L24"})
        paired = comparisons["L16-L24"]
        self.assertEqual(paired["by_seed"]["0"]["wins"], 1)
        self.assertEqual(paired["by_seed"]["1"]["losses"], 1)
        self.assertEqual(paired["two_seed_mean"], dict(delta=0., ci95=[0., 0.], pooled_wins=2, pooled_losses=2))

    def test_square_fixed_ratio_reports_are_reused_after_a_negative_main_effect(self):
        scripts = Path(__file__).resolve().parent
        with TemporaryDirectory() as folder:
            root = Path(folder)
            (root / "experiments").symlink_to(scripts, target_is_directory=True)
            py = root / "data/robomimic/can_ph_v15/venv/bin/python"
            py.parent.mkdir(parents=True)
            py.symlink_to(sys.executable)
            pilot, confirm, out = (root / d for d in ("pilot", "confirm", "out"))
            for d, name in ((pilot, "paired_pilot"), (confirm, "paired")):
                (d / name).mkdir(parents=True)
                (d / name / "paired.csv").write_text('contrast,delta_pp,ci95_pp\nAdaptive vs baseline,-1,"[-2,0]"\n')
            write_json(pilot / "gate.json", dict(adaptive_second_seed_eligible=True))
            archive = pilot / "code/experiments/tree101_offline.json"
            write_json(archive, dict(train=[["demo_train", i] for i in range(96)],
                                     validation=[dict(demo="demo_val", step=i) for i in range(60)]))
            for mode in ("none", "adaptive"):
                write_json(out / f"dev_{mode}" / "fixed_ratio_mean.json", dict(status="completed"))
            seeds = list(range(68000, 68256))
            for seed in (101, 102):
                for mode in ("none", "adaptive"):
                    label = f"s{seed}_{mode}"
                    native = confirm / f"{label}.json"
                    geometry = out / label / "geometry_eval.json"
                    rows = [dict(seed=s, state_sha256=f"state{s}", rgb_sha256=f"rgb{s}",
                                 proprio_sha256=f"proprio{s}", success=True) for s in seeds]
                    plan = dict(seeds=seeds, horizon=400, exit_depth=24, execute=8, plan_horizon=20,
                                architecture="k34_parents_attn24_exits", policy_mode="parents_attn24",
                                checkpoint_sha256=f"weights_{label}", train_sha256=f"train_{label}")
                    write_json(native, dict(status="completed", plan=plan, episodes=rows))
                    write_json(geometry, dict(checkpoint_sha256=plan["checkpoint_sha256"],
                                              archive_sha256=sha256(archive),
                                              arm="tree101" if label == "s101_none" else label))
                    rows[0]["success"] = mode == "none"
                    intervened = dict(plan, temporal_geometry="fixed_ratio_mean", reference_report_sha256=sha256(native),
                                      geometry_report_sha256=sha256(geometry))
                    write_json(out / label / "fixed_ratio_mean.json", dict(status="completed", plan=intervened, episodes=rows))
            cmd = ["bash", str(scripts / "run_square_split_mechanism.sh"), str(pilot), str(confirm), str(out)]
            subprocess.run(cmd, cwd=root, check=True, capture_output=True, text=True, timeout=30)
            result_path = out / "paired_mechanism.json"
            result = json.loads(result_path.read_text())
            self.assertAlmostEqual(result["two_seed_mean"]["delta_pp"], 100 / 256)
            self.assertEqual(result["archive_sha256"], sha256(archive))
            self.assertEqual([r["arm"] for r in result["policies"]], ["s101_none", "s101_adaptive", "s102_none", "s102_adaptive"])
            self.assertIn("| Adaptive, seed 102 | 256/256 (100.00%) | 255/256 (99.61%) | +0.39 |",
                          (out / "results.md").read_text())
            geometry = out / "s102_adaptive/geometry_eval.json"
            fixed = geometry.with_name("fixed_ratio_mean.json")
            original_geometry = json.loads(geometry.read_text())
            for field, expected in (("archive_sha256", "different observation archive"), ("arm", "different policy")):
                with self.subTest(field=field):
                    write_json(geometry, dict(original_geometry, **{field: "different"}))
                    replay = json.loads(fixed.read_text())
                    replay["plan"]["geometry_report_sha256"] = sha256(geometry)
                    write_json(fixed, replay)
                    rejected = subprocess.run(cmd, cwd=root, capture_output=True, text=True, timeout=30)
                    self.assertNotEqual(rejected.returncode, 0)
                    self.assertIn(expected, rejected.stderr)
                    self.assertEqual(json.loads(result_path.read_text()), result)

    def test_libero_exclusive_repeat_uses_a_new_result_path(self):
        root = Path("confirm")
        self.assertEqual(timing_result_path(root, 0, False), root / "latency.json")
        self.assertEqual(timing_result_path(root, 1, False), root / "latency_seed1.json")
        self.assertEqual(timing_result_path(root, 0, True), root / "latency_seed0_exclusive.json")
        self.assertEqual(timing_result_path(root, 1, True), root / "latency_seed1_exclusive.json")
        self.assertEqual(timing_result_path(root, 0, False, shared_gpu=True), root / "latency_seed0_shared.json")

    def test_square_resumes_partial_rollout_with_original_geometry_bytes(self):
        with TemporaryDirectory() as folder:
            root = Path(folder)
            archive, dataset, geometry = (root / name for name in ("archive.json", "data.hdf5", "geometry_eval.json"))
            dataset.write_bytes(b"dataset")
            parent = dict(task="square", dataset_sha256=sha256(dataset))
            write_json(archive, dict(dataset_sha256=parent["dataset_sha256"], train=[None] * 96, validation=[None] * 60))
            first_level = [.3, .4, .5, .6]
            write_json(geometry, dict(arm="tree101", archive_sha256=sha256(archive), checkpoint_sha256="weights",
                                      mean_fractions=[first_level, [.7] * 8]))
            original, geometry_sha = geometry.read_bytes(), sha256(geometry)
            rollout = root / "fixed_ratio_mean.json"
            write_json(rollout, dict(status="incomplete", episodes=[dict(seed=68000)],
                                     plan=dict(checkpoint_sha256="weights", geometry_report_sha256=geometry_sha,
                                               temporal_geometry="fixed_ratio_mean")))
            policy = SimpleNamespace(model=SimpleNamespace(hierarchical=True, T={}), rollout_metadata=lambda: {})
            argv = ["geometry", "--run", str(root), "--out", str(root), "--archive", str(archive),
                    "--dataset", str(dataset), "--count", "256", "--arm", "s102_adaptive",
                    "--rollout-modes", "fixed_ratio_mean"]

            def resume(loaded, _parent, _snapshot, _bank, out):
                self.assertEqual(out, rollout)
                self.assertEqual(loaded.rollout_metadata()["geometry_report_sha256"], geometry_sha)
                self.assertEqual(json.loads(out.read_text())["episodes"], [dict(seed=68000)])
                _, cuts = loaded.model.T["split"](torch.tensor([[[0., 1.]] * 4]), None, None)
                torch.testing.assert_close(cuts, torch.tensor([first_level]))

            with (patch.object(sys, "argv", argv),
                  patch.object(split_geometry, "load_trained", return_value=(policy, parent, dict(weights_sha256="weights"))),
                  patch.object(split_geometry, "measure_geometry") as measure,
                  patch.object(split_geometry, "rollout_bank"),
                  patch.object(split_geometry, "replay", side_effect=resume) as replay):
                split_geometry.main()
                self.assertEqual(geometry.read_bytes(), original)
                geometry.write_bytes(original + b"\n")
                with self.assertRaisesRegex(ValueError, "rollout plan does not match the saved geometry"):
                    split_geometry.main()
                measure.assert_not_called()
                replay.assert_called_once()

    def test_lift_render_preflight_and_rollout_use_rgb_channels(self):
        cameras, proprio = camera_keys("lift"), proprio_keys("lift")
        reference = np.zeros((8, 8, 3), dtype=np.uint8)
        initial = {**{key: reference for key in cameras}, **{key: np.zeros(1) for key in proprio}}
        fingerprint = observation_fingerprint(initial, cameras, proprio)
        for changed in (64, 66):
            raw = reference.copy()
            raw.reshape(-1)[:changed] = 1
            drift = camera_drift(raw, reference)
            self.assertEqual(drift["changed_channels"], changed)
            self.assertLess(drift["changed_pixels"] * 64, 64)
            rows = [dict(seed=seed, state_sha256=f"state{seed}", repeat_state_sha256=f"state{seed}",
                         **fingerprint, cameras={k: dict(reset=drift, rerender=drift, forward=drift,
                                                         other_process=drift) for k in cameras})
                    for seed in range(64000, 64256)]
            audit = {"episodes": rows}
            with TemporaryDirectory() as folder, self.subTest(changed=changed):
                root = Path(folder)
                write_json(root / "audit.json", audit)
                np.savez(root / "frames.npz", **{f"64000_{k}": reference for k in cameras})
                frames = StartFrames(root)
                observation = dict(initial, **{cameras[0]: raw})
                args = (64000, observation, "state64000", cameras, proprio, observation_fingerprint)
                if changed == 66:
                    with self.assertRaisesRegex(ValueError, "66 channels"):
                        verify_audit_pair(audit, audit)
                    with self.assertRaisesRegex(ValueError, "66 channels"):
                        frames.match(*args)
                else:
                    verify_audit_pair(audit, audit)
                    matched, audit_row = frames.match(*args)
                    np.testing.assert_array_equal(matched[cameras[0]], reference)
                    self.assertEqual(audit_row["cameras"][cameras[0]]["changed_channels"], changed)

    def test_square_merge_rejects_uniformly_wrong_policy_contract(self):
        plan = dict(checkpoint_sha256="weights", train_sha256="train", exit_depth=24,
                    architecture="k34_parents_attn24_exits", policy_mode="parents_attn24",
                    horizon=400, plan_horizon=20, execute=8, temporal_ensemble=False,
                    simulator_versions={"mujoco": "3.2.3"})
        entry = dict(weights_sha256="weights", train_sha256="train", policy=policy_contract(plan),
                     episode_horizon=400, task="square")
        frozen = dict(seeds=[68000, 68001], excluded_states=[], simulator_versions=plan["simulator_versions"])
        changes = (dict(execute=4), dict(horizon=600), dict(plan_horizon=24), dict(temporal_ensemble=True),
                   dict(architecture="k34_flat_attn24_exits"), dict(policy_mode="flat_attn24"),
                   dict(simulator_versions={"mujoco": "3.2.0"}), {})
        with TemporaryDirectory() as folder:
            root = Path(folder)
            paths = [root / f"{i}.json" for i in range(2)]
            out = root / "merged.json"
            for change in changes:
                with self.subTest(change=change):
                    for i, path in enumerate(paths):
                        seed = frozen["seeds"][i]
                        write_json(path, dict(status="completed", plan=dict(plan, seeds=[seed], **change),
                                              episodes=[dict(seed=seed, state_sha256=str(seed), rgb_sha256="rgb",
                                                             proprio_sha256="proprio", success=True)]))
                    if change:
                        with self.assertRaisesRegex(ValueError, "frozen"):
                            merge(paths, out, entry, frozen)
                        self.assertFalse(out.exists())
                    else:
                        self.assertEqual(len(merge(paths, out, entry, frozen)), 2)

    def test_square_historical_banks_pin_hashes_and_block_overlap(self):
        with TemporaryDirectory() as folder:
            reports = {}
            for name, start, count in (("fresh32", 54100, 32), ("fresh64", 54200, 64),
                                       ("fresh256", 55000, 256), ("dev96", 54000, 96)):
                path = Path(folder) / f"{name}.json"
                seeds = list(range(start, start + count))
                write_json(path, dict(status="completed", plan=dict(seeds=seeds),
                                      episodes=[dict(seed=s, state_sha256=f"state{s}", success=False) for s in seeds]))
                reports[name] = path, start, count
            frozen = freeze_bank([68000], reports)
            self.assertEqual(set(frozen["exclusions"]), set(reports))
            self.assertEqual(len(frozen["excluded_states"]), 448)
            for _, start, _ in reports.values():
                with self.assertRaisesRegex(ValueError, "overlaps"):
                    freeze_bank([start], reports)
            path, start, count = reports["dev96"]
            with self.assertRaisesRegex(ValueError, "entire historical dev96"):
                freeze_bank([68000], {"dev96": (path, start, count + 1)})

    def test_smolvla_rejects_substituted_fm_control(self):
        scene = dict(task_id=0, init_id=1, raw_init_sha256="raw", env_seed=1)
        bank = dict(confirm=[scene])
        row = dict(scene, state_sha256="state", proprio_sha256="proprio", rgb_sha256=["rgb"], success=True)
        policy = dict(H=50, R=10, seed=101, sources="src", bank=digest(bank), architecture="fm", steps=10,
                      depth=16, weights="original", adaptation={"step": 4000})
        selection = dict(environment={}, policies=[policy], dev_states=[])
        plan = dict(policy=policy, environment={}, selection=digest(selection), split="confirm", smoke=False,
                    reference_report_sha256="anchor")
        report = dict(status="completed", target=1, plan=plan, episodes=[row])
        self.assertEqual(check_report("fm10", report, selection, bank, report, "anchor"), policy)
        for edit in (dict(weights="other"), dict(steps=1), dict(adaptation={"step": 30000})):
            with self.subTest(edit=edit), self.assertRaisesRegex(ValueError, "frozen policy"):
                modified = dict(report, plan=dict(plan, policy=dict(policy, **edit)))
                check_report("fm10", modified, selection, bank, report, "anchor")

    def test_smolvla_rejects_different_batches_and_joint_checkpoints(self):
        def joint(seed, depth):
            recipe = dict(seed=seed, steps=30000, warm=0, micro=2, overfit=False, schedule="schedule",
                          applied="schedule", precision="fp32", split="split", sources="src", recipe={},
                          continuation=dict(step=4000, batches="prefix", weights="parent"))
            return dict(depth=depth, weights=f"weights{seed}", adaptation=recipe)

        signatures = {f"joint{seed}_{depth}": joint(seed, depth) for seed, depths in ((101, (6, 16)),
                      (102, (6, 10, 16))) for depth in depths}
        root = deepcopy(signatures["joint102_6"])
        root.update(weights="root")
        root["adaptation"]["continuation"]["weights"] = "root_parent"
        signatures.update(root102_6=root, fm1_30k=dict(weights="fm", steps=1), fm10_30k=dict(weights="fm", steps=10))
        check_budgets(signatures)
        for label, key, value, match in (("joint102_10", "weights", "other", "different checkpoints"),
                                         ("root102_6", "schedule", "other", "batch schedules"),
                                         ("root102_6", "applied", "other", "batch schedules"),
                                         ("root102_6", "batches", "other", "batch schedules"),
                                         ("fm1_30k", "weights", "other", "same checkpoint")):
            with self.subTest(label=label, key=key), self.assertRaisesRegex(ValueError, match):
                modified = deepcopy(signatures)
                arm = modified[label]
                if key == "batches":
                    arm = arm["adaptation"]["continuation"]
                elif key in ("schedule", "applied"):
                    arm = arm["adaptation"]
                arm[key] = value
                check_budgets(modified)
