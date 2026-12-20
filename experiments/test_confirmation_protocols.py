"""Regression tests for the Lift, Square and SmolVLA confirmation gates."""
from copy import deepcopy
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

import numpy as np

from robomimic_can_bar_eval import observation_fingerprint
from robomimic_can_replay import write_json
from robomimic_lift_rgb_audit import verify_audit_pair
from robomimic_measurements import policy_contract
from robomimic_square_split_confirm import freeze_bank, merge
from robomimic_start_frames import StartFrames, camera_drift
from robomimic_tasks import camera_keys, proprio_keys
from smolvla_prepare import digest
from smolvla_tree_replication import check_budgets, check_report


class ConfirmationProtocols(unittest.TestCase):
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
