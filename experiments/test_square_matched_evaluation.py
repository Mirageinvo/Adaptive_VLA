import json
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest

import k34_model
from square_progressive_flat_eval import ARMS, MatchedPolicy, compare_aa, reuse_audit_prefix
from square_libero_joint_sr import paired_sr
from square_temporal_distance_probe import distance_probe_patterns
from square_temporal_distance_statistics import analyze_report, compare_matched, compare_two_seeds


class MatchedSquareEvaluationTest(unittest.TestCase):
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
