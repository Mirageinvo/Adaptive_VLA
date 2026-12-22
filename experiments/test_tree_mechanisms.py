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
