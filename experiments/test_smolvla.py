"""CPU-only checks. No LeRobot install, GPU, simulation assets or network required."""
import tempfile
from pathlib import Path
from types import SimpleNamespace
import unittest

import numpy as np
import torch
from torch import nn

import k21_tree
import k26_model
import k34_model
from robomimic_square_diversity import capture_live, diversity
from robomimic_square_factorial import estimates
from robomimic_square_tree_exits import (ExitPolicy, check_initial_outputs, compatible_sources, source_hashes,
                                         PRE_FLAT_SHA256, PRE_TASK_REGISTRY_TREE_SHA256)
from smolvla_analyze import analyze, contrast, checked
from smolvla_eval import compatible_env, match_start_frames, save_start_frame
from smolvla_inputs import canonical_state, camera_distances
from smolvla_prepare import array_hash, sha
from smolvla_train import validation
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

    def test_square(self):
        old = source_hashes()
        old["robomimic_square_tree_exits.py"] = PRE_FLAT_SHA256
        old["robomimic_square_tree.py"] = PRE_TASK_REGISTRY_TREE_SHA256
        self.assertTrue(compatible_sources(old))
        old["k34_model.py"] = "wrong"
        self.assertFalse(compatible_sources(old))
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


if __name__ == "__main__":
    torch.set_num_threads(2)
    unittest.main()
