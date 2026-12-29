from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import numpy as np
import torch

import k34_train
import square_continue_matched as continuation
from robomimic_can_replay import sha256
from smolvla_prepare import read


class SquareContinuationTest(unittest.TestCase):
    def test_long_cycle_keeps_the_original_batch_prefix_and_has_its_own_lr(self):
        short = continuation.schedule(101, 23, 4)
        long = continuation.schedule(101, 23, 4, end=continuation.LONG_END)
        np.testing.assert_array_equal(long[:continuation.END], short)
        opt = SimpleNamespace(param_groups=[dict(name=key, base=value) for key, value in k34_train.LR.items()])
        floors = {key: lr * .1 for key, lr in k34_train.LR.items()}
        for n, expected in ((9000, floors), (9001, continuation.LONG_FLOORS),
                            (9201, {key: lr * .5 for key, lr in k34_train.LR.items()}),
                            (18000, continuation.LONG_FLOORS)):
            self.assertEqual(continuation.set_learning_rates(opt, n, floors), expected)

    def test_pending_resume_contains_weights_and_history_before_publication(self):
        arm, step = continuation.ARMS[0], 9000
        with TemporaryDirectory() as folder:
            args = SimpleNamespace(out=Path(folder) / "seed_101", arm=arm)
            args.out.mkdir()
            resume = args.out / f"{arm}_resume.pt"
            model = torch.nn.Linear(1, 1)
            opt = torch.optim.AdamW(model.parameters())
            scaler = torch.amp.GradScaler("cuda", enabled=False)
            cfg = dict(start_manifest_sha256="4500")
            validation = {"valid": {"16": .5}}
            trace = dict(config=cfg, validation={"4500": {}, str(step): validation},
                         updates=[{"step": n} for n in range(4501, step + 1)])
            batches = continuation.schedule(101, 30, 4)
            source = dict(dataset_sha256="data", bar_weights_sha256="bar", readout_geometry_sha256="uniform",
                          query_layers=352, validation_windows=[1], joint_exit_parity=True)
            record = dict(source, policy_mode=arm, step=step, continuation=cfg,
                          batch_schedule_sha256=continuation.schedule_hash(batches), validation=validation)
            with patch("torch.cuda.get_rng_state", return_value=torch.tensor([1], dtype=torch.uint8)):
                continuation.persist_checkpoint(args, model, opt, scaler, torch.device("cpu"),
                                                resume, step, record, trace, ["a", "b", "c"])
            saved = continuation.checkpoint_path(args, step)
            self.assertTrue(saved.is_file())
            self.assertFalse(saved.with_suffix(".json").exists())
            self.assertTrue((resume.parent / "step_09000" / resume.name).samefile(resume))
            state = continuation.load_resume(args, resume, {"9000": cfg}, source, batches)
            self.assertEqual(state["record"]["weights_sha256"], sha256(saved))
            recovered = continuation.recover_trace({"config": cfg}, state, {"9000": cfg}, args)
            self.assertEqual(recovered["updates"][-1]["step"], step)

            policy = SimpleNamespace(device=torch.device("cpu"))
            with patch("torch.random.fork_rng"), patch.object(continuation, "publish") as publish:
                with patch.object(continuation, "prediction_hashes", return_value=["wrong"]):
                    with self.assertRaisesRegex(RuntimeError, "Reload changed predictions"):
                        continuation.verify_and_publish(args, {}, state, policy, None, [1])
                publish.assert_not_called()
                with patch.object(continuation, "prediction_hashes", return_value=["a", "b", "c"]):
                    continuation.verify_and_publish(args, {}, state, policy, None, [1])
                self.assertTrue(publish.call_args.args[-1]["reload_parity"])

    def test_legacy_protocol_only_accepts_known_runner_and_exact_semantics(self):
        sha = sha256(Path(continuation.__file__))
        short = dict(start_manifest_sha256="source", training_code_sha256=sha, accumulation=4)
        legacy = dict(short, training_code_sha256=continuation.LEGACY_CODE_SHA256)
        options = dict(legacy_codes=continuation.legacy_codes(SimpleNamespace()))
        self.assertTrue(continuation.compatible_contracts(short, legacy, **options))
        self.assertFalse(continuation.compatible_contracts(short, dict(legacy, accumulation=2), **options))
        self.assertFalse(continuation.compatible_contracts(short, dict(legacy, training_code_sha256="other"),
                                                           **options))

    def test_recovery_recreates_optimizer_directory_and_keeps_two_generations(self):
        with TemporaryDirectory() as folder:
            args = SimpleNamespace(out=Path(folder) / "weights", arm=continuation.ARMS[0])
            resume = Path(folder) / "optimizer" / f"{args.arm}_resume.pt"
            model = torch.nn.Linear(1, 1)
            optimizer = torch.optim.AdamW(model.parameters())
            scaler = torch.amp.GradScaler("cuda", enabled=False)
            args.out.mkdir()

            def save(step):
                continuation.persist_checkpoint(args, model, optimizer, scaler, torch.device("cpu"),
                                                resume, step, {"continuation": {}}, {}, [])

            with patch("torch.cuda.get_rng_state", return_value=torch.tensor([1], dtype=torch.uint8)):
                for step in (9000, 10000, 11000, 12000):
                    save(step)
                last_hash = sha256(resume)
                with patch.object(continuation, "disk_usage", return_value=SimpleNamespace(free=0)):
                    with self.assertRaisesRegex(OSError, "Checkpoint needs"):
                        save(13000)

            self.assertEqual(sha256(resume), last_hash)
            self.assertEqual(torch.load(resume, weights_only=True)["step"], 12000)
            self.assertFalse(continuation.checkpoint_path(args, 13000).exists())
            self.assertFalse(continuation.checkpoint_path(args, 10000).exists())
            self.assertFalse((resume.parent / "recovery_10000" / resume.name).exists())
            for step in (9000, 11000, 12000):
                directory = "step" if step == 9000 else "recovery"
                self.assertTrue((resume.parent / f"{directory}_{step:05d}" / resume.name).is_file())
                self.assertTrue(continuation.checkpoint_path(args, step).is_file())

    def test_historical_and_recovery_snapshots_reproduce_the_next_update(self):
        device = torch.device("cpu")
        cuda_rng = torch.tensor([9], dtype=torch.uint8)
        source = dict(dataset_sha256="data", bar_weights_sha256="bar", readout_geometry_sha256="uniform",
                      query_layers=352, validation_windows=[6], joint_exit_parity=True)
        batches = continuation.schedule(101, 23, 4, end=continuation.LONG_END)
        current = sha256(Path(continuation.__file__))
        configs = {str(end): dict(end_update=end, training_code_sha256=current)
                   for end in (continuation.END, continuation.LONG_END)}

        def update(model, optimizer, number):
            samples = torch.tensor(batches[number - 1], dtype=torch.float32).reshape(-1, 1) / 23
            optimizer.zero_grad()
            loss = (model(samples) - torch.rand_like(samples)).square().mean()
            loss.backward()
            optimizer.step()
            return loss.detach()

        for step, archived, new_format in ((9000, continuation.LEGACY_CODE_SHA256, False),
                                           (13500, continuation.F68FC15_CODE_SHA256, False),
                                           (14000, current, True)):
            with self.subTest(step=step), TemporaryDirectory() as folder, torch.random.fork_rng():
                args = SimpleNamespace(out=Path(folder) / "weights", arm=continuation.ARMS[0])
                args.out.mkdir()
                resume = Path(folder) / "optimizer" / f"{args.arm}_resume.pt"
                torch.manual_seed(101)
                model = torch.nn.Linear(1, 1)
                optimizer = torch.optim.AdamW(model.parameters(), lr=.02)
                scaler = torch.amp.GradScaler("cuda", enabled=False)
                update(model, optimizer, step)
                end = str(9000 if step == 9000 else 18000)
                config = dict(configs[end], training_code_sha256=archived)
                history = {"9000": dict(configs["9000"], training_code_sha256=continuation.LEGACY_CODE_SHA256)}
                history[end] = config
                record = dict(source, policy_mode=args.arm, step=step, continuation=config,
                              validation={"valid": {"16": .125}},
                              batch_schedule_sha256=continuation.schedule_hash(batches[:step]))
                trace = dict(config=config, stage_contracts=history,
                             validation={str(step): record["validation"]},
                             updates=[{"step": n} for n in range(4501, step + 1)])
                path = continuation.checkpoint_path(args, step)
                if new_format:
                    with patch("torch.cuda.get_rng_state", return_value=cuda_rng):
                        continuation.persist_checkpoint(args, model, optimizer, scaler, device, resume, step,
                                                        record, trace, ["a", "b", "c"])
                else:
                    path.parent.mkdir()
                    resume.parent.mkdir()
                    torch.save(model.state_dict(), path)
                    record.update(weights_sha256=sha256(path), reload_parity=True)
                    torch.save(dict(step=step, config=config, record=record, optimizer=optimizer.state_dict(),
                                    scaler=scaler.state_dict(), rng_cpu=torch.get_rng_state(), rng_cuda=cuda_rng,
                                    trace=trace), resume)

                loss = update(model, optimizer, step + 1)
                restored = torch.nn.Linear(1, 1)
                restored_optimizer = torch.optim.AdamW(restored.parameters(), lr=.02)
                restored_scaler = torch.amp.GradScaler("cuda", enabled=False)
                state = continuation.load_resume(args, resume, configs, source, batches)
                self.assertEqual(continuation.recover_trace({}, state, configs, args)["updates"][-1]["step"], step)
                restored.load_state_dict(torch.load(path, weights_only=True))
                with patch("torch.cuda.set_rng_state") as set_cuda_rng:
                    continuation.restore_runtime(state, restored_optimizer, restored_scaler, device)
                torch.testing.assert_close(set_cuda_rng.call_args.args[0], cuda_rng, atol=0, rtol=0)
                torch.testing.assert_close(update(restored, restored_optimizer, step + 1), loss, atol=0, rtol=0)
                torch.testing.assert_close(restored.state_dict(), model.state_dict(), atol=0, rtol=0)
                torch.testing.assert_close(restored_optimizer.state_dict(), optimizer.state_dict(), atol=0, rtol=0)

    def test_publish_pair_preserves_both_allowed_runner_versions(self):
        manifest = dict(seed=101, warm_updates=500, accumulation=4, matched_readout=True, full=True,
                        source_revision="baseline", implementation_sha256={})
        config = dict(seed=101, device_name="NVIDIA A100 80GB PCIe", dtype="torch.float16",
                      start_manifest_sha256="baseline")
        with TemporaryDirectory() as folder:
            out = Path(folder)
            milestone = out / "step_09000"
            milestone.mkdir()
            modes = zip(continuation.ARMS, (continuation.LEGACY_CODE_SHA256, continuation.F68FC15_CODE_SHA256),
                        strict=True)
            for arm, code in modes:
                weights = milestone / f"{arm}.pt"
                weights.write_bytes(arm.encode())
                args = SimpleNamespace(out=out, arm=arm)
                record = dict(step=9000, policy_mode=arm, weights_sha256=sha256(weights),
                              continuation=dict(config, training_code_sha256=code), query_layers=352,
                              batch_schedule_sha256="batch", validation_windows=[6], dataset_sha256="data",
                              bar_weights_sha256="bar", readout_geometry_sha256="uniform")
                continuation.publish(args, manifest, 9000, record)
            paired = read(milestone / "pilot.json")
            self.assertEqual(paired["status"], "completed")
            self.assertEqual(paired["continuation_code_sha256_by_arm"], dict(zip(
                continuation.ARMS, (continuation.LEGACY_CODE_SHA256, continuation.F68FC15_CODE_SHA256), strict=True)))
            with patch.object(continuation, "legacy_codes", return_value=(continuation.LEGACY_CODE_SHA256,)):
                with self.assertRaisesRegex(ValueError, "differs on continuation"):
                    continuation.publish(args, manifest, 9000, None)


if __name__ == "__main__":
    unittest.main()
