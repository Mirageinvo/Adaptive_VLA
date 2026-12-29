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


if __name__ == "__main__":
    unittest.main()
