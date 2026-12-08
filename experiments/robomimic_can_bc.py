#!/usr/bin/env python3
"""Train and evaluate a visual robomimic BC-RNN baseline on Can/PH."""

import argparse
import json
from pathlib import Path
import re

from robomimic_can_replay import CAMERAS, FULL, PROPRIO, REPORTS, sha256


def verify_dataset(dataset, manifest):
    try:
        report = json.loads(manifest.read_text(encoding="utf-8"))
        expected = report["dataset"]["sha256"]
        status = report["status"]
    except (OSError, ValueError, KeyError, TypeError) as exc:
        raise SystemExit(f"{manifest}: cannot read the full dataset manifest: {exc}") from exc
    if status != "completed" or not isinstance(expected, str) or not re.fullmatch(r"[0-9a-f]{64}", expected):
        raise SystemExit(f"{manifest}: expected a completed conversion with a SHA-256")
    try:
        actual = sha256(dataset)
    except OSError as exc:
        raise SystemExit(f"{dataset}: cannot read the full dataset: {exc}") from exc
    if actual != expected:
        raise SystemExit(f"{dataset}: SHA-256 does not match {manifest}")
    return actual


def training_config(args):
    from robomimic.config import config_factory

    config = config_factory("bc")
    with config.values_unlocked():
        config.train.data = str(args.dataset.resolve())
        config.train.output_dir = str(args.output.resolve())
        config.train.seed = args.seed
        config.train.num_data_workers = args.workers
        config.train.batch_size = args.batch_size
        config.train.num_epochs = 1 if args.smoke else 50
        config.train.seq_length = config.algo.rnn.horizon
        config.train.pad_seq_length = False
        config.train.hdf5_cache_mode = "low_dim"
        config.train.hdf5_load_next_obs = False
        config.train.hdf5_filter_key = "train"
        config.train.hdf5_validation_filter_key = "valid"

        config.algo.rnn.enabled = True
        config.observation.modalities.obs.low_dim = list(PROPRIO)
        config.observation.modalities.obs.rgb = [f"{camera}_image" for camera in CAMERAS]
        config.experiment.name = "can_bc_rnn_smoke" if args.smoke else "can_bc_rnn"
        config.experiment.logging.terminal_output_to_txt = False
        config.experiment.validate = True
        config.experiment.epoch_every_n_steps = 2 if args.smoke else 100
        config.experiment.validation_epoch_every_n_steps = 1 if args.smoke else 20
        config.experiment.render_video = False
        config.experiment.rollout.n = 1 if args.smoke else 20
        config.experiment.rollout.rate = 1 if args.smoke else 10
        config.experiment.rollout.horizon = 8 if args.smoke else 400
        config.experiment.save.every_n_epochs = config.experiment.rollout.rate
    config.lock()
    return config


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", type=Path, default=FULL)
    parser.add_argument("--manifest", type=Path, default=REPORTS / "full_dataset.json")
    parser.add_argument("--output", type=Path, default=FULL.parent / "bc_rnn")
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--batch-size", type=int, default=4)
    parser.add_argument("--workers", type=int, default=0)
    parser.add_argument("--seed", type=int, default=1)
    parser.add_argument("--smoke", action="store_true", help="Run two updates and one eight-step rollout")
    args = parser.parse_args()
    if args.batch_size < 1 or args.workers < 0:
        parser.error("--batch-size must be positive and --workers non-negative")

    import torch

    device = torch.device(args.device)
    if device.type != "cuda" or not torch.cuda.is_available():
        raise SystemExit("Use a CUDA device visible to the Can/PH virtual environment")
    torch.cuda.set_device(device)
    digest = verify_dataset(args.dataset, args.manifest)
    print(f"{args.dataset}: verified SHA-256 {digest}", flush=True)
    print(f"Device {torch.cuda.get_device_name(device)} ({device})", flush=True)

    from robomimic.scripts.train import train

    train(training_config(args), device)


if __name__ == "__main__":
    main()
