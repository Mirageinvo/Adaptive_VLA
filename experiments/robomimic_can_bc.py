#!/usr/bin/env python3
"""Train a visual robomimic BC-RNN baseline on Can/PH or Square/PH."""

import argparse
import json
from pathlib import Path
import re

from robomimic_can_replay import (
    CAMERAS, FULL, PROPRIO, REPORTS, SQUARE_REPORTS, SQUARE_ROOT, TASK_ENVS,
    as_text, lock_output, sha256, source_metadata, write_json,
)


RGB_KEYS = tuple(f"{camera}_image" for camera in CAMERAS)
RGB_SIZE = 84
RESIZE = "pillow_box"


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


def resize_rgb(frame):
    import numpy as np
    from PIL import Image

    if frame.ndim != 3 or frame.shape[-1] != 3 or frame.dtype != np.uint8:
        raise ValueError(f"Expected raw uint8 RGB, got {frame.shape} {frame.dtype}")
    return np.asarray(Image.fromarray(frame).resize((RGB_SIZE, RGB_SIZE), Image.Resampling.BOX))


def visual_dataset(source, digest):
    import h5py
    import numpy as np
    from PIL import __version__ as pillow_version

    path = source.with_name(f"{source.stem}_rgb{RGB_SIZE}.hdf5")
    manifest = path.with_suffix(".json")
    identity = dict(source_sha256=digest, image_size=RGB_SIZE, resize=RESIZE, pillow=pillow_version)
    with lock_output(path):
        if path.exists() and manifest.exists():
            report = json.loads(manifest.read_text(encoding="utf-8"))
            if report.get("input") != identity:
                raise SystemExit(f"{path}: RGB manifest was made from a different source or resize recipe")
            if report.get("status") != "incomplete":
                output_sha = verify_dataset(path, manifest)
                with h5py.File(path, "r") as f:
                    existing = json.loads(as_text(f.attrs.get("bc_rgb_conversion", "null")))
                if existing != identity:
                    raise SystemExit(f"{path}: RGB dataset was made from a different source or resize recipe")
                return path, output_sha

        dataset = dict(path=str(path.resolve()))
        write_json(manifest, dict(status="incomplete", input=identity, dataset=dataset))
        tmp = path.with_suffix(".hdf5.tmp")
        print(f"Building {path} with both cameras at {RGB_SIZE} x {RGB_SIZE}", flush=True)
        with h5py.File(source, "r") as original, h5py.File(tmp, "w") as reduced:
            reduced.attrs.update(original.attrs)
            reduced.attrs["bc_rgb_conversion"] = json.dumps(identity, sort_keys=True)
            for key in original:
                if key != "data":
                    original.copy(key, reduced)
            data = reduced.create_group("data")
            data.attrs.update(original["data"].attrs)
            for name, episode in original["data"].items():
                demo = data.create_group(name)
                demo.attrs.update(episode.attrs)
                for key in episode:
                    if key != "obs":
                        episode.copy(key, demo)
                obs = demo.create_group("obs")
                obs.attrs.update(episode["obs"].attrs)
                for key, series in episode["obs"].items():
                    if key in RGB_KEYS:
                        frames = np.stack([resize_rgb(frame) for frame in series])
                        out = obs.create_dataset(key, data=frames, chunks=(1, *frames.shape[1:]),
                                                 compression="gzip", compression_opts=1)
                        out.attrs.update(series.attrs)
                    else:
                        episode["obs"].copy(key, obs)
        output_sha = sha256(tmp)
        tmp.replace(path)
        write_json(manifest, dict(status="completed", input=identity, dataset=dict(dataset, sha256=output_sha)))
    return path, output_sha


def training_config(args, dataset):
    from robomimic.config import config_factory

    config = config_factory("bc")
    gmm = args.preset == "visual-gmm"
    if gmm:
        from robomimic.scripts.generate_paper_configs import (
            modify_bc_rnn_config_for_dataset, modify_config_for_default_image_exp,
        )

        modify_config_for_default_image_exp(config)
        modify_bc_rnn_config_for_dataset(config, task_name=args.task, dataset_type="ph", hdf5_type="image")
    with config.values_unlocked():
        config.train.data = str(dataset.resolve())
        config.train.output_dir = str(args.output.resolve())
        config.train.seed = args.seed
        if args.workers is not None or not gmm:
            config.train.num_data_workers = args.workers if args.workers is not None else 0
        if args.batch_size is not None or not gmm:
            config.train.batch_size = args.batch_size if args.batch_size is not None else 4
        config.train.seq_length = config.algo.rnn.horizon
        if not gmm:
            config.train.pad_seq_length = False
        config.train.hdf5_cache_mode = "low_dim"
        config.train.hdf5_load_next_obs = False
        config.train.hdf5_filter_key = "train"
        config.train.hdf5_validation_filter_key = "valid"

        config.algo.rnn.enabled = True
        config.observation.modalities.obs.low_dim = list(PROPRIO)
        config.observation.modalities.obs.rgb = list(RGB_KEYS)
        config.experiment.name = f"{args.task}_bc_rnn" + ("_gmm" if gmm else "")
        if args.smoke:
            config.experiment.name += "_smoke"
        config.experiment.logging.terminal_output_to_txt = False
        config.experiment.validate = True
        config.experiment.render_video = False
        if gmm:
            # The fixed-bank evaluator resizes simulator frames before applying the checkpoint's crop.
            config.experiment.rollout.enabled = False
            if args.smoke:
                config.train.num_epochs = 1
                config.experiment.epoch_every_n_steps = 20
                config.experiment.validation_epoch_every_n_steps = 2
                config.experiment.save.every_n_epochs = 1
            elif args.epochs is not None:
                config.train.num_epochs = args.epochs
                config.experiment.save.epochs = sorted({*config.experiment.save.epochs, args.epochs})
        else:
            config.train.num_epochs = 1 if args.smoke else 50
            config.experiment.epoch_every_n_steps = 2 if args.smoke else 100
            config.experiment.validation_epoch_every_n_steps = 1 if args.smoke else 20
            config.experiment.rollout.n = 1 if args.smoke else 20
            config.experiment.rollout.rate = 1 if args.smoke else 10
            config.experiment.rollout.horizon = 8 if args.smoke else 400
            config.experiment.save.every_n_epochs = config.experiment.rollout.rate
    config.lock()
    return config


def continuation_config(args, env_meta, source_sha, dataset, dataset_sha):
    import torch
    from robomimic.config import config_factory

    previous_path = args.init_from_run / f"{args.task}_bc_rnn_gmm.json"
    previous = json.loads(previous_path.read_text(encoding="utf-8"))
    if (previous["status"] != "completed" or previous.get("task", args.task) != args.task
            or previous["source_sha256"] != source_sha or previous["dataset_sha256"] != dataset_sha):
        raise SystemExit(f"{previous_path}: expected a completed BC run on the identical dataset")
    initial = previous["updates"]
    dev_path = args.init_from_run / f"dev32_step_{initial}.json"
    dev = json.loads(dev_path.read_text(encoding="utf-8"))
    checkpoint = Path(dev["plan"]["checkpoint"])
    if (dev["status"] != "completed" or len(dev["episodes"]) != 32 or dev["plan"]["horizon"] != 400
            or dev["env_metadata"] != env_meta
            or not checkpoint.resolve().is_relative_to(args.init_from_run.resolve())
            or checkpoint.name != f"model_epoch_{previous['epochs']}.pth"):
        raise SystemExit(f"{dev_path}: expected the final evaluated checkpoint of the parent BC run")
    digest = sha256(checkpoint)
    if digest != dev["plan"]["checkpoint_sha256"]:
        raise SystemExit(f"{checkpoint}: parent BC weights changed after dev32")
    saved = torch.load(checkpoint, map_location="cpu", weights_only=True)
    if saved["algo_name"] != "bc" or saved["env_metadata"] != env_meta:
        raise SystemExit(f"{checkpoint}: BC checkpoint and simulator metadata must match the source dataset")
    parent_config = json.loads(saved["config"])
    per_epoch = previous["updates_per_epoch"]
    if per_epoch != parent_config["experiment"]["epoch_every_n_steps"] or initial % per_epoch:
        raise SystemExit("Parent BC checkpoint and epoch budget disagree")
    target = args.epochs * per_epoch
    checkpoints = sorted({*(args.save_updates or ()), target})
    if any(not initial < step <= target or step % per_epoch for step in checkpoints):
        raise SystemExit(f"Expected checkpoint updates after {initial}, through {target}, every {per_epoch} updates")
    config = config_factory("bc")
    with config.values_unlocked():
        config.update(parent_config)
        config.train.data = str(dataset.resolve())
        config.train.output_dir = str(args.output.resolve())
        config.train.seed = args.seed if args.seed is not None else previous["seed"] + initial // per_epoch
        config.train.num_epochs = (target - initial) // per_epoch
        config.experiment.save.every_n_epochs = None
        config.experiment.save.epochs = [(step - initial) // per_epoch for step in checkpoints]
    config.lock()
    lineage = dict(parent_run=str(args.init_from_run.resolve()), parent_run_sha256=sha256(previous_path),
                   parent_checkpoint=str(checkpoint.resolve()), parent_checkpoint_sha256=digest, initial_updates=initial,
                   evaluation_steps=checkpoints, optimizer_restart=True)
    return config, saved["model"], lineage


def train_policy(config, device, weights):
    from robomimic.scripts import train as trainer

    if weights is None:
        trainer.train(config, device)
        return
    factory = trainer.algo_factory
    initialized = False

    def create_model(*args, **kwargs):
        nonlocal initialized
        if initialized:
            raise RuntimeError("The stock BC trainer created multiple policies during warm start")
        model = factory(*args, **kwargs)
        model.deserialize(weights)
        initialized = True
        print("Loaded parent BC weights; Adam was initialized anew", flush=True)
        return model

    trainer.algo_factory = create_model
    try:
        trainer.train(config, device)
    finally:
        trainer.algo_factory = factory
    if not initialized:
        raise RuntimeError("The stock trainer did not load the BC warm-start weights")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--task", choices=("can", "square"), default="can")
    parser.add_argument("--dataset", type=Path)
    parser.add_argument("--manifest", type=Path)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--preset", choices=("pilot", "visual-gmm"), default="pilot",
                        help="Use the 600 x 500 visual BC-RNN/GMM recipe with 84-pixel inputs")
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--batch-size", type=int)
    parser.add_argument("--workers", type=int)
    parser.add_argument("--seed", type=int)
    parser.add_argument("--epochs", type=int, help="Total visual-gmm epochs, including the parent when continuing")
    parser.add_argument("--init-from-run", type=Path, help="Warm-start at the final dev32 checkpoint of a completed BC run")
    parser.add_argument("--save-updates", type=int, nargs="+", help="Absolute update counts to save during continuation")
    parser.add_argument("--smoke", action="store_true",
                        help="Run the legacy smoke or save a GMM checkpoint after 20 updates for rollout smoke")
    args = parser.parse_args()
    if (args.batch_size is not None and args.batch_size < 1) or (args.workers is not None and args.workers < 0):
        parser.error("--batch-size must be positive and --workers non-negative")
    if args.epochs is not None and (args.epochs < 1 or args.smoke or args.preset != "visual-gmm"):
        parser.error("--epochs requires a positive count and --preset visual-gmm without --smoke")
    if args.init_from_run is not None:
        if args.epochs is None or args.batch_size is not None or args.workers is not None:
            parser.error("Continuation requires --epochs and inherits batch size and workers")
    elif args.save_updates is not None:
        parser.error("--save-updates requires --init-from-run")
    root, reports = (FULL.parent, REPORTS) if args.task == "can" else (SQUARE_ROOT, SQUARE_REPORTS)
    args.dataset = args.dataset or root / FULL.name
    args.manifest = args.manifest or reports / "full_dataset.json"
    args.output = args.output or root / "bc_rnn"

    import h5py
    import torch

    device = torch.device(args.device)
    if device.type != "cuda" or not torch.cuda.is_available():
        raise SystemExit("Use a CUDA device visible to the robomimic virtual environment")
    torch.cuda.set_device(device)
    digest = verify_dataset(args.dataset, args.manifest)
    with h5py.File(args.dataset, "r") as source:
        env_meta = source_metadata(source, args.task)
    print(f"{args.dataset}: verified SHA-256 {digest}", flush=True)
    print(f"Device {torch.cuda.get_device_name(device)} ({device})", flush=True)

    dataset, dataset_sha = (visual_dataset(args.dataset, digest) if args.preset == "visual-gmm" else (args.dataset, digest))
    weights, lineage = None, {}
    if args.init_from_run is None:
        args.seed = 1 if args.seed is None else args.seed
        config = training_config(args, dataset)
    else:
        config, weights, lineage = continuation_config(args, env_meta, digest, dataset, dataset_sha)
    if args.preset == "visual-gmm":
        report = args.output / f"{config.experiment.name}.json"
        budget = config.train.num_epochs * config.experiment.epoch_every_n_steps
        total = lineage.get("initial_updates", 0) + budget
        with lock_output(report):
            if (args.output / config.experiment.name).exists():
                raise SystemExit(f"{args.output}: use a fresh output directory for {config.experiment.name}")
            run = dict(task=args.task, source_sha256=digest, dataset=str(dataset.resolve()), dataset_sha256=dataset_sha,
                       device=str(device), gpu=torch.cuda.get_device_name(device), seed=config.train.seed, updates=total,
                       batch_size=config.train.batch_size, sequence_length=config.train.seq_length,
                       epochs=config.train.num_epochs, updates_per_epoch=config.experiment.epoch_every_n_steps,
                       checkpoint_every_epochs=config.experiment.save.every_n_epochs, **lineage)
            print(f"{config.experiment.name}: {budget} updates this run, {total} total, batch {config.train.batch_size}", flush=True)
            write_json(report, dict(run, status="incomplete"))
            train_policy(config, device, weights)
            write_json(report, dict(run, status="completed"))
    else:
        train_policy(config, device, weights)


if __name__ == "__main__":
    main()
