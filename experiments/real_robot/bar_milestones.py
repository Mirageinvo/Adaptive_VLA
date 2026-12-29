"""Archive exact BAR validation checkpoints from a live training run."""

from argparse import ArgumentParser
import json
import math
import os
from pathlib import Path
from shutil import disk_usage
import sys
from tempfile import TemporaryDirectory
from time import sleep

import numpy as np
import torch

from .bar import batch_loss
from .data import EXECUTE, Windows, sha256_file
from .resume import _atomic_write, _sync_directory, atomic_json
from .verify_codec import load_verified_best


def capture(bar_run, step, out):
    """Save only weights, with the validation record and exact training step."""
    target = out / f"step_{step:06d}"
    if (target / "capture.json").is_file():
        return True
    evaluation = bar_run / f"eval_{step:06d}.json"
    if not evaluation.is_file():
        return False
    config_path = bar_run / "config.json"
    with TemporaryDirectory(dir=bar_run.parent) as temp:
        pinned = Path(temp) / "training_state.pt"
        pinned.hardlink_to(bar_run / "training_state.pt")
        state = torch.load(pinned, map_location="cpu", weights_only=True, mmap=True)
        progress = state["progress"]
        config_hash = sha256_file(config_path)
        if state["format_version"] != 1 or progress["stage"] != "bar" or state["config_sha256"] != config_hash:
            raise ValueError("BAR optimizer snapshot is incompatible with the training config")
        if progress["step"] != step:
            raise ValueError(f"Requested step {step} has rolled over to {progress['step']}")
        record = json.loads(evaluation.read_text())
        if record["step"] != step or record != progress["history"][-1]:
            raise ValueError("BAR snapshot and its validation record differ")
        out.mkdir(parents=True, exist_ok=True)
        weights = state["weights"]
        required = sum(p.numel() * p.element_size() for p in weights.values()) + 24 * 1024**3
        if disk_usage(out).free < required:
            raise OSError(f"Insufficient disk for BAR step {step}")
        with TemporaryDirectory(dir=out) as staging:
            stage = Path(staging)
            weights_path = stage / "bar_weights.pt"
            _atomic_write(weights_path, lambda stream: torch.save(weights, stream))
            atomic_json(stage / "capture.json", dict(step=step, training_config_sha256=config_hash,
                        validation_report_sha256=sha256_file(evaluation), config=json.loads(config_path.read_text()),
                        evaluation=record, weights_sha256=sha256_file(weights_path)))
            stage.rename(target)
            _sync_directory(out)
    return True


def verify(root, split_path, base, codec_run, checkpoint, device):
    from robomimic_bar_fitcheck import CODEC, bar_model, bar_processor, snapshot_file_hashes
    from robomimic_can_bar_eval import restore_trainable

    meta = json.loads((checkpoint / "capture.json").read_text())
    config = meta["config"]
    evaluation = meta["evaluation"]
    weights = checkpoint / "bar_weights.pt"
    if (meta["step"] != evaluation["step"] or meta["weights_sha256"] != sha256_file(weights)
            or config["split_sha256"] != sha256_file(split_path)
            or config["source_files_sha256"] != snapshot_file_hashes(base)):
        raise ValueError("BAR milestone inputs or checkpoint do not match the capture")
    _, codec_path, hash_config, hash_weights = load_verified_best(codec_run, split_path)
    if (hash_config, hash_weights) != (config["codec_config_sha256"], config["codec_weights_sha256"]):
        raise ValueError("BAR milestone needs its original verified codec")
    if device.type != "cuda" or config["dtype"] != "torch.bfloat16":
        raise ValueError("BAR milestone requires the original BF16 validation protocol")
    sys.path.insert(0, str(CODEC))
    from actioncodec import ActionCodec

    dtype = torch.bfloat16
    codec = ActionCodec.from_pretrained(codec_path, local_files_only=True).eval().to(device)
    split = json.loads(split_path.read_text())
    development = Windows(root, split, "dev", stride=EXECUTE)
    model = bar_model(base, device, dtype, "eager")
    processor = bar_processor(base)
    restore_trainable(model, weights)
    model.eval()
    sample = development[config["dev_indices"][0]]
    scales = [np.asarray(config[k], dtype=np.float32) for k in
              ("state_center", "state_scale", "action_center", "action_scale")]
    with torch.no_grad():
        observed = float(batch_loss(model, processor, codec, [sample], *scales, device, dtype))
    if not math.isclose(observed, evaluation["reload_probe"], rel_tol=0, abs_tol=1e-6):
        raise ValueError(f"BAR milestone changed the validation probe: {evaluation['reload_probe']} -> {observed}")
    result = dict(config, **evaluation)
    result.update(run_role="milestone", milestone_step=meta["step"], last_step=meta["step"],
                  capture_sha256=sha256_file(checkpoint / "capture.json"),
                  weights_sha256=meta["weights_sha256"], reload_verified=True)
    atomic_json(checkpoint / "train.json", result)


def summarize_progress(bar_run, through):
    rows = []
    for path in sorted(bar_run.glob("eval_*.json")):
        entry = json.loads(path.read_text())
        if entry["step"] <= through:
            rows.append(dict(step=entry["step"], best_step=entry["best_step"], token_loss=entry["dev_loss"],
                             joint_mae_rad=float(np.mean(entry["dev_prefix_mae"][:6])),
                             width_mae_mm=1000 * entry["dev_prefix_mae"][6]))
    if not rows or rows[-1]["step"] != through:
        raise ValueError("Expected validation through the archived BAR milestone")
    window = [r for r in rows if r["step"] >= through - 5000]
    return dict(through_step=through, dev=rows,
                last_5000_joint_mae_change_rad=window[-1]["joint_mae_rad"] - window[0]["joint_mae_rad"],
                last_5000_step_span=window[-1]["step"] - window[0]["step"])


def main():
    parser = ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    watch = commands.add_parser("watch")
    watch.add_argument("bar_run", type=Path)
    watch.add_argument("out", type=Path)
    watch.add_argument("--steps", type=int, nargs="+", default=[5000, 10000, 20000, 32000])
    check = commands.add_parser("verify")
    for name in ("root", "split", "base", "codec_run", "checkpoint"):
        check.add_argument(name, type=Path)
    check.add_argument("--device", default="cuda:0")
    args = parser.parse_args()
    if args.command == "verify":
        verify(args.root, args.split, args.base, args.codec_run, args.checkpoint, torch.device(args.device))
        return
    for step in args.steps:
        while not capture(args.bar_run, step, args.out):
            if (args.bar_run / "train.json").is_file():
                raise RuntimeError(f"BAR completed before publishing validation at {step}")
            sleep(20)
        atomic_json(args.out / f"curve_{step:06d}.json", summarize_progress(args.bar_run, step))
        print(f"Archived BAR {step} in {args.out}", flush=True)


if __name__ == "__main__":
    main()
