"""Verify the selected PiPER ActionCodec on the entire frozen dev split."""

from argparse import ArgumentParser
import json
import os
from pathlib import Path
import sys
from tempfile import NamedTemporaryFile

import numpy as np
import torch

from .codec import actions_only, evaluate, normalize
from .data import EXECUTE, HORIZON, SCHEMA, Windows, sha256_file


def load_best(run, split_path):
    training = run / "train.json"
    report = json.loads(training.read_text())
    split = json.loads(split_path.read_text())
    split_hash = sha256_file(split_path)
    if (split["schema"] != SCHEMA or report["schema"] != SCHEMA
            or split["task"] != report["task"] or report["split_sha256"] != split_hash
            or (report["horizon"], report["execute"]) != (HORIZON, EXECUTE)):
        raise ValueError("Codec training report and frozen split do not match")
    archive = next((record for record in report["evaluations"] if record["step"] == report["best_step"]), None)
    if archive is None or archive.get("checkpoint") != f"step_{report['best_step']:06d}":
        raise ValueError("Best evaluation does not identify the expected checkpoint")
    if min(report["evaluations"], key=lambda row: np.mean(row["prefix_rmse"][:6]))["step"] != report["best_step"]:
        raise ValueError("Selected checkpoint is not the minimum dev joint RMSE")
    evaluation_path = run / f"eval_{report['best_step']:06d}.json"
    if evaluation_path.is_file() and archive != json.loads(evaluation_path.read_text()):
        raise ValueError("Best evaluation archive disagrees with training report")
    checkpoint = run / archive["checkpoint"]
    weights_hash = sha256_file(checkpoint / "model.safetensors")
    if weights_hash != archive["weights_sha256"]:
        raise ValueError("Best ActionCodec weights do not match training report")
    config_hash = sha256_file(checkpoint / "config.json")
    if archive.get("config_sha256", config_hash) != config_hash:
        raise ValueError("Best ActionCodec configuration digest does not match training report")
    config = json.loads((checkpoint / "config.json").read_text())
    expected = dict(model_type="action_codec", n_tokens=48, n_quantizers=3, vq_type="rvq",
                    vq_codebook_size=report["vocab"], vq_quantizer_dropout=0,
                    embodiment_config={"piper_right_30hz": {"action_dim": 7, "freq": 30, "duration": HORIZON / 30}})
    if any(config.get(key) != value for key, value in expected.items()):
        raise ValueError("Best ActionCodec configuration does not match the PiPER training contract")
    return report, split, archive, checkpoint, config_hash, weights_hash


def assert_replay_matches(observed, archived):
    for key in ("valid_prefix_commands", "unique_codes"):
        if observed[key] != archived[key]:
            raise ValueError(f"Full-dev replay changed {key}: {observed[key]} != {archived[key]}")
    for key in ("prefix_mae", "prefix_rmse"):
        if any(np.shape(source[key]) != (7,) or not np.isfinite(source[key]).all()
               for source in (observed, archived)):
            raise ValueError(f"{key} must cover the six joints and gripper with finite values")
        np.testing.assert_allclose(observed[key], archived[key], rtol=1e-5, atol=1e-6,
                                   equal_nan=False, err_msg=f"Full-dev replay changed {key}")


def load_verified_best(run, split_path):
    report, split, archive, checkpoint, config_hash, weights_hash = load_best(run, split_path)
    verification_path = run / "best_verified.json"
    if not verification_path.is_file():
        raise ValueError(f"Run full-dev ActionCodec verification first: {verification_path}")
    verification = json.loads(verification_path.read_text())
    episodes = split["partitions"]["dev"]
    expected = dict(status="verified", schema=SCHEMA, task=report["task"], role=report["role"],
                    best_step=report["best_step"], checkpoint=checkpoint.name, split_sha256=report["split_sha256"],
                    codec_report_sha256=sha256_file(run / "train.json"), config_sha256=config_hash,
                    weights_sha256=weights_hash, dev_episodes=len(episodes),
                    dev_windows=sum((entry["rows"] + EXECUTE - 1) // EXECUTE for entry in episodes))
    if any(verification.get(key) != value for key, value in expected.items()):
        raise ValueError("Best ActionCodec verification does not match the frozen full-dev replay contract")
    assert_replay_matches(verification["reconstruction"], archive)
    return report, checkpoint, config_hash, weights_hash


def verify(root, split_path, run, device, motion_rad):
    report, split, archive, checkpoint, config_hash, weights_hash = load_best(run, split_path)
    if not np.isfinite(motion_rad) or motion_rad <= 0 or report["batch_size"] < 1:
        raise ValueError("Motion threshold and archived batch size must be positive")
    sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "third_party/actioncodec"))
    from actioncodec import ActionCodec

    codec, info = ActionCodec.from_pretrained(checkpoint, local_files_only=True, use_safetensors=True,
                                               output_loading_info=True)
    if any(info.get(key) for key in ("missing_keys", "unexpected_keys", "mismatched_keys", "error_msgs")):
        raise ValueError(f"Cannot restore the entire best ActionCodec: {info}")
    codec = codec.eval().to(device)
    windows = Windows(root, split, "dev", stride=EXECUTE)
    raw, valid, observations = actions_only(windows, include_observations=True)
    center, scale = (np.asarray(report[key], dtype=np.float32) for key in ("center", "scale"))
    if (center.shape != (7,) or scale.shape != (7,) or not np.isfinite(center).all()
            or not np.isfinite(scale).all() or np.any(scale <= 0)):
        raise ValueError("Invalid archived action normalization")
    observed = evaluate(codec, torch.from_numpy(normalize(raw, valid, center, scale)).to(device),
                        torch.from_numpy(valid).to(device), scale, report["batch_size"],
                        raw=raw, observations=observations, motion_rad=motion_rad)
    assert_replay_matches(observed, archive)
    return dict(status="verified", schema=SCHEMA, task=report["task"], role=report["role"],
                best_step=report["best_step"], last_step=report.get("last_step", report["steps"]),
                checkpoint=checkpoint.name, split_sha256=report["split_sha256"],
                codec_report_sha256=sha256_file(run / "train.json"),
                config_sha256=config_hash, weights_sha256=weights_hash,
                archived_config_hash_present="config_sha256" in archive,
                device=str(device), dev_windows=len(windows), dev_episodes=len(windows.episodes),
                motion_rad_per_command=motion_rad, reconstruction=observed)


def publish_verification(out, result):
    # Link a fully written temporary file into place without replacing an existing verification.
    with NamedTemporaryFile("w", dir=out.parent, encoding="utf-8") as stream:
        json.dump(result, stream, ensure_ascii=False, allow_nan=False, indent=2)
        stream.write("\n")
        stream.flush()
        os.fsync(stream.fileno())
        os.link(stream.name, out)


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("split", type=Path)
    parser.add_argument("--codec-run", type=Path, required=True)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--motion-rad", default=0.01, type=float)
    parser.add_argument("--out", required=True, type=Path)
    args = parser.parse_args()
    if args.out.exists():
        raise FileExistsError(args.out)
    result = verify(args.root, args.split, args.codec_run, torch.device(args.device), args.motion_rad)
    publish_verification(args.out, result)
    metrics = result["reconstruction"]
    print(f"{result['task']}: verified best step {result['best_step']} "
          f"on {result['dev_windows']} dev windows, RVQ usage {metrics['unique_codes']}")


if __name__ == "__main__":
    main()
