#!/usr/bin/env python3
"""Train a short Can/PH BAR pilot on tokens from the validated Can codec."""

import argparse
import json
from pathlib import Path
import sys

import numpy as np

from robomimic_actions import EXECUTE, HORIZON, codec_actions
from robomimic_bar_fitcheck import (
    BLOCKS, CODEC, POSITION_OFFSET, TOKENS, VOCAB, Windows, bar_inputs, bar_model,
    bar_processor, checked_tokens, decoded_actions, runtime, snapshot_file_hashes,
)
from robomimic_can_codec_eval import codec_weight_hashes, load_trained_codec
from robomimic_can_replay import FULL, REPORTS, ROOT, as_text, lock_output, sha256, write_json


def approved_codec(run, replay_path, source_sha):
    fit, checkpoint = load_trained_codec(run, source_sha)
    weights = codec_weight_hashes(checkpoint)
    result = json.loads(replay_path.read_text(encoding="utf-8"))
    summary = result.get("summary", {})
    replay_codec = result.get("codec", {})
    if (result.get("status") != "completed" or result.get("source_sha256") != source_sha
            or result.get("selection") != fit["validation"] or len(fit["validation"]) != 20
            or replay_codec.get("train_report_sha256") != fit["codec"]["train_report_sha256"]
            or replay_codec.get("config_sha256") != fit["codec"]["config_sha256"]
            or result.get("weights_sha256") != weights
            or result.get("embodiment") != fit["embodiment"] or result.get("horizon") != HORIZON
            or result.get("execute") != EXECUTE or summary.get("raw_successes") != 20
            or summary.get("retained_successes", 0) < 16):
        raise SystemExit(f"{replay_path}: expected the selected Can codec to retain at least 16 of 20 raw successes")
    return fit, checkpoint, weights


def make_labels(codec, path, windows, embodiment, out):
    import h5py

    def actions(demos, keys):
        return np.stack([codec_actions(demos[demo]["actions"][step:step + HORIZON]) for _, demo, step in keys])

    labels = {}
    with h5py.File(path, "r") as data:
        demos = data["data"]
        for split, keys in windows.splits.items():
            rows = []
            for start in range(0, len(keys), 128):
                values = actions(demos, keys[start:start + 128])
                rows.append(checked_tokens(codec.encode(values, embodiment_ids=embodiment), len(values)))
            labels[split] = np.concatenate(rows).astype(np.uint16)
            print(f"Cached {split}: {len(labels[split])} windows", flush=True)
        np.savez_compressed(out, **labels)
        with np.load(out, allow_pickle=False) as cache:
            for split, keys in windows.splits.items():
                labels[split] = checked_tokens(cache[split], len(keys))
                sample = np.unique(np.linspace(0, len(keys) - 1, min(8, len(keys)), dtype=int))
                for index in sample:
                    values = actions(demos, [keys[index]])
                    online = checked_tokens(codec.encode(values, embodiment_ids=embodiment), 1)
                    if not np.array_equal(labels[split][index], online[0]):
                        raise RuntimeError(f"Online and offline codec labels differ for {keys[index]}")
    return labels


def prepare(args):
    import h5py

    manifest = json.loads(args.manifest.read_text(encoding="utf-8"))
    source = manifest["input"]
    windows = Windows({"can": args.dataset}, source["seed"])
    if manifest.get("status") != "completed" or manifest["dataset"]["sha256"] != windows.digests["can"]:
        raise SystemExit("The visual HDF5 does not match a completed Can conversion")
    fit, checkpoint, weights = approved_codec(args.codec_run, args.codec_replay, source["source_sha256"])
    split = windows.episode_splits["can"]
    if (split["valid"] != fit["validation"] or set(split["train"]) != set(fit["train"]) | set(fit["dev"])):
        raise SystemExit("The visual HDF5 episode split differs from the codec source")
    with h5py.File(args.dataset, "r") as data:
        env_meta = json.loads(as_text(data["data"].attrs["env_args"]))
    previous = json.loads(args.base_fitcheck.read_text(encoding="utf-8"))
    vlm = previous["vlm"]
    vlm_files = snapshot_file_hashes(Path(vlm["snapshot"]))
    if previous.get("passed") is not True or vlm_files.get("config.json") != vlm["config_sha256"]:
        raise SystemExit("The VLM snapshot does not match the passed BAR fitcheck")
    result = dict(dataset_sha256=windows.digests["can"], env_metadata=env_meta, image_size=source["image_size"],
                  codec=fit["codec"], codec_weights_sha256=weights, embodiment=fit["embodiment"],
                  codec_replay_sha256=sha256(args.codec_replay), vlm=dict(vlm, files_sha256=vlm_files),
                  state_center=windows.center.tolist(),
                  state_scale=windows.scale.tolist(), episode_splits=split, window_counts={k: len(v) for k, v in windows.splits.items()})
    return windows, checkpoint, result


def batch_loss(model, processor, windows, labels, split, index, device, dtype):
    import torch

    _, prompts, images = windows.batch([windows.splits[split][index]])
    inputs = bar_inputs(processor, prompts, images, device, dtype)
    target = torch.as_tensor(labels[split][index:index + 1], device=device)
    with torch.autocast("cuda", dtype=dtype):
        output = model(**inputs, labels=target, return_dict=True, random_position_offset=False)
    if output.logits.shape != (1, TOKENS, VOCAB) or not torch.isfinite(output.loss):
        raise RuntimeError("BAR produced invalid logits or a nonfinite loss")
    return output.loss


def save_trainable(model, path):
    import torch

    state = {name: value.detach().cpu() for name, value in model.named_parameters() if value.requires_grad}
    tmp = path.with_suffix(".tmp")
    torch.save(state, tmp)
    tmp.replace(path)


def train(args):
    import torch

    report_path = args.out / "train.json"
    if report_path.exists():
        raise SystemExit(f"{report_path}: use a fresh output directory for a new BAR pilot")
    sys.path.insert(0, str(CODEC))
    from actioncodec import ActionCodec

    torch.set_num_threads(4)
    torch.manual_seed(args.seed)
    device, dtype, backend = runtime(args, torch)
    windows, checkpoint, setup = prepare(args)
    report = dict(status="incomplete", **setup, device=str(device), gpu=torch.cuda.get_device_name(device),
                  dtype=str(dtype), backend=backend, seed=args.seed, steps=args.steps, lr=args.lr,
                  accumulation=args.accumulate, evaluations=[])
    write_json(report_path, report)
    codec = ActionCodec.from_pretrained(str(checkpoint)).to(device=device, dtype=torch.float32).eval()
    labels = make_labels(codec, args.dataset, windows, setup["embodiment"], args.out / "labels.npz")
    report["labels_sha256"] = sha256(args.out / "labels.npz")
    processor = bar_processor(setup["vlm"]["snapshot"])
    model = bar_model(setup["vlm"]["snapshot"], device, dtype, backend)
    params = [value for value in model.parameters() if value.requires_grad]
    optimizer = torch.optim.AdamW(params, lr=args.lr)
    scaler = torch.amp.GradScaler("cuda", init_scale=256, enabled=dtype == torch.float16)
    rng = np.random.default_rng(args.seed)
    train_count, val_count = (len(windows.splits[split]) for split in ("train", "valid"))
    val_indices = np.linspace(0, val_count - 1, min(args.val_windows, val_count), dtype=int)
    report["valid_windows"] = [windows.splits["valid"][index] for index in val_indices]
    write_json(report_path, report)

    best = float("inf")
    step, skipped = 0, 0
    torch.cuda.reset_peak_memory_stats(device)
    while step < args.steps:
        optimizer.zero_grad(set_to_none=True)
        losses = []
        for index in rng.integers(train_count, size=args.accumulate):
            loss = batch_loss(model, processor, windows, labels, "train", index, device, dtype)
            scaler.scale(loss / args.accumulate).backward()
            losses.append(loss.detach())
        scaler.unscale_(optimizer)
        norm = torch.nn.utils.clip_grad_norm_(params, 1.0)
        if not torch.isfinite(norm):
            if not scaler.is_enabled() or skipped == 12:
                raise RuntimeError("BAR gradients are nonfinite")
            scaler.update(new_scale=scaler.get_scale() / 2)
            skipped += 1
            print(f"Skipped FP16 update at step {step + 1}; scale={scaler.get_scale()}", flush=True)
            continue
        if not norm:
            raise RuntimeError("BAR received zero gradients")
        scaler.step(optimizer)
        scaler.update()
        skipped = 0
        step += 1
        if step <= 4 or step % 20 == 0 or step == args.steps:
            print(f"train {step}/{args.steps}: CE={float(torch.stack(losses).mean()):.5f}, grad={float(norm):.4f}", flush=True)

        if step == min(4, args.steps):
            model.eval()
            _, prompts, images = windows.batch([windows.splits["valid"][val_indices[0]]])
            inputs = bar_inputs(processor, prompts, images, device, dtype)
            with torch.no_grad(), torch.autocast("cuda", dtype=dtype):
                generated = model.generate(**inputs, position_offset=POSITION_OFFSET, do_sample=False,
                                           check_finite_logits=True)
            decoded_actions(codec, checked_tokens(generated.cpu().numpy(), 1), setup["embodiment"])
            print("BAR smoke: generated 48 tokens and decoded 20 commands", flush=True)
            del generated, inputs
            model.train()
            model.vlm.vision_model.eval()

        if step % args.eval_every == 0 or step == args.steps:
            model.eval()
            with torch.no_grad():
                ce = [batch_loss(model, processor, windows, labels, "valid", i, device, dtype) for i in val_indices]
            score = float(torch.stack(ce).mean())
            report["evaluations"].append(dict(step=step, valid_ce=score))
            print(f"valid {step}: CE={score:.5f}", flush=True)
            if score < best:
                best = score
                path = args.out / "bar_weights.pt"
                save_trainable(model, path)
                report["best"] = dict(step=step, valid_ce=score, weights=path.name, weights_sha256=sha256(path))
            write_json(report_path, report)
            model.train()
            model.vlm.vision_model.eval()

    report.update(status="completed", peak_allocated_gib=torch.cuda.max_memory_allocated(device) / 2**30)
    write_json(report_path, report)
    print(f"Best BAR step {report['best']['step']}. Saved {report_path}", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--codec-run", required=True, type=Path)
    parser.add_argument("--codec-replay", type=Path)
    parser.add_argument("--dataset", type=Path, default=FULL)
    parser.add_argument("--manifest", type=Path, default=REPORTS / "full_dataset.json")
    parser.add_argument("--base-fitcheck", type=Path, default=REPORTS / "bar_fitcheck/fitcheck.json")
    parser.add_argument("--out", type=Path, default=ROOT / "bar_can_pilot")
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--steps", type=int, default=400)
    parser.add_argument("--accumulate", type=int, default=4)
    parser.add_argument("--eval-every", type=int, default=100)
    parser.add_argument("--val-windows", type=int, default=32)
    parser.add_argument("--lr", type=float, default=1e-4)
    parser.add_argument("--seed", type=int, default=101)
    args = parser.parse_args()
    args.profile = "v100"
    if (not args.device.startswith("cuda:") or min(args.steps, args.accumulate, args.eval_every, args.val_windows) < 1
            or not np.isfinite(args.lr) or args.lr <= 0):
        parser.error("Expected an explicit CUDA device and positive training settings")
    if args.codec_replay is None:
        args.codec_replay = args.codec_run / "replay_valid.json"
    with lock_output(args.out / "train.json"):
        train(args)


if __name__ == "__main__":
    main()
