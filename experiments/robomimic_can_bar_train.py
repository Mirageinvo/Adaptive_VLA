#!/usr/bin/env python3
"""Train a short Can/PH BAR pilot on tokens from the validated Can codec."""

import argparse
import hashlib
import json
from pathlib import Path
import random
import shutil
import sys
import time

import numpy as np

from robomimic_tasks import task_paths
from robomimic_actions import HORIZON, action_spec
from robomimic_bar_fitcheck import (
    CODEC, DEFAULT_ORIENTATION_ENCODING, DEFAULT_STATE_PROMPT_FORMAT,
    ORIENTATION_ENCODINGS, POSITION_OFFSET, STATE_PROMPT_FORMATS, Windows, bar_action_window, bar_inputs, bar_model,
    bar_processor, checked_tokens, decoded_actions, runtime, snapshot_file_hashes,
)
from robomimic_can_bar_eval import (
    ChunkPolicy, checked_bar_run, evaluate_policy, evaluation_plan, reference_bank, restore_trainable, seeded_bank,
)
from robomimic_can_codec_eval import codec_weight_hashes, load_trained_codec
from robomimic_can_replay import REPORTS, ROOT, SQUARE_REPORTS, SQUARE_ROOT, TASK_ENVS, lock_output, sha256, source_metadata, write_json


def approved_codec(run, replay_path, source_sha, min_retained=16):
    fit, checkpoint = load_trained_codec(run, source_sha)
    spec = action_spec(fit)
    weights = codec_weight_hashes(checkpoint)
    result = json.loads(replay_path.read_text(encoding="utf-8"))
    summary = result.get("summary", {})
    replay_codec = result.get("codec", {})
    retained = summary.get("retained_successes")
    if (result.get("status") != "completed" or result.get("source_sha256") != source_sha
            or result.get("selection") != fit["validation"] or len(fit["validation"]) != 20
            or replay_codec.get("train_report_sha256") != fit["codec"]["train_report_sha256"]
            or replay_codec.get("config_sha256") != fit["codec"]["config_sha256"]
            or result.get("weights_sha256") != weights
            or result.get("embodiment") != fit["embodiment"] or action_spec(result) != spec
            or result.get("horizon") != spec.horizon or result.get("execute") != spec.execute
            or summary.get("raw_successes") != 20
            or type(retained) is not int or not 0 <= retained <= 20):
        raise SystemExit(f"{replay_path}: expected a completed replay for the selected codec and its 20 validation scenes")
    if retained < min_retained:
        raise SystemExit(f"{replay_path}: selected codec retained {retained}/20 successes, requires {min_retained}/20")
    validation = dict(raw_successes=20, retained_successes=retained, minimum_retained_successes=min_retained)
    return fit, checkpoint, weights, validation


def make_labels(codec, path, windows, embodiment, out):
    import h5py

    spec = windows.spec

    def encode(demos, keys):
        actions, valid = zip(*(bar_action_window(demos[demo]["actions"], step, spec.horizon)
                               for _, demo, step in keys))
        values, mask = np.stack(actions), np.stack(valid)
        padding = {"padding_mask": mask} if not mask.all() else {}
        return checked_tokens(codec.encode(values, embodiment_ids=embodiment, **padding), len(values), spec)

    labels = {}
    with h5py.File(path, "r") as data:
        demos = data["data"]
        for split, keys in windows.splits.items():
            rows = []
            for start in range(0, len(keys), 128):
                rows.append(encode(demos, keys[start:start + 128]))
            labels[split] = np.concatenate(rows).astype(np.uint16)
            print(f"Cached {split}: {len(labels[split])} windows", flush=True)
        np.savez_compressed(out, **labels)
        with np.load(out, allow_pickle=False) as cache:
            for split, keys in windows.splits.items():
                labels[split] = checked_tokens(cache[split], len(keys), spec)
                sample = np.unique(np.linspace(0, len(keys) - 1, min(8, len(keys)), dtype=int))
                for index in sample:
                    online = encode(demos, [keys[index]])
                    if not np.array_equal(labels[split][index], online[0]):
                        raise RuntimeError(f"Online and offline codec labels differ for {keys[index]}")
    return labels


def verified_vlm(fitcheck, snapshot, reference):
    previous = json.loads(fitcheck.read_text(encoding="utf-8"))
    vlm = previous["vlm"]
    vlm_path = (snapshot or Path(vlm["snapshot"])).resolve()
    vlm_files = snapshot_file_hashes(vlm_path)
    if previous.get("passed") is not True or vlm_files.get("config.json") != vlm["config_sha256"]:
        raise SystemExit("The VLM snapshot does not match the passed BAR fitcheck")
    info = dict(vlm, snapshot=str(vlm_path), files_sha256=vlm_files)
    if reference is not None:
        payload = reference.read_bytes()
        source = json.loads(payload)
        if (source.get("status") != "completed" or source.get("task", "can") != "can"
                or source.get("vlm", {}).get("files_sha256") != vlm_files):
            raise SystemExit(f"{reference}: the VLM weights, processor and tokenizer must match the completed Can run")
        info["reference_train_sha256"] = hashlib.sha256(payload).hexdigest()
    return info


def prepare(args):
    import h5py

    manifest = json.loads(args.manifest.read_text(encoding="utf-8"))
    source = manifest["input"]
    fit, checkpoint, weights, validation = approved_codec(
        args.codec_run, args.codec_replay, source["source_sha256"], args.min_codec_retained_successes,
    )
    spec = action_spec(fit)
    parent = {}
    if args.init_from_run is not None:
        parent = json.loads((args.init_from_run / "train.json").read_text(encoding="utf-8"))
    orientation_encoding = args.orientation_encoding or parent.get("orientation_encoding", DEFAULT_ORIENTATION_ENCODING)
    state_prompt_format = args.state_prompt_format or parent.get("state_prompt_format", DEFAULT_STATE_PROMPT_FORMAT)
    train_vision_projector = args.train_vision_projector or parent.get("train_vision_projector", False)
    window_horizon = args.window_horizon or parent.get("window_horizon", spec.horizon)
    include_tail_windows = args.include_tail_windows or parent.get("include_tail_windows", False)
    windows = Windows({args.task: args.dataset}, source["seed"], orientation_encoding=orientation_encoding,
                      state_prompt_format=state_prompt_format, spec=spec, window_horizon=window_horizon,
                      include_tail_windows=include_tail_windows)
    if manifest.get("status") != "completed" or manifest["dataset"]["sha256"] != windows.digests[args.task]:
        raise SystemExit("The visual HDF5 does not match a completed conversion")
    split = windows.episode_splits[args.task]
    if (split["valid"] != fit["validation"] or set(split["train"]) != set(fit["train"]) | set(fit["dev"])):
        raise SystemExit("The visual HDF5 episode split differs from the codec source")
    with h5py.File(args.dataset, "r") as data:
        env_meta = source_metadata(data, args.task)
    result = dict(task=args.task, dataset_sha256=windows.digests[args.task], env_metadata=env_meta, image_size=source["image_size"],
                  codec=fit["codec"], codec_weights_sha256=weights, embodiment=fit["embodiment"],
                  codec_replay_sha256=sha256(args.codec_replay), codec_replay_validation=validation,
                  vlm=verified_vlm(args.base_fitcheck, args.vlm_snapshot, args.vlm_reference),
                  orientation_encoding=orientation_encoding, train_vision_projector=train_vision_projector,
                  state_prompt_format=state_prompt_format, action_spec=spec.as_dict(), window_horizon=window_horizon,
                  include_tail_windows=include_tail_windows,
                  state_center=windows.center.tolist(),
                  state_scale=windows.scale.tolist(), episode_splits=split, window_counts={k: len(v) for k, v in windows.splits.items()})
    return windows, checkpoint, result


def block_weighted_ce(logits, target, weights):
    import torch.nn.functional as F

    tokens = F.cross_entropy(logits.float().flatten(0, 1), target.flatten(), reduction="none")
    blocks = tokens.view(len(target), len(weights), -1).mean(dim=(0, 2))
    return (blocks * weights).sum() / weights.sum()


def batch_loss(model, processor, windows, labels, split, index, device, dtype, block_weights=None):
    import torch

    _, prompts, images = windows.batch([windows.splits[split][index]])
    inputs = bar_inputs(processor, prompts, images, device, dtype)
    target = torch.as_tensor(labels[split][index:index + 1], device=device)
    with torch.autocast("cuda", dtype=dtype):
        output = model(**inputs, labels=target, return_dict=True, random_position_offset=False)
    if output.logits.shape != (1, windows.spec.tokens, windows.spec.vocab):
        raise RuntimeError("BAR produced invalid logits")
    loss = output.loss if block_weights is None else block_weighted_ce(output.logits, target, block_weights)
    if not torch.isfinite(loss):
        raise RuntimeError("BAR produced invalid logits or a nonfinite loss")
    return loss


def save_trainable(model, path):
    import torch

    state = {name: value.detach().cpu() for name, value in model.named_parameters() if value.requires_grad}
    tmp = path.with_suffix(".tmp")
    torch.save(state, tmp)
    tmp.replace(path)


def continuation(parent_run, setup, dtype, backend, action_hidden_size):
    import torch

    parent, weights = checked_bar_run(parent_run, vlm_snapshot=Path(setup["vlm"]["snapshot"]),
                                      codec_snapshot=Path(setup["codec"]["snapshot"]))
    parent_spec = action_spec(parent)
    if parent_spec != action_spec(setup) or parent.get("window_horizon", parent_spec.horizon) != setup["window_horizon"]:
        raise SystemExit("BAR continuation requires the same action spec and observation window horizon")
    if (parent.get("orientation_encoding", DEFAULT_ORIENTATION_ENCODING) != setup["orientation_encoding"]
            or parent.get("train_vision_projector", False) != setup["train_vision_projector"]):
        raise SystemExit("BAR continuation requires the same orientation encoding and projector training setting")
    if parent.get("state_prompt_format", DEFAULT_STATE_PROMPT_FORMAT) != setup["state_prompt_format"]:
        raise SystemExit("BAR continuation requires the same state prompt format as the parent checkpoint")
    parent_tails = parent.get("include_tail_windows", False)
    target_tails = setup.get("include_tail_windows", False)
    adds_tails = setup["task"] == "lift" and not parent_tails and target_tails
    if adds_tails:
        if (parent["window_counts"]["valid"] != setup["window_counts"]["valid"]
                or parent["window_counts"]["train"] >= setup["window_counts"]["train"]):
            raise SystemExit("Lift tail ablation must add training windows on the same validation bank")
    elif parent_tails != target_tails or parent["window_counts"] != setup["window_counts"]:
        raise SystemExit("BAR continuation requires the same training windows")
    fields = ("dataset_sha256", "episode_splits", "state_center", "state_scale", "image_size",
              "env_metadata", "codec_weights_sha256", "embodiment")
    if (parent.get("task", "can") != setup.get("task", "can")
            or any(parent[key] != setup[key] for key in fields)
            or parent["vlm"]["files_sha256"] != setup["vlm"]["files_sha256"]
            or parent["codec"]["config_sha256"] != setup["codec"]["config_sha256"]
            or parent["backend"] != backend or parent["dtype"] != str(dtype)):
        raise SystemExit("BAR continuation requires the same data, preprocessing, codec, VLM and precision")
    parent_width = parent.get("action_hidden_size")
    if parent_width is None and action_hidden_size is not None:
        legacy_weights = torch.load(weights, map_location="meta", weights_only=True, mmap=True)
        parent_width = legacy_weights["bos_embedding"].shape[-1]
    if action_hidden_size is not None and action_hidden_size != parent_width:
        raise SystemExit("BAR continuation requires the same action expert width as the parent checkpoint")
    cache = parent_run / "labels.npz"
    if sha256(cache) != parent["labels_sha256"]:
        raise SystemExit(f"{cache}: BAR label cache changed since the original training")
    start = dict(step=parent["best"]["step"], checkpoint=str(weights.resolve()),
                 weights_sha256=parent["best"]["weights_sha256"], train_sha256=sha256(parent_run / "train.json"),
                 labels_sha256=parent["labels_sha256"])
    return start, weights, None if adds_tails else cache, parent_width


def checkpoint_sr(policy, env_metadata, bank, plan, out, compare_bc):
    import torch

    python_rng, numpy_rng = random.getstate(), np.random.get_state()
    try:
        with torch.random.fork_rng(devices=[policy.device.index]):
            return evaluate_policy(policy, env_metadata, bank, plan, out, compare_bc=compare_bc)
    finally:
        random.setstate(python_rng)
        np.random.set_state(numpy_rng)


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
    spec = windows.spec
    initial, initial_weights, parent_cache = None, None, None
    action_hidden_size = args.action_hidden_size
    if args.init_from_run is not None:
        initial, initial_weights, parent_cache, action_hidden_size = continuation(
            args.init_from_run, setup, dtype, backend, action_hidden_size,
        )
        print(f"Warm start from {initial_weights} at step {initial['step']}; optimizer initialized anew", flush=True)
    initial_step = initial["step"] if initial else 0
    final_step = initial_step + args.steps
    if args.checkpoint_sr_count:
        if args.sr_seed_start is None:
            bank, horizon, simulator_versions = reference_bank(args.bc_report, args.checkpoint_sr_count, setup["env_metadata"])
            bc_sha = sha256(args.bc_report)
        else:
            bank, horizon, simulator_versions = seeded_bank(args.sr_seed_start, args.checkpoint_sr_count, setup["env_metadata"])
            bc_sha = None
            if args.init_from_run is not None:
                prior_sr = args.init_from_run / f"replay_dev{len(bank)}.json"
                if prior_sr.is_file():
                    previous = json.loads(prior_sr.read_text(encoding="utf-8"))
                    plan = previous["plan"]
                    if previous["status"] == "completed" and plan["seeds"] == [row["seed"] for row in bank]:
                        if (plan["checkpoint_sha256"] != initial["weights_sha256"]
                                or plan["horizon"] != horizon or plan["simulator_versions"] != simulator_versions
                                or [row["seed"] for row in previous["episodes"]] != plan["seeds"]):
                            raise SystemExit(f"{prior_sr}: cannot reuse the parent checkpoint's rollout starts")
                        for reference, row in zip(bank, previous["episodes"]):
                            reference["state_sha256"] = row["state_sha256"]
    block_loss_weights = args.block_loss_weights or [1.0] * spec.blocks
    if len(block_loss_weights) != spec.blocks:
        raise SystemExit(f"Expected {spec.blocks} block loss weights for the selected codec")
    weights = np.asarray(block_loss_weights, dtype=np.float64)
    block_weights = None if np.all(weights == weights[0]) else torch.as_tensor(weights / weights.max(),
                                                                              dtype=torch.float32, device=device)
    report = dict(status="incomplete", **setup, device=str(device), gpu=torch.cuda.get_device_name(device),
                  dtype=str(dtype), backend=backend, seed=args.seed, steps=args.steps, lr=args.lr,
                  initial_step=initial_step, final_step=final_step, initial_checkpoint=initial,
                  accumulation=args.accumulate, block_loss_weights=block_loss_weights, fp16_skipped_updates=0,
                  evaluations=[])
    if args.checkpoint_every:
        report.update(checkpoint_every=args.checkpoint_every, checkpoint_sr_count=args.checkpoint_sr_count,
                      checkpoints=[])
        if args.sr_seed_start is not None:
            report["sr_seed_start"] = args.sr_seed_start
    write_json(report_path, report)
    codec = ActionCodec.from_pretrained(str(checkpoint)).to(device=device, dtype=torch.float32).eval()
    cache = args.out / "labels.npz"
    if parent_cache is None:
        labels = make_labels(codec, args.dataset, windows, setup["embodiment"], cache)
    else:
        shutil.copyfile(parent_cache, cache)
        if sha256(cache) != initial["labels_sha256"]:
            raise SystemExit("The source BAR label cache changed while being copied")
        with np.load(cache, allow_pickle=False) as saved:
            labels = {split: checked_tokens(saved[split], len(keys), spec) for split, keys in windows.splits.items()}
        print(f"Reused verified BAR labels from {parent_cache}", flush=True)
    report["labels_sha256"] = sha256(cache)
    processor = bar_processor(setup["vlm"]["snapshot"])
    model = bar_model(setup["vlm"]["snapshot"], device, dtype, backend, action_hidden_size=action_hidden_size,
                      train_vision_projector=setup["train_vision_projector"], spec=spec)
    if initial_weights is not None:
        restore_trainable(model, initial_weights)
    if args.checkpoint_sr_count:
        policy = ChunkPolicy(model, processor, codec, setup, device, dtype)
    params = [value for value in model.parameters() if value.requires_grad]
    report["action_hidden_size"] = model.action_expert.config.hidden_size
    report["trainable_parameters"] = sum(value.numel() for value in params)
    print(f"BAR action expert width {report['action_hidden_size']}, "
          f"{report['trainable_parameters']:,} trainable parameters", flush=True)
    optimizer = torch.optim.AdamW(params, lr=args.lr)
    scaler = torch.amp.GradScaler("cuda", init_scale=256, enabled=dtype == torch.float16)
    rng = np.random.default_rng(args.seed)
    train_count, val_count = (len(windows.splits[split]) for split in ("train", "valid"))
    val_indices = np.linspace(0, val_count - 1, min(args.val_windows, val_count), dtype=int)
    report["valid_windows"] = [windows.splits["valid"][index] for index in val_indices]
    write_json(report_path, report)

    best = float("inf")
    step, skipped = initial_step, 0
    batches_sha = hashlib.sha256()
    loss_name = "CE" if block_weights is None else "weighted CE"
    torch.cuda.reset_peak_memory_stats(device)
    training_started = time.monotonic()
    while step < final_step:
        optimizer.zero_grad(set_to_none=True)
        losses = []
        if skipped == 0:
            batch_indices = rng.integers(train_count, size=args.accumulate, dtype=np.int64)
        for index in batch_indices:
            loss = batch_loss(model, processor, windows, labels, "train", index, device, dtype, block_weights)
            scaler.scale(loss / args.accumulate).backward()
            losses.append(loss.detach())
        scaler.unscale_(optimizer)
        norm = torch.nn.utils.clip_grad_norm_(params, 1.0)
        if not torch.isfinite(norm):
            if not scaler.is_enabled() or skipped == 12:
                raise RuntimeError("BAR gradients are nonfinite")
            scaler.update(new_scale=scaler.get_scale() / 2)
            skipped += 1
            report["fp16_skipped_updates"] += 1
            print(f"Skipped FP16 update at step {step + 1}; scale={scaler.get_scale()}", flush=True)
            continue
        if not norm:
            raise RuntimeError("BAR received zero gradients")
        scaler.step(optimizer)
        scaler.update()
        batches_sha.update(batch_indices.astype("<i8", copy=False).tobytes())
        skipped = 0
        step += 1
        update = step - initial_step
        if update <= 4 or update % 20 == 0 or step == final_step:
            print(f"train {step}/{final_step}: {loss_name}={float(torch.stack(losses).mean()):.5f}, grad={float(norm):.4f}",
                  flush=True)
        if update == 200:
            print(f"BAR throughput: {update / (time.monotonic() - training_started):.3f} updates/s "
                  f"over the first {update} updates", flush=True)

        if update == min(4, args.steps):
            model.eval()
            _, prompts, images = windows.batch([windows.splits["valid"][val_indices[0]]])
            inputs = bar_inputs(processor, prompts, images, device, dtype)
            with torch.no_grad(), torch.autocast("cuda", dtype=dtype):
                generated = model.generate(**inputs, position_offset=POSITION_OFFSET, do_sample=False,
                                           check_finite_logits=True)
            decoded_actions(codec, checked_tokens(generated.cpu().numpy(), 1, spec), setup["embodiment"], spec)
            print(f"BAR smoke: generated {spec.tokens} tokens and decoded {spec.horizon} commands", flush=True)
            del generated, inputs
            model.train()
            model.vlm.vision_model.eval()

        milestone = args.checkpoint_every and (update % args.checkpoint_every == 0 or step == final_step)
        if milestone or update % args.eval_every == 0 or step == final_step:
            optimizer.zero_grad(set_to_none=True)
            model.eval()
            with torch.no_grad():
                ce = [batch_loss(model, processor, windows, labels, "valid", i, device, dtype) for i in val_indices]
            score = float(torch.stack(ce).mean())
            report["evaluations"].append(dict(step=step, valid_ce=score))
            print(f"valid {step}: CE={score:.5f}", flush=True)
            path = args.out / "bar_weights.pt"
            if milestone:
                checkpoint_dir = args.out / "checkpoints" / f"step_{step:06d}"
                checkpoint_dir.mkdir(parents=True)
                path = checkpoint_dir / path.name
            if milestone or score < best:
                save_trainable(model, path)
                record = dict(step=step, valid_ce=score, weights=str(path.relative_to(args.out)),
                              weights_sha256=sha256(path))
            if score < best:
                best = score
                report["best"] = record
            if milestone:
                snapshot_path = checkpoint_dir / "train.json"
                shutil.copyfile(cache, checkpoint_dir / cache.name)
                snapshot = dict(report, status="completed", final_step=step, steps=update,
                                best=dict(record, weights=path.name), train_batches_sha256=batches_sha.hexdigest(),
                                peak_allocated_gib=torch.cuda.max_memory_allocated(device) / 2**30)
                snapshot.pop("checkpoints")
                write_json(snapshot_path, snapshot)
                checkpoint_row = dict(record, run=str(checkpoint_dir.relative_to(args.out)))
                report["checkpoints"].append(checkpoint_row)
                print(f"Saved checkpoint at step {step} to {checkpoint_dir}", flush=True)
            write_json(report_path, report)
            if milestone and args.checkpoint_sr_count:
                sr_name = f"replay_bc{len(bank)}.json" if bc_sha is not None else f"replay_dev{len(bank)}.json"
                sr_path = checkpoint_dir / sr_name
                plan = evaluation_plan(bank, horizon, device, report["gpu"], record["weights_sha256"],
                                       snapshot_path, bc_sha, simulator_versions)
                with lock_output(sr_path):
                    result = checkpoint_sr(policy, setup["env_metadata"], bank, plan, sr_path, compare_bc=bc_sha is not None)
                checkpoint_row.update(successes=result["successes"], scenes=len(bank), success_rate=result["success_rate"],
                                      replay=str(sr_path.relative_to(args.out)))
                if bc_sha is None:
                    for start, episode in zip(bank, result["episodes"]):
                        start["state_sha256"] = episode["state_sha256"]
                    pair = ""
                else:
                    checkpoint_row.update(wins=result["wins"], losses=result["losses"])
                    pair = f", W/L {result['wins']}/{result['losses']}"
                write_json(report_path, report)
                print(f"Checkpoint {step}: SR {result['success_rate']:.1%} ({result['successes']}/{len(bank)}){pair}", flush=True)
            model.train()
            model.vlm.vision_model.eval()

    training_seconds = time.monotonic() - training_started
    report.update(status="completed", train_batches_sha256=batches_sha.hexdigest(), training_seconds=training_seconds,
                  updates_per_second=args.steps / training_seconds,
                  peak_allocated_gib=torch.cuda.max_memory_allocated(device) / 2**30)
    write_json(report_path, report)
    print(f"BAR throughput: {report['updates_per_second']:.3f} updates/s over {args.steps} updates", flush=True)
    print(f"Best BAR step {report['best']['step']}. Saved {report_path}", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--task", choices=TASK_ENVS, default="can")
    parser.add_argument("--codec-run", required=True, type=Path)
    parser.add_argument("--codec-replay", type=Path)
    parser.add_argument("--min-codec-retained-successes", type=int, default=16,
                        help="Required retained successes out of 20; Square pilots can override the default of 16")
    parser.add_argument("--dataset", type=Path)
    parser.add_argument("--manifest", type=Path)
    parser.add_argument("--base-fitcheck", type=Path, default=REPORTS / "bar_fitcheck/fitcheck.json")
    parser.add_argument("--vlm-snapshot", type=Path, help="Local copy of the VLM snapshot recorded by the fitcheck")
    parser.add_argument("--vlm-reference", type=Path, help="Can train.json with SHA-256 for every frozen VLM file")
    parser.add_argument("--out", type=Path)
    parser.add_argument("--init-from-run", type=Path, help="Warm-start from the best checkpoint of a completed BAR run")
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--steps", type=int, default=400, help="Number of optimizer updates in this run")
    parser.add_argument("--action-hidden-size", type=int,
                        help="Action expert width. Defaults to the parent width or half the VLM text width.")
    parser.add_argument("--orientation-encoding", choices=ORIENTATION_ENCODINGS,
                        help="End-effector orientation in the state prompt. Defaults to the parent or SciPy rotvec.")
    parser.add_argument("--state-prompt-format", choices=STATE_PROMPT_FORMATS,
                        help="Numeric serialization for proprioception. Defaults to the parent or legacy float32.")
    parser.add_argument("--train-vision-projector", action="store_true",
                        help="Train the VLM image-to-text projector alongside the BAR. Inherited on warm start.")
    parser.add_argument("--accumulate", type=int, default=4)
    parser.add_argument("--block-loss-weights", nargs="+", type=float, help="One CE weight per token block")
    parser.add_argument("--window-horizon", type=int, choices=(8, HORIZON),
                        help="Minimum actions remaining for a frame. Use 20 to match the RVQ baseline.")
    parser.add_argument("--include-tail-windows", action="store_true",
                        help="Lift ablation: include padded training tails and keep validation windows fixed")
    parser.add_argument("--eval-every", type=int, default=100)
    parser.add_argument("--val-windows", type=int, default=32)
    parser.add_argument("--checkpoint-every", type=int, default=0,
                        help="Save each interval and the final checkpoint, regardless of validation CE")
    parser.add_argument("--checkpoint-sr-count", type=int, default=0, help="Number of starts per SR evaluation")
    bank = parser.add_mutually_exclusive_group()
    bank.add_argument("--bc-report", type=Path, default=REPORTS / "bc_rnn_epoch50_dev50.json")
    bank.add_argument("--sr-seed-start", type=int, help="Evaluate fresh starts without a BC comparison report")
    parser.add_argument("--lr", type=float, default=1e-4)
    parser.add_argument("--seed", type=int, default=101)
    args = parser.parse_args()
    root, reports = task_paths(args.task)
    args.dataset = args.dataset or root / "full_image.hdf5"
    args.manifest = args.manifest or reports / "full_dataset.json"
    args.out = args.out or root / f"bar_{args.task}_pilot"
    args.profile = "v100"
    if args.task == "transport":
        parser.error("Two-arm Transport is available for visual conversion and the joint codec. The BAR observation interface is still single-arm.")
    if args.include_tail_windows and args.task != "lift":
        parser.error("The padded training-tail ablation is currently defined for Lift")
    if args.task != "can" and args.vlm_reference is None:
        parser.error("This task requires --vlm-reference with the verified Can VLM hashes")
    if not 0 <= args.min_codec_retained_successes <= 20:
        parser.error("Expected 0 to 20 retained codec successes")
    if args.task == "can" and args.min_codec_retained_successes != 16:
        parser.error("Can keeps its established codec gate of 16 successes")
    if (not args.device.startswith("cuda:") or min(args.steps, args.accumulate, args.eval_every, args.val_windows) < 1
            or not np.isfinite(args.lr) or args.lr <= 0):
        parser.error("Expected an explicit CUDA device and positive training settings")
    if args.action_hidden_size is not None and args.action_hidden_size < 1:
        parser.error("--action-hidden-size must be positive")
    if any(not np.isfinite(weight) or weight <= 0 for weight in (args.block_loss_weights or [])):
        parser.error("Block loss weights must be positive and finite")
    if min(args.checkpoint_every, args.checkpoint_sr_count) < 0 or (args.checkpoint_sr_count and not args.checkpoint_every):
        parser.error("Checkpoint settings must be nonnegative, and SR evaluation requires --checkpoint-every")
    if args.sr_seed_start is not None and (
        not args.checkpoint_sr_count or not 0 <= args.sr_seed_start <= 2**32 - args.checkpoint_sr_count
    ):
        parser.error("--sr-seed-start requires a positive SR count and uint32 seeds")
    if args.codec_replay is None:
        args.codec_replay = args.codec_run / "replay_valid.json"
    with lock_output(args.out / "train.json"):
        train(args)


if __name__ == "__main__":
    main()
