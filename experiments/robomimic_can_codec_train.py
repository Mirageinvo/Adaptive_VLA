#!/usr/bin/env python3
"""Train or warm-start a robomimic ActionCodec using recorded commands."""

import argparse
from pathlib import Path
import random
import sys

import numpy as np

from robomimic_tasks import TASKS, task_paths
from robomimic_actions import (
    CODEC_SPECS, DEFAULT_ACTION_SPEC, DIM, EXECUTE, HORIZON, action_spec, padded_action_windows,
)
from robomimic_bar_fitcheck import CODEC, checked_tokens, decoded_actions
from robomimic_can_codec_eval import codec_dev_scenes, codec_weight_hashes, load_trained_codec, reconstruct, summarize
from robomimic_can_replay import (
    CAN_SHA256, ROOT, SQUARE_ROOT, SQUARE_SHA256, TASK_ENVS, checked_source, episode, lock_output, raw_replay,
    sha256, source_splits, write_json,
)


def action_windows(demos, names, stride, horizon=HORIZON, *, dimension=DIM):
    windows, masks = [], []
    for name in names:
        padded, valid = padded_action_windows(demos[name]["actions"][:], horizon, stride, dimension=dimension)
        windows.append(padded)
        masks.append(valid)
    return np.concatenate(windows), np.concatenate(masks)


def prefix_arm_mse(residual, valid):
    """Measure drift in normalized OSC commands over the executed prefix."""
    prefix_valid = valid[:, :EXECUTE]
    axes = [i for i in range(residual.shape[-1]) if i % DIM != DIM - 1]
    arm_error = residual[:, :EXECUTE, axes]
    accumulated = (arm_error * prefix_valid[..., None]).cumsum(dim=1)
    steps = prefix_valid.cumsum(dim=1).clamp_min(1)
    # Divide squared error by prefix length so uncorrelated errors do not grow in scale.
    squared = accumulated.square() / steps[..., None]
    return (squared * prefix_valid[..., None]).sum() / (arm_error.shape[-1] * prefix_valid.sum())


def update(codec, optimizer, targets, valid, prefix_arm_loss_weight=0.0):
    import torch

    optimizer.zero_grad(set_to_none=True)
    latent = codec._encode(targets, padding_mask=valid)
    quantized, _, _, commitment = codec._quantize(latent, return_perplexity=False)
    prediction, _ = codec._decode(quantized)
    residual = prediction - targets
    reconstruction = (residual.square() * valid[..., None]).sum() / (targets.shape[-1] * valid.sum())
    loss = reconstruction + commitment
    prefix_loss = None
    if prefix_arm_loss_weight:
        prefix_loss = prefix_arm_mse(residual, valid)
        loss = loss + prefix_arm_loss_weight * prefix_loss
    if not torch.isfinite(loss):
        raise RuntimeError("Nonfinite ActionCodec loss")
    loss.backward()
    grad = torch.nn.utils.clip_grad_norm_(codec.parameters(), 1.0, error_if_nonfinite=True)
    optimizer.step()
    return reconstruction.detach(), commitment.detach(), grad, None if prefix_loss is None else prefix_loss.detach()


def dev_metrics(codec, windows, masks, batch_size, spec=DEFAULT_ACTION_SPEC):
    import torch

    codec.eval()
    errors, codes, signs = [], [], []
    for start in range(0, len(windows), batch_size):
        actions = windows[start:start + batch_size]
        valid = masks[start:start + batch_size]
        labels = checked_tokens(codec.encode(actions, embodiment_ids=0, padding_mask=valid), len(actions), spec)
        reconstructed = decoded_actions(codec, labels, embodiment=0, spec=spec)
        codes.append(labels.reshape(-1, spec.blocks, spec.block_size).transpose(1, 0, 2).reshape(spec.blocks, -1))
        signs.append((np.sign(reconstructed[:, :EXECUTE, spec.grippers]) ==
                      np.sign(actions[:, :EXECUTE, spec.grippers]))[valid[:, :EXECUTE]])
        errors.append(reconstructed - actions)
    error = np.concatenate(errors)
    executed = error[:, :EXECUTE][masks[:, :EXECUTE]]
    xyz = [i for i in range(spec.action_dim) if i % DIM < 3]
    fingers = np.concatenate(signs)
    metrics = dict(rmse_8=float(np.sqrt(np.square(executed).mean())),
                   rmse_xyz_8=float(np.sqrt(np.square(executed[:, xyz]).mean())),
                   rmse_per_axis_8=np.sqrt(np.square(executed).mean(axis=0)).tolist(),
                   prefix_arm_rmse_8=float(prefix_arm_mse(torch.from_numpy(error), torch.from_numpy(masks)).sqrt()),
                   unique_tokens_by_stage=[len(np.unique(row)) for row in np.concatenate(codes, axis=1)],
                   gripper_sign_accuracy_8=float(fingers.mean()))
    if spec.action_dim != DIM:
        metrics["gripper_sign_accuracy_8_by_arm"] = fingers.mean(axis=0).tolist()
    if spec.horizon != EXECUTE:
        metrics[f"rmse_{spec.horizon}"] = float(np.sqrt(np.square(error[masks]).mean()))
    return metrics


def dev_replay(codec, env_meta, scenes, raw, seed, device, spec=DEFAULT_ACTION_SPEC):
    import torch

    python_rng, numpy_rng = random.getstate(), np.random.get_state()
    try:
        with torch.random.fork_rng(devices=[device.index] if device.type == "cuda" else []), torch.no_grad():
            rows = []
            for name, (actions, states, initial) in scenes.items():
                if name not in raw:
                    raw[name] = raw_replay(env_meta, actions, states, initial, seed, 1e-6)
                decoded = reconstruct(codec, actions, embodiment=0, spec=spec)
                outcome = raw_replay(env_meta, decoded, states, initial, seed, 1e-6)
                rows.append(dict(demo=name, raw=raw[name], decoded=outcome))
    finally:
        random.setstate(python_rng)
        np.random.set_state(numpy_rng)
    summary = summarize(rows)
    if not summary["raw_successes"]:
        raise RuntimeError("No raw development demonstrations succeeded in replay")
    return dict(summary=summary, episodes=rows)


def train(args):
    import torch

    report_path = args.out / "train.json"
    if report_path.exists():
        raise SystemExit(f"{report_path}: use a fresh output directory for a new training run")
    torch.manual_seed(args.seed)
    device = torch.device(args.device)
    if device.type == "cuda":
        if not torch.cuda.is_available():
            raise SystemExit("CUDA is unavailable in the robomimic environment")
        torch.cuda.set_device(device)

    task = TASKS[args.task]
    spec = CODEC_SPECS[args.codec_profile or ("rvq20_two_arm" if task.action_dim != DIM else "rvq20")]
    parent = None
    with checked_source(args.source, args.source_sha256, args.task) as (source, env_meta, digest):
        if env_meta["env_kwargs"]["control_freq"] != 20:
            raise SystemExit("Expected the 20 Hz action contract")
        split, split_source = source_splits(source, args.split_seed)
        dev = codec_dev_scenes(args.task, split["train"], args.split_seed)
        if not set(dev) <= set(split["train"]):
            raise SystemExit("The eight dev scenes must belong to the source train split")
        fit_names = [name for name in split["train"] if name not in dev]
        if not fit_names:
            raise SystemExit("No fitting scenes remain after excluding dev")
        if args.init_from_run is not None:
            parent, checkpoint = load_trained_codec(args.init_from_run, digest)
            parent_spec = action_spec(parent)
            if args.codec_profile is not None and parent_spec != spec:
                raise SystemExit("Codec continuation requires the same action spec")
            spec = parent_spec
        if spec.action_dim != task.action_dim:
            raise SystemExit("The codec action width must match the Robomimic task")
        fit_windows, fit_masks = action_windows(source["data"], fit_names, stride=1, horizon=spec.horizon,
                                               dimension=spec.action_dim)
        dev_windows, dev_masks = action_windows(source["data"], dev, stride=EXECUTE, horizon=spec.horizon,
                                               dimension=spec.action_dim)
        if args.replay_every:
            dev_scenes = {name: episode(source["data"], name, action_dim=spec.action_dim) for name in dev}
    fit_targets = torch.from_numpy(fit_windows).to(device)
    fit_valid = torch.from_numpy(fit_masks).to(device)

    sys.path.insert(0, str(CODEC))
    from actioncodec import ActionCodec, ActionCodecConfig

    initial = None
    initial_step = 0
    init_count = 0
    if parent is None:
        config = ActionCodecConfig(
            embodiment_config={f"{args.task}_ph_20hz": dict(action_dim=spec.action_dim, freq=20,
                                                          duration=spec.horizon / 20)},
            n_tokens=spec.tokens, n_quantizers=spec.blocks, vq_type="vq" if spec.blocks == 1 else "rvq",
            vq_codebook_size=spec.vocab,
            vq_quantizer_dropout=0, vq_threshold_ema_dead_code=0.1,
        )
        codec = ActionCodec(config).to(device)
        sampler = np.random.default_rng(args.seed)
        # Initialize with more latent vectors than entries in a codebook.
        init_count = min(len(fit_windows), 4 * spec.vocab // spec.block_size)
        init_indices = torch.as_tensor(sampler.choice(len(fit_windows), init_count, replace=False), device=device)
        with torch.no_grad():
            latent = codec._encode(fit_targets[init_indices], padding_mask=fit_valid[init_indices])
            codec._quantize(latent, return_perplexity=False)
    else:
        if (parent["embodiment"] != 0 or parent["split_seed"] != args.split_seed
                or parent["train"] != fit_names or parent["dev"] != dev
                or parent["validation"] != split["valid"]):
            raise SystemExit("The initial codec must use the same scene split and embodiment")
        codec = ActionCodec.from_pretrained(str(checkpoint)).to(device=device, dtype=torch.float32)
        quantizers = (codec.vq,) if spec.blocks == 1 else codec.vq.quantizers
        if not all(q.inited.item() for q in quantizers):
            raise SystemExit("The initial codec has uninitialized codebooks")
        initial = parent["codec"]
        initial_step = initial["step"]
        sampler = np.random.default_rng([args.seed, initial_step])
        print(f"Warm start from {checkpoint} at step {initial_step}; optimizer initialized anew", flush=True)

    codec.train()
    optimizer = torch.optim.AdamW(codec.parameters(), lr=args.lr)
    final_step = initial_step + args.steps
    metric = "dev_retained_successes_then_rmse_xyz_8" if args.replay_every else "dev_rmse_8"
    report = dict(status="incomplete", task=args.task, source_sha256=digest, action_contract=spec.contract,
                  action_spec=spec.as_dict(), horizon=spec.horizon, execute=spec.execute,
                  embodiment=0, seed=args.seed, split_seed=args.split_seed, split_source=split_source,
                  fit=fit_names, dev=dev, validation=split["valid"], fit_windows=len(fit_windows),
                  dev_windows=len(dev_windows), codebook_init_windows=init_count, device=str(device),
                  batch_size=args.batch_size, steps=args.steps, initial_step=initial_step, final_step=final_step,
                  initial_checkpoint=initial,
                  lr=args.lr, prefix_arm_loss_weight=args.prefix_arm_loss_weight, selection_metric=metric, evaluations=[])
    if args.replay_every:
        report.update(replay_every=args.replay_every, replay_seed=args.replay_seed)
    write_json(report_path, report)
    print(f"{args.task} codec: {len(fit_names)} train scenes, {len(dev)} dev scenes, {len(fit_windows)} train windows", flush=True)

    best_score = None
    raw = {}
    for update_number in range(1, args.steps + 1):
        step = initial_step + update_number
        indices = sampler.choice(len(fit_windows), args.batch_size, replace=len(fit_windows) < args.batch_size)
        indices = torch.as_tensor(indices, device=device)
        recon, commitment, grad, prefix_loss = update(
            codec, optimizer, fit_targets[indices], fit_valid[indices], args.prefix_arm_loss_weight,
        )
        if update_number == 1 or update_number % 100 == 0 or step == final_step:
            prefix_log = f", prefix_arm_MSE={float(prefix_loss):.6f}" if prefix_loss is not None else ""
            print(f"train {step}/{final_step}: MSE={float(recon):.6f}, commitment={float(commitment):.6f}, "
                  f"grad={float(grad):.4f}{prefix_log}", flush=True)
        candidate = args.replay_every and (update_number % args.replay_every == 0 or step == final_step)
        if candidate or update_number % args.eval_every == 0 or step == final_step:
            metrics = dev_metrics(codec, dev_windows, dev_masks, args.batch_size, spec)
            record = dict(step=step, **metrics)
            report["evaluations"].append(record)
            print(f"dev {step}: RMSE8={metrics['rmse_8']:.5f}, xyz={metrics['rmse_xyz_8']:.5f}, "
                  f"prefix_arm={metrics['prefix_arm_rmse_8']:.5f}, "
                  f"tokens={metrics['unique_tokens_by_stage']}", flush=True)
            if candidate:
                replay = dev_replay(codec, env_meta, dev_scenes, raw, args.replay_seed, device, spec)
                summary = replay["summary"]
                record["dev_replay"] = replay
                score = (-summary["retained_successes"], metrics["rmse_xyz_8"])
                print(f"dev replay {step}: retained {summary['retained_successes']}/{summary['raw_successes']} "
                      f"raw successes on {summary['count']} scenes", flush=True)
            else:
                score = (metrics["rmse_8"],)
            eligible = candidate or not args.replay_every
            is_best = eligible and (best_score is None or score < best_score)
            if candidate or is_best:
                checkpoint = args.out / f"step_{step:06d}"
                codec.save_pretrained(checkpoint, safe_serialization=True)
                record.update(checkpoint=checkpoint.name, config_sha256=sha256(checkpoint / "config.json"),
                              weights_sha256=codec_weight_hashes(checkpoint))
            if is_best:
                best_score = score
                report["best"] = record
            write_json(report_path, report)
            codec.train()

    if "best" not in report:
        raise RuntimeError("No finite development checkpoint was produced")
    report["status"] = "completed"
    write_json(report_path, report)
    print(f"Best checkpoint {args.out / report['best']['checkpoint']}. Saved {report_path}", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--task", choices=TASK_ENVS, default="can")
    parser.add_argument("--source", type=Path)
    parser.add_argument("--source-sha256")
    parser.add_argument("--out", type=Path)
    parser.add_argument("--codec-profile", choices=CODEC_SPECS,
                        help="Action codec shape. Defaults to the parent or rvq20.")
    parser.add_argument("--init-from-run", type=Path, help="Warm-start from the best checkpoint of a completed codec run")
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--batch-size", type=int, default=128)
    parser.add_argument("--steps", type=int, default=2000, help="Number of optimizer updates in this run")
    parser.add_argument("--eval-every", type=int, default=250)
    parser.add_argument("--replay-every", type=int, default=0,
                        help="Save periodic candidates and select by dev replay, including the final step")
    parser.add_argument("--replay-seed", type=int, default=101)
    parser.add_argument("--lr", type=float, default=3e-4)
    parser.add_argument("--prefix-arm-loss-weight", type=float, default=0.0,
                        help="Weight of accumulated translation and rotation error in the executed prefix")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--split-seed", type=int, default=101)
    args = parser.parse_args()
    root, _ = task_paths(args.task)
    args.source = args.source or root / "source/demo_v15.hdf5"
    args.source_sha256 = args.source_sha256 or TASKS[args.task].source_sha256
    args.out = args.out or root / (f"codec_{args.task}_vq8_s0" if args.codec_profile == "vq8" else f"codec_{args.task}_s0")
    if min(args.steps, args.eval_every, args.batch_size) < 1 or not np.isfinite(args.lr) or args.lr <= 0:
        parser.error("Expected positive steps, evaluation interval, batch size and learning rate")
    if not np.isfinite(args.prefix_arm_loss_weight) or args.prefix_arm_loss_weight < 0:
        parser.error("Expected a finite nonnegative prefix arm loss weight")
    if args.replay_every < 0 or not 0 <= args.replay_seed < 2**32:
        parser.error("Expected a nonnegative replay interval and a uint32 seed")
    with lock_output(args.out / "train.json"):
        train(args)


if __name__ == "__main__":
    main()
