"""Train the project's ActionCodec on audited PiPER joint targets."""

from argparse import ArgumentParser
from dataclasses import asdict
import json
from pathlib import Path
import sys

import h5py
import numpy as np
import torch

from .data import EXECUTE, HORIZON, SCHEMA, Windows, sha256_file, target_window, write_new_json
from .tracking import TrainingCurves
from .schedule import Budget, Validation, load_budget


def actions_only(windows, *, include_observations=False):
    targets, masks, observations = [], [], []
    for entry in windows.episodes:
        with h5py.File(windows.root / entry["file"], "r") as file:
            actions = file["action"][:, 7:]
            if include_observations:
                observations.extend(file["observations/qpos"][::windows.stride, 7:])
        for start in range(0, len(actions), windows.stride):
            target, mask = target_window(actions, start)
            targets.append(target)
            masks.append(mask)
    samples = np.stack(targets), np.stack(masks)
    return (*samples, np.stack(observations)) if include_observations else samples


def fit_action_scale(values):
    lower, upper = values.min(axis=0), values.max(axis=0)
    center, scale = (lower + upper) / 2, (upper - lower) / 2
    # A constant axis becomes zero on train and remains an invertible affine map.
    return center, np.where(scale > 0, scale, np.float32(1))


def normalize(target, valid, center, scale):
    return np.where(valid[..., None], (target - center) / scale, np.float32(0))


def check_padding(codec, target, valid):
    changed = torch.where(valid[..., None], target, torch.full_like(target, 9.0))
    with torch.no_grad():
        actual = codec._encode(target, padding_mask=valid)
        alternative = codec._encode(changed, padding_mask=valid)
    torch.testing.assert_close(actual, alternative, atol=1e-5, rtol=1e-5)


def reconstruction_metrics(absolute_error, square_error, total):
    return dict(valid_prefix_commands=total,
                prefix_mae=(absolute_error / total).tolist() if total else None,
                prefix_rmse=np.sqrt(square_error / total).tolist() if total else None)


@torch.no_grad()
def evaluate(codec, target, valid, scale, batch_size, *, raw=None, observations=None, motion_rad=0.01):
    codec.eval()
    sums = {}

    def collect(name, residual):
        absolute, square, total = sums.get(name, (np.zeros(7), np.zeros(7), 0))
        sums[name] = (absolute + np.abs(residual).sum(0),
                      square + np.square(residual).sum(0), total + len(residual))

    diagnostics = raw is not None and observations is not None
    if (raw is None) != (observations is None):
        raise ValueError("Supply raw targets and observations together for hold and motion analysis")
    codes = [set() for _ in range(codec.config.n_quantizers)]
    for index, (batch, mask) in enumerate(zip(target.split(batch_size), valid.split(batch_size), strict=True)):
        latent = codec._encode(batch, padding_mask=mask)
        quantized, tokens, _, _ = codec._quantize(latent, return_perplexity=False)
        output, _ = codec._decode(quantized)
        prefix_mask = mask[:, :EXECUTE]
        residual = (output - batch)[:, :EXECUTE][prefix_mask].cpu().numpy() * scale
        collect("codec", residual)
        if diagnostics:
            section = slice(index * batch_size, index * batch_size + len(batch))
            truth = raw[section, :EXECUTE]
            state = observations[section, None]
            previous = np.concatenate((state, truth[:, :-1]), axis=1)
            valid_numpy = prefix_mask.cpu().numpy()
            moving = (np.abs(truth[..., :6] - previous[..., :6]).max(axis=-1) > motion_rad)
            hold_error = np.broadcast_to(state, truth.shape) - truth
            collect("hold", hold_error[valid_numpy])
            collect("moving_codec", residual[moving[valid_numpy]])
            collect("moving_hold", hold_error[valid_numpy & moving])
        for stage, observed in enumerate(codes):
            observed.update(tokens[..., stage].cpu().reshape(-1).tolist())
    result = reconstruction_metrics(*sums.pop("codec"))
    result["unique_codes"] = [len(observed) for observed in codes]
    result.update({name: reconstruction_metrics(*totals) for name, totals in sums.items()})
    return result


def train(args):
    split = json.loads(args.split.read_text())
    with TrainingCurves(args.out, "codec", split["task"], args.seed, config_path=args.wandb_config) as curves:
        train_codec(args, split, curves)


def train_codec(args, split, curves):
    budget = load_budget(args.schedule or args.out.parent / "codec_schedule.json", Budget(args.steps, args.eval_every))
    if args.batch_size < 1 or args.lr <= 0:
        raise ValueError("Training steps, batch size, evaluation frequency and LR must be positive")
    if split.get("role") == "smoke" and not args.smoke:
        raise ValueError("Use --smoke for a split created from a partial dataset")
    windows = {name: Windows(args.root, split, name, stride=stride)
               for name, stride in (("train", 1), ("dev", EXECUTE))}
    device = torch.device(args.device)
    if device.type == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA is unavailable")
    sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "third_party/actioncodec"))
    from actioncodec import ActionCodec, ActionCodecConfig

    torch.manual_seed(args.seed)
    sampler = np.random.default_rng(args.seed)
    raw_train, train_mask = actions_only(windows["train"])
    raw_dev, dev_mask = actions_only(windows["dev"])
    center, scale = fit_action_scale(raw_train[train_mask])
    targets = torch.from_numpy(normalize(raw_train, train_mask, center, scale)).to(device)
    masks = torch.from_numpy(train_mask).to(device)
    dev_targets = torch.from_numpy(normalize(raw_dev, dev_mask, center, scale)).to(device)
    dev_masks = torch.from_numpy(dev_mask).to(device)

    # Production defaults match the existing three blocks of 16 tokens.
    vocab = 64 if args.smoke else 2048
    config = ActionCodecConfig(embodiment_config={"piper_right_30hz": {
        "action_dim": 7, "freq": 30, "duration": HORIZON / 30}},
        n_tokens=48, n_quantizers=3, vq_type="rvq", vq_codebook_size=vocab,
        vq_quantizer_dropout=0, vq_threshold_ema_dead_code=0.1)
    codec = ActionCodec(config).to(device)
    padding_index = int(np.flatnonzero(~train_mask.all(axis=1))[0])
    check_padding(codec.eval(), targets[padding_index:padding_index + 1], masks[padding_index:padding_index + 1])
    codec.train()
    init_count = min(len(targets), 4 * vocab // 16)
    indices = torch.as_tensor(sampler.choice(len(targets), init_count, replace=False), device=device)
    with torch.no_grad():
        codec._quantize(codec._encode(targets[indices], padding_mask=masks[indices]), return_perplexity=False)
    optimizer = torch.optim.AdamW(codec.parameters(), lr=args.lr)
    args.out.mkdir(parents=True, exist_ok=False)
    report = dict(schema=SCHEMA, task=split["task"], split_sha256=sha256_file(args.split),
                  role="smoke" if args.smoke else "pilot" if args.pilot else "training",
                  horizon=HORIZON, execute=EXECUTE,
                  action="absolute_right_joints_and_measured_width", units=["rad"] * 6 + ["m"],
                  center=center.tolist(), scale=scale.tolist(), device=str(device),
                  seed=args.seed, steps=budget.steps, budget=asdict(budget), batch_size=args.batch_size, lr=args.lr,
                  vocab=vocab, codebook_init_windows=init_count, evaluations=[])
    write_new_json(args.out / "config.json", report)
    validation = Validation(budget)
    print(f"Codec budget: {asdict(budget)}", flush=True)
    for step in range(1, budget.steps + 1):
        codec.train()
        idx = torch.as_tensor(sampler.integers(len(targets), size=args.batch_size), device=device)
        batch, valid = targets[idx], masks[idx]
        optimizer.zero_grad(set_to_none=True)
        latent = codec._encode(batch, padding_mask=valid)
        quantized, _, _, commitment = codec._quantize(latent, return_perplexity=False)
        output, _ = codec._decode(quantized)
        if output.shape != batch.shape:
            raise RuntimeError(f"Codec output {output.shape} differs from target {batch.shape}")
        reconstruction = (output[valid] - batch[valid]).square().mean()
        loss = reconstruction + commitment
        if not torch.isfinite(loss):
            raise RuntimeError(f"Nonfinite codec loss at update {step}")
        loss.backward()
        grad_norm = torch.nn.utils.clip_grad_norm_(codec.parameters(), 1, error_if_nonfinite=True)
        optimizer.step()
        evaluate_now = budget.due(step)
        if not evaluate_now and step != 1 and step % curves.every != 0:
            continue
        curve_metrics = {"train/loss": float(loss.detach()), "train/reconstruction_mse": float(reconstruction.detach()),
                         "train/commitment": float(commitment.detach()), "train/grad_norm": float(grad_norm),
                         "train/lr": optimizer.param_groups[0]["lr"]}
        if not evaluate_now:
            curves.log(step, curve_metrics)
            continue
        metrics = evaluate(codec, dev_targets, dev_masks, scale, args.batch_size)
        curve_metrics.update({
            "dev/prefix_joint_mae_rad": float(np.mean(metrics["prefix_mae"][:6])),
            "dev/prefix_joint_rmse_rad": float(np.mean(metrics["prefix_rmse"][:6])),
            "dev/prefix_grip_width_mae_mm": 1000 * metrics["prefix_mae"][6],
            **{f"dev/codes_used_rvq_{i}": count for i, count in enumerate(metrics["unique_codes"], 1)},
        })
        curves.log(step, curve_metrics)
        record = dict(step=step, train_loss=float(loss.detach()), **metrics)
        report["evaluations"].append(record)
        print(json.dumps(record), flush=True)
        improved, plateau = validation.update(step, float(np.mean(metrics["prefix_rmse"][:6])))
        final = plateau or step == budget.steps
        if improved or final:
            checkpoint = args.out / f"step_{step:06d}"
            codec.save_pretrained(checkpoint, safe_serialization=True)
            torch.save(dict(step=step, optimizer=optimizer.state_dict(),
                            sampler=sampler.bit_generator.state, cpu_rng=torch.get_rng_state(),
                            cuda_rng=torch.cuda.get_rng_state(device) if device.type == "cuda" else None),
                       checkpoint / "training_state.pt")
            record["weights_sha256"] = sha256_file(checkpoint / "model.safetensors")
            record["config_sha256"] = sha256_file(checkpoint / "config.json")
            record["checkpoint"] = checkpoint.name
            if improved:
                report["best_step"] = step
            if final:
                clone = ActionCodec.from_pretrained(checkpoint, local_files_only=True).to(device).eval()
                reloaded = evaluate(clone, dev_targets[:1], dev_masks[:1], scale, 1)
                original = evaluate(codec, dev_targets[:1], dev_masks[:1], scale, 1)
                if reloaded != original:
                    raise RuntimeError("Reload changed the fixed development example")
                report["reload_verified"] = True
        write_new_json(args.out / f"eval_{step:06d}.json", record)
        if final:
            report.update(last_step=step, stop_reason="validation_plateau" if plateau else "budget_reached")
            break
    write_new_json(args.out / "train.json", report)


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("split", type=Path)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--steps", type=int, required=True)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--eval-every", type=int, default=500)
    parser.add_argument("--schedule", type=Path, help="JSON training budget (default: codec_schedule.json beside the run)")
    parser.add_argument("--seed", type=int, default=101)
    parser.add_argument("--lr", type=float, default=1e-4)
    parser.add_argument("--wandb-config", type=Path, help="JSON settings (default: wandb.json beside the run)")
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--smoke", action="store_true", help="Use a small codebook for development")
    mode.add_argument("--pilot", action="store_true", help="Use a full codebook for an engineering check")
    train(parser.parse_args())


if __name__ == "__main__":
    main()
