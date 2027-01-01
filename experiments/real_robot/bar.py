"""A supervised BAR pilot for PiPER, using a trained robot-specific ActionCodec."""

from argparse import ArgumentParser
from contextlib import nullcontext
from dataclasses import asdict
import json
from pathlib import Path
import random
import sys
from time import perf_counter

import h5py
import numpy as np
import torch

from .data import EXECUTE, HORIZON, MODEL_CONTRACT, PROPRIO_DIM, RIGHT_SLICE, SCHEMA, Windows, sha256_file
from .codec import fit_action_scale, normalize
from .policy import checked_affine, prepare_bar_observation
from .resume import (atomic_json, best_path, load_training_state, publish_weights,
                     release_superseded_best, restore_training_state, restore_validation,
                     restore_weights, save_best, save_training_state,
                     save_weights, training_directory, validation_state, verify_config)
from .schedule import Budget, Validation, load_budget
from .tracking import TrainingCurves
from .verify_codec import load_verified_best


def state_stats(windows):
    states = []
    if windows.partition != "train":
        raise ValueError("State normalization must be fitted on the frozen training partition")
    for entry in windows.episodes:
        with h5py.File(windows.root / entry["file"], "r") as file:
            channel_array = file["observations/qpos"]
            if channel_array.shape != (entry["rows"], PROPRIO_DIM * 2):
                raise ValueError("Invalid raw PiPER observation shape")
            states.append(channel_array[:, RIGHT_SLICE])
    values = np.concatenate(states)
    if not np.isfinite(values).all():
        raise ValueError("Invalid right-arm observations in the frozen training partition")
    return fit_action_scale(values)


def load_legacy_bar(run, expected):
    """Verify a legacy BAR as an initialization source, never as a 7D model."""
    report_path, weights = run / "train.json", run / "bar_weights.pt"
    report = json.loads(report_path.read_text())
    if (report.get("schema") != SCHEMA or report.get("reload_verified") is not True
            or report.get("run_role", "selected_final") != "selected_final"
            or any(report.get(key) != value for key, value in expected.items())
            or report.get("weights_sha256") != sha256_file(weights)):
        raise ValueError("Legacy BAR initializer differs from the frozen build or dataset")
    checked_affine(report["state_center"], report["state_scale"], PROPRIO_DIM * 2)
    return report, weights


@torch.no_grad()
def codec_labels(codec, samples, action_center, action_scale):
    target = np.stack([sample["target"] for sample in samples])
    valid = np.stack([sample["valid"] for sample in samples])
    labels = np.asarray(codec.encode(normalize(target, valid, action_center, action_scale),
                                     embodiment_ids=0, padding_mask=valid))
    if labels.shape != (len(samples), 48) or labels.dtype.kind not in "iu":
        raise ValueError("Expected three blocks of 16 integer RVQ codes")
    if np.any(labels < 0) or np.any(labels >= codec.config.vq_codebook_size):
        raise ValueError("RVQ code outside the codec vocabulary")
    return labels


def decode_bar(codec, labels, action_center, action_scale):
    center, scale = checked_affine(action_center, action_scale, 7)
    actions, mask = codec.decode(labels, embodiment_ids=0)
    if (actions.shape != (len(labels), HORIZON, 7) or mask.shape != (len(labels), HORIZON)
            or not mask.all() or not np.isfinite(actions).all()):
        raise ValueError("Invalid PiPER action chunk from ActionCodec")
    return actions * scale + center


@torch.no_grad()
def bar_plan(model, processor, codec, sample, center, scale, action_center, action_scale, device, dtype):
    from robomimic_bar_fitcheck import POSITION_OFFSET, bar_inputs

    prompt, pictures = prepare_bar_observation(sample, center, scale)
    inputs = bar_inputs(processor, [prompt], [pictures], device, dtype)
    mixed = torch.autocast("cuda", dtype=dtype) if device.type == "cuda" and dtype != torch.float32 else nullcontext()
    with mixed:
        tokens = model.generate(**inputs, position_offset=POSITION_OFFSET, do_sample=False, check_finite_logits=True)
    return decode_bar(codec, tokens.cpu().numpy(), action_center, action_scale)[0]


@torch.no_grad()
def validate_bar(model, processor, codec, windows, indices, center, scale,
                 action_center, action_scale, device, dtype):
    model.eval()
    residuals, losses, latency = [], [], []
    for i in indices:
        row = windows[i]
        losses.append(float(batch_loss(model, processor, codec, [row], center, scale,
                                       action_center, action_scale, device, dtype)))
        if device.type == "cuda":
            torch.cuda.synchronize(device)
        started = perf_counter()
        plan = bar_plan(model, processor, codec, row, center, scale,
                        action_center, action_scale, device, dtype)
        latency.append((perf_counter() - started) * 1000)
        residuals.append((plan - row["target"])[:EXECUTE][row["valid"][:EXECUTE]])
    errors = np.concatenate(residuals)
    return dict(dev_loss=float(np.mean(losses)), dev_count=len(losses), reload_probe=losses[0],
                dev_prefix_mae=np.abs(errors).mean(axis=0).tolist(),
                dev_prefix_rmse=np.sqrt(np.square(errors).mean(axis=0)).tolist(),
                dev_pilot_latency_ms=np.percentile(latency, [50, 95]).tolist())


def batch_loss(model, processor, codec, samples, center, scale, action_center, action_scale, device, dtype):
    from robomimic_bar_fitcheck import bar_inputs

    prompts, pictures = zip(*(prepare_bar_observation(row, center, scale) for row in samples), strict=True)
    inputs = bar_inputs(processor, list(prompts), list(pictures), device, dtype)
    labels = torch.as_tensor(codec_labels(codec, samples, action_center, action_scale), device=device)
    mixed = torch.autocast("cuda", dtype=dtype) if device.type == "cuda" and dtype != torch.float32 else nullcontext()
    with mixed:
        output = model(**inputs, labels=labels, return_dict=True, random_position_offset=False)
    if (output.logits.shape != (len(samples), 48, codec.config.vq_codebook_size)
            or not torch.isfinite(output.loss)):
        raise RuntimeError("Invalid BAR logits or nonfinite loss")
    return output.loss


def train(args):
    split = json.loads(args.split.read_text())
    with training_directory(args.out, resume=args.resume), \
            TrainingCurves(args.out, "bar", split["task"], args.seed, config_path=args.wandb_config) as curves:
        train_bar(args, split, curves)


def train_bar(args, split, curves):
    from robomimic_bar_fitcheck import CODEC, bar_model, bar_processor, snapshot_file_hashes

    if args.schedule is not None and not args.schedule.is_file():
        raise FileNotFoundError(args.schedule)
    budget = load_budget(args.schedule or args.out.parent / "bar_schedule.json", Budget(args.steps, args.eval_every))
    smoke = getattr(args, "smoke", False)
    if smoke and budget.steps > 20:
        raise ValueError("The BAR smoke run is limited to 20 updates")
    if min(args.batch_size, args.accumulation, args.dev_batches) < 1 or args.lr <= 0:
        raise ValueError("Positive counts and learning rate are required")
    device = torch.device(args.device)
    if device.type == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA is unavailable")
    dtype = torch.bfloat16 if device.type == "cuda" else torch.float32
    torch.manual_seed(args.seed)
    random.seed(args.seed)
    sampler = np.random.default_rng(args.seed)
    report, codec_path, codec_config_hash, codec_weights_hash = load_verified_best(args.codec_run, args.split)
    if report["vocab"] != 2048 or report["role"] != "training" or not report["reload_verified"]:
        raise ValueError("Use a reloaded, full-vocabulary PiPER codec trained on the same split")

    sys.path.insert(0, str(CODEC))
    from actioncodec import ActionCodec

    codec = ActionCodec.from_pretrained(codec_path, local_files_only=True).to(device).eval()
    root = args.root
    windows = Windows(root, split, "train")
    development = Windows(root, split, "dev", stride=EXECUTE)
    center, scale = state_stats(windows)
    action_center = np.array(report["center"], dtype=np.float32)
    action_scale = np.array(report["scale"], dtype=np.float32)
    processor = bar_processor(args.base)
    model = bar_model(args.base, device, dtype, "eager")
    active = {key: p for key, p in model.named_parameters() if p.requires_grad}
    source_files = snapshot_file_hashes(args.base)
    init_run = getattr(args, "init_bar_run", None)
    initialization = dict(mode="base", updates=0)
    if init_run is not None:
        expected = dict(task=split["task"], split_sha256=report["split_sha256"], horizon=HORIZON, execute=EXECUTE,
                        source_files_sha256=source_files, codec_weights_sha256=codec_weights_hash,
                        codec_config_sha256=codec_config_hash, action_center=report["center"], action_scale=report["scale"])
        old_report, old_weights = load_legacy_bar(init_run, expected)
        restore_weights(model, active, torch.load(old_weights, weights_only=True, map_location="cpu"))
        initialization = dict(mode="legacy_bar_trainable", schema=SCHEMA,
                              report_sha256=sha256_file(init_run / "train.json"),
                              weights_sha256=old_report["weights_sha256"], best_step=old_report["best_step"])
    optimizer = torch.optim.AdamW(active.values(), lr=args.lr)
    model.train()
    model.vlm.vision_model.eval()
    indices = np.linspace(0, len(development) - 1, min(len(development), args.dev_batches), dtype=int)
    params = dict(MODEL_CONTRACT, task=split["task"], split_sha256=report["split_sha256"],
                  horizon=HORIZON, execute=EXECUTE, codec_weights_sha256=codec_weights_hash,
                  codec_config_sha256=codec_config_hash,
                  source_model=str(args.base), source_files_sha256=source_files, initialization=initialization,
                  run_role="integration_smoke" if smoke else "selected_final",
                  action_center=report["center"], action_scale=report["scale"],
                  state_center=center.tolist(), state_scale=scale.tolist(), steps=budget.steps, budget=asdict(budget),
                  lr=args.lr, seed=args.seed, batch_size=args.batch_size, accumulation=args.accumulation,
                  dtype=str(dtype), dev_indices=indices.tolist())
    config_sha = verify_config(args.out / "config.json", params, resume=args.resume)
    weights = args.out / "bar_weights.pt"
    validation = Validation(budget)
    best = None
    best_ref = None
    history = []
    token_best = None
    last_step = 0
    stop_reason = None
    if args.resume and (state := load_training_state(args.out, config_sha)) is not None:
        restore_training_state(state, model, active, optimizer, sampler, device)
        progress = state["progress"]
        restore_validation(validation, progress["validation"])
        last_step, stop_reason = progress["step"], progress["stop_reason"]
        history, best = progress["history"], progress["best"]
        best_ref, token_best = progress["best_ref"], progress["token_best"]
        best_path(args.out, best_ref)
        for record in history:
            atomic_json(args.out / f'eval_{record["step"]:06d}.json', record)
        del state
        print(f"BAR restored at validation step {last_step}, best={validation.best_step}", flush=True)
    remaining = range(last_step + 1, budget.steps + 1) if stop_reason is None else ()
    for step in remaining:
        optimizer.zero_grad(set_to_none=True)
        logged = []
        for _ in range(args.accumulation):
            rows = [windows[int(i)] for i in sampler.integers(len(windows), size=args.batch_size)]
            loss = batch_loss(model, processor, codec, rows, center, scale, action_center, action_scale,
                              device, dtype)
            (loss / args.accumulation).backward()
            logged.append(loss.detach())
        grad_norm = torch.nn.utils.clip_grad_norm_(active.values(), 1, error_if_nonfinite=True)
        optimizer.step()
        evaluate_now = budget.due(step)
        if step == 1 or step % curves.every == 0 or evaluate_now:
            curve_metrics = {"train/loss": float(torch.stack(logged).mean()), "train/grad_norm": float(grad_norm),
                             "train/lr": optimizer.param_groups[0]["lr"]}
            if not evaluate_now:
                curves.log(step, curve_metrics)
        if step == 1 or step % 100 == 0 or evaluate_now:
            print(f"BAR {step}/{budget.steps} loss {float(torch.stack(logged).mean()):.6f}", flush=True)
        if not evaluate_now:
            continue
        metrics = validate_bar(model, processor, codec, development, indices, center, scale,
                               action_center, action_scale, device, dtype)
        mae, rmse = metrics["dev_prefix_mae"], metrics["dev_prefix_rmse"]
        score = float(np.mean(mae[:6]))
        if token_best is None or metrics["dev_loss"] < token_best["dev_loss"]:
            token_best = dict(step=step, dev_loss=metrics["dev_loss"])
        curves.log(step, {**curve_metrics, "dev/token_loss": metrics["dev_loss"],
                          "dev/min_token_loss": token_best["dev_loss"],
                          "dev/prefix_joint_mae_rad": score, "dev/prefix_joint_rmse_rad": float(np.mean(rmse[:6])),
                          "dev/prefix_grip_width_mae_mm": 1000 * mae[6],
                          "dev/latency_p50_ms": metrics["dev_pilot_latency_ms"][0]})
        improved, plateau = validation.update(step, score)
        previous_best = best_ref
        if improved:
            best_ref = save_best(args.out, "bar", step, model, active)
            best = metrics
        record = dict(metrics, step=step, best_step=validation.best_step, token_loss_minimum=token_best)
        history.append(record)
        last_step = step
        stop_reason = "validation_plateau" if plateau else "budget_reached" if step == budget.steps else None
        progress = dict(stage="bar", step=step, global_step=step, stop_reason=stop_reason, history=history,
                        best=best, best_ref=best_ref, token_best=token_best, validation=validation_state(validation))
        save_training_state(args.out, config_sha, progress, model, active, optimizer, sampler, device)
        release_superseded_best(args.out, previous_best, best_ref)
        atomic_json(args.out / f"eval_{step:06d}.json", record)
        if stop_reason:
            break
        model.train()
        model.vlm.vision_model.eval()
    assert best is not None and stop_reason
    selected = best_path(args.out, best_ref)
    if last_step == validation.best_step:
        publish_weights(selected, args.out / "bar_last.pt")
    else:
        save_weights(args.out / "bar_last.pt", model, active)
    restore_weights(model, active, torch.load(selected, weights_only=True, map_location="cpu"))
    model.eval()
    with torch.no_grad():
        recovered = float(batch_loss(model, processor, codec, [development[indices[0]]], center, scale,
                                     action_center, action_scale, device, dtype))
    if recovered != best["reload_probe"]:
        raise RuntimeError("Loading BAR weights changed the development sample loss")
    publish_weights(selected, weights)
    atomic_json(args.out / "train.json", dict(params, **best, best_step=validation.best_step, last_step=last_step,
                                             stop_reason=stop_reason, token_loss_minimum=token_best,
                                             weights_sha256=best_ref["sha256"], reload_verified=True))


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("split", type=Path)
    parser.add_argument("--codec-run", type=Path, required=True)
    parser.add_argument("--base", type=Path, required=True)
    parser.add_argument("--init-bar-run", type=Path, help="Verified legacy BAR trainable initializer for this task")
    parser.add_argument("--smoke", action="store_true", help="Mark a short non-release integration run")
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--steps", type=int, required=True)
    parser.add_argument("--eval-every", type=int, default=1000)
    parser.add_argument("--schedule", type=Path, help="JSON training budget (default: bar_schedule.json beside the run)")
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--batch-size", type=int, default=1)
    parser.add_argument("--accumulation", type=int, default=8)
    parser.add_argument("--dev-batches", type=int, default=128)
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--seed", type=int, default=101)
    parser.add_argument("--lr", type=float, default=2e-5)
    parser.add_argument("--wandb-config", type=Path, help="JSON settings (default: wandb.json beside the run)")
    train(parser.parse_args())


if __name__ == "__main__":
    main()
