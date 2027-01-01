"""Train the PiPER Action Tree from a BAR run with explicit grip labels."""

from argparse import ArgumentParser
from contextlib import nullcontext
from dataclasses import asdict
from hashlib import sha256
import json
from pathlib import Path
import random
import sys

import numpy as np
import torch

from .bar import load_legacy_bar, state_stats
from .data import EXECUTE, HORIZON, MODEL_CONTRACT, SCHEMA, Windows, sha256_file
from .policy import check_model_contract, decode_tree, make_tree, migrate_state_projection, prepare_bar_observation, tree_loss
from .resume import (atomic_json, best_path, load_training_state, publish_weights,
                     release_superseded_best, restore_training_state, restore_validation,
                     restore_weights, save_best, save_training_state,
                     save_weights, training_directory, validation_state, verify_config)
from .schedule import Budget, Validation
from .tracking import TrainingCurves


def intents(sample, labels):
    output = np.zeros(HORIZON, dtype=np.float32)
    count = int(sample["valid"].sum())
    start = sample["start"]
    source = labels[sample["episode_sha256"]]
    output[:count] = source[start:start + count]
    return output


def model_inputs(processor, rows, config, device, dtype):
    from robomimic_bar_fitcheck import bar_inputs

    prompts, pictures = zip(*(prepare_bar_observation(row, config["state_center"], config["state_scale"])
                              for row in rows), strict=True)
    batch = bar_inputs(processor, list(prompts), list(pictures), device, dtype)
    return batch, torch.as_tensor(np.stack([row["state"] for row in rows]), device=device)


def losses(model, processor, rows, config, labels, device, dtype, depths, *, phases=None):
    from robomimic_bar_fitcheck import POSITION_OFFSET

    batch, state = model_inputs(processor, rows, config, device, dtype)
    target, valid, grip = (torch.as_tensor(value, device=device) for value in (
        np.stack([row["target"] for row in rows]),
        np.stack([row["valid"] for row in rows]),
        np.stack([intents(row, labels) for row in rows]),
    ))
    ctx = torch.autocast("cuda", dtype=dtype) if device.type == "cuda" else nullcontext()
    with ctx:
        if depths == (24,):
            outputs = {24: model(batch, POSITION_OFFSET, state, exit_depth=24)}
        elif depths == (8, 16):
            outputs = {depth: model(batch, POSITION_OFFSET, state, exit_depth=depth) for depth in depths}
        elif depths == (8, 16, 24):
            outputs = model.forward_all(batch, POSITION_OFFSET, state)["exits"]
        else:
            raise ValueError(f"Unsupported training exits: {depths}")
        values = [tree_loss(outputs[depth], target, valid, grip,
                            config["action_center"][:6], config["action_scale"][:6])[0].mean()
                  for depth in depths]
    objective = torch.stack(values)
    if phases is None:
        return objective
    command_indices = rows[0]["start"] + np.arange(EXECUTE)
    regions = {"prefix": valid[0, :EXECUTE]}
    for name, (start, stop) in phases.items():
        phase = torch.as_tensor((command_indices >= start) & (command_indices < stop), device=device)
        regions[name] = regions["prefix"] & phase
    metrics = {}
    for depth in depths:
        prediction = outputs[depth]
        plan = decode_tree(prediction, config["action_center"][:6], config["action_scale"][:6])
        error = plan["joints_rad"][0, :EXECUTE] - target[0, :EXECUTE, :6]
        intent = grip[0, :EXECUTE]
        logits = prediction["grip_logit"][0, :EXECUTE].float()
        bce = torch.nn.functional.binary_cross_entropy_with_logits(logits, (intent > 0).float(), reduction="none")
        for name, mask in regions.items():
            has_intent = mask & (intent != 0)
            joint = error[mask]
            totals = torch.stack((joint.abs().sum(), joint.square().sum(), mask.sum(),
                                  bce[has_intent].sum(), ((logits > 0) == (intent > 0))[has_intent].sum(),
                                  has_intent.sum()))
            metrics[depth, name] = totals.cpu().numpy()
    return objective, metrics


def validation_indices(development, count):
    bounds = zip((0, *development.bounds[:-1]), development.bounds, strict=True)
    anchors = {(start + stop - 1) // 2 for start, stop in bounds}
    if count < len(anchors):
        raise ValueError("Tree validation must cover every dev demonstration")
    remaining = np.asarray([i for i in range(len(development)) if i not in anchors], dtype=int)
    extra = np.linspace(0, len(remaining) - 1, min(count - len(anchors), len(remaining)), dtype=int)
    return sorted(anchors | set(remaining[extra].tolist()))


def tree_training_indices(windows, split_path, exclusions_path):
    if exclusions_path is None:
        return np.arange(len(windows))
    exclusions = json.loads(exclusions_path.read_text())
    if exclusions["split_sha256"] != sha256_file(split_path):
        raise ValueError("Tree training exclusions require the original frozen split")
    ranges = exclusions["episodes"]
    if set(ranges) - {entry["sha256"] for entry in windows.episodes}:
        raise ValueError("Exclusions may refer only to training episodes")
    keep = np.ones(len(windows), dtype=bool)
    for first, entry in zip((0, *windows.bounds[:-1]), windows.episodes, strict=True):
        for interval in ranges.get(entry["sha256"], ()):
            start, stop = interval["start"], interval["stop"]
            if type(start) is not int or type(stop) is not int or not 0 <= start < stop <= entry["rows"]:
                raise ValueError("Invalid exclusion interval in Tree training episode")
            # A window is excluded if its observation or any valid H20 target overlaps.
            first_overlap = max(0, start - HORIZON + 1)
            lo = (first_overlap + windows.stride - 1) // windows.stride
            hi = (stop + windows.stride - 1) // windows.stride
            keep[first + lo:first + hi] = False
    indices = np.flatnonzero(keep)
    if not len(indices):
        raise ValueError("Tree training exclusions removed every window")
    return indices


@torch.no_grad()
def validate_tree(model, processor, development, indices, config, labels, device, dtype, depths, phase_map):
    objectives, accumulated = [], {}
    for index in indices:
        row = development[index]
        objective, values = losses(model, processor, [row], config, labels, device, dtype, depths,
                                   phases=phase_map.get(row["episode_sha256"], {}))
        objectives.append(objective.cpu().numpy())
        for key, value in values.items():
            accumulated.setdefault(key, np.zeros(6, dtype=np.float64))[:] += value
    metrics = {}
    for (depth, region), (absolute, squared, steps, bce, correct, labeled) in accumulated.items():
        metrics.setdefault(str(depth), {})[region] = dict(
            joint_mae_rad=float(absolute / (6 * steps)) if steps else None,
            joint_rmse_rad=float(np.sqrt(squared / (6 * steps))) if steps else None,
            gripper_bce=float(bce / labeled) if labeled else None,
            gripper_accuracy=float(correct / labeled) if labeled else None,
            commands=int(steps), labeled_gripper_commands=int(labeled))
    return np.mean(objectives, axis=0), metrics


def train(args):
    split = json.loads(args.split.read_text())
    with training_directory(args.out, resume=args.resume), \
            TrainingCurves(args.out, "tree", split["task"], args.seed, config_path=args.wandb_config) as curves:
        train_tree(args, split, curves)


def stage_optimizer(model, active, lr):
    """Reset gradients at the boundary and keep optimizer/clipping scopes identical."""
    model.zero_grad(set_to_none=True)
    for p in model.parameters():
        p.requires_grad_(id(p) in active)
    parameters = [p for p in model.parameters() if p.requires_grad]
    return torch.optim.AdamW(parameters, lr=lr), parameters


def initialize_legacy_tree(model, names, run, bar_config, backbone_init, state_config):
    """Load the original joint Tree onto the 7D modules, including all exit heads."""
    report_path, weights_path = run / "joint.json", run / "tree_joint.pt"
    report = json.loads(report_path.read_text())
    expected = dict(schema=SCHEMA, task=bar_config["task"], split_sha256=bar_config["split_sha256"],
                    stage="joint", depths=[8, 16, 24], horizon=HORIZON, execute=EXECUTE, reload_verified=True,
                    bar_config_sha256=backbone_init["report_sha256"], bar_weights_sha256=backbone_init["weights_sha256"])
    expected.update({key: bar_config[key] for key in ("source_files_sha256", "action_center", "action_scale",
                                                     "state_center", "state_scale")})
    if (any(report.get(key) != value for key, value in expected.items())
            or report.get("tree_run_role", "full_training") != "full_training"
            or report.get("weights_sha256") != sha256_file(weights_path)):
        raise ValueError("Legacy Tree and its exact BAR, split, stage or tensor archive do not match")
    weights = torch.load(weights_path, map_location="cpu", weights_only=True)
    weights["state_proj.weight"], weights["state_proj.bias"] = migrate_state_projection(
        weights["state_proj.weight"], weights["state_proj.bias"], report["state_center"], report["state_scale"],
        state_config["state_center"], state_config["state_scale"])
    restore_weights(model, names, weights)
    return dict(mode="legacy_joint_action_tree", schema=SCHEMA, report_sha256=sha256_file(report_path),
                weights_sha256=report["weights_sha256"], best_step=report["best_step"],
                state_projection="right_columns_reparameterized_at_legacy_center")


def train_tree(args, split, curves):
    from robomimic_bar_fitcheck import CODEC, POSITION_OFFSET, bar_model, bar_processor, snapshot_file_hashes
    from robomimic_can_bar_eval import restore_trainable

    if min(args.final_steps, args.warmup, args.joint_steps, args.batch_size, args.accumulation, args.dev_count) < 1:
        raise ValueError("Training budgets and batch sizes must be positive")
    if min(args.lr, args.head_lr) <= 0:
        raise ValueError("Learning rates must be positive")
    device = torch.device(args.device)
    if device.type == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA is unavailable")
    dtype = torch.bfloat16 if device.type == "cuda" else torch.float32
    bar_report_path = args.bar_run / "train.json"
    bar_hash = sha256_file(bar_report_path)
    config = json.loads(bar_report_path.read_text())
    pilot = getattr(args, "pilot", False)
    smoke = getattr(args, "smoke", False)
    legacy_bar = getattr(args, "legacy_bar_init", False)
    init_run = getattr(args, "init_tree_run", None)
    pause = getattr(args, "pause_after_validation", None)
    if legacy_bar != (init_run is not None) or (smoke and pilot) or (legacy_bar and pilot):
        raise ValueError("Legacy BAR initialization requires the paired legacy joint Tree; choose one pilot mode")
    bar_role = config.get("run_role", "selected_final")
    accepted_roles = {"milestone"} if pilot else {"integration_smoke", "selected_final"} if smoke else {"selected_final"}
    if bar_role not in accepted_roles:
        raise ValueError("BAR run role is incompatible with the requested Tree training")
    if pilot and (config.get("milestone_step") != 20000 or args.final_steps + args.warmup + args.joint_steps > 1000):
        raise ValueError("Use the 20k BAR and at most 1000 updates for the Tree integration pilot")
    if pause is not None and (not (pilot or smoke) or pause < 1):
        raise ValueError("Only the integration pilot can pause at a positive validation step")
    common = dict(task=split["task"], split_sha256=sha256_file(args.split), horizon=HORIZON, execute=EXECUTE,
                  source_files_sha256=snapshot_file_hashes(args.base))
    if legacy_bar:
        config, source_weights = load_legacy_bar(args.bar_run, common)
    else:
        check_model_contract(config)
        source_weights = args.bar_run / "bar_weights.pt"
        if (any(config.get(key) != value for key, value in common.items())
                or config.get("reload_verified") is not True or config.get("weights_sha256") != sha256_file(source_weights)):
            raise ValueError("BAR checkpoint and source model must match the frozen PiPER training configuration")
    backbone_init = dict(mode="legacy_bar_initializer" if legacy_bar else "right7_bar",
                         schema=config["schema"], report_sha256=bar_hash, weights_sha256=config["weights_sha256"])
    labels = json.loads(args.labels.read_text())
    for partition in ("train", "dev"):
        for entry in split["partitions"][partition]:
            values = np.asarray(labels.get(entry["sha256"]))
            if values.shape != (entry["rows"],) or not np.isin(values, [-1, 0, 1]).all():
                raise ValueError(f"Missing or invalid grip labels for {entry['file']}")
    if not {-1, 1} <= {v for entry in split["partitions"]["train"] for v in labels[entry["sha256"]]}:
        raise ValueError("Train labels must include both open and close/hold")
    windows = Windows(args.root, split, "train")
    old_bar_config = config
    if legacy_bar:
        center, scale = state_stats(windows)
        config = dict(config, **MODEL_CONTRACT, state_center=center.tolist(), state_scale=scale.tolist())
    exclusions_path = getattr(args, "train_exclusions", None)
    train_ids = tree_training_indices(windows, args.split, exclusions_path)
    development = Windows(args.root, split, "dev", stride=EXECUTE)
    dev_ids = validation_indices(development, args.dev_count)
    label_hash = sha256_file(args.labels)
    explicit_report = getattr(args, "grip_report", None)
    if explicit_report is not None and not explicit_report.is_file():
        raise FileNotFoundError(explicit_report)
    report_path = explicit_report or args.labels.with_name("report.json")
    phase_map = {}
    if report_path.is_file():
        report = json.loads(report_path.read_text())
        if (report["labels_sha256"] != label_hash or report["split_sha256"] != sha256_file(args.split)):
            raise ValueError("Grip phase report does not match the labels and frozen split")
        phase_map = {row["sha256"]: {name: row["phases"][name] for name in
                     ("closing_candidate", "hold_carry", "release_candidate") if name in row["phases"]}
                     for row in report["episodes"] if row["partition"] == "dev"}
    torch.manual_seed(args.seed)
    random.seed(args.seed)
    sampler = np.random.default_rng(args.seed)
    sys.path.insert(0, str(CODEC))
    bar = bar_model(args.base, device, dtype, "eager")
    processor = bar_processor(args.base)
    restore_trainable(bar, source_weights)
    text_lora = [p for p in bar.vlm.text_model.parameters() if p.requires_grad]
    model = make_tree(bar, config["state_center"], config["state_scale"], seed=args.seed, joint=True,
                      train_text_lora=False).to(device)
    for parameter in text_lora:
        parameter.requires_grad_(True)
    trainable = {id(parameter) for parameter in model.parameters() if parameter.requires_grad}
    heads = {id(parameter) for parameter in model.heads_params()}
    names = [key for key, p in model.named_parameters() if id(p) in trainable]
    initialization = dict(mode="new_tree_on_right7_bar")
    if legacy_bar:
        initialization = initialize_legacy_tree(model, names, init_run, old_bar_config, backbone_init, config)
    audit_row = development[dev_ids[0]]

    @torch.no_grad()
    def final_exit():
        model.eval()
        batch, state = model_inputs(processor, [audit_row], config, device, dtype)
        ctx = torch.autocast("cuda", dtype=dtype) if device.type == "cuda" else nullcontext()
        with ctx:
            output = model(batch, POSITION_OFFSET, state, exit_depth=24)
        decoded = decode_tree(output, config["action_center"][:6], config["action_scale"][:6])
        return [sha256(tensor.cpu().contiguous().numpy().tobytes()).hexdigest() for tensor in decoded.values()]

    schedule = args.schedule or args.out.parent / "tree_schedule.json"
    if args.schedule is not None and not args.schedule.is_file():
        raise FileNotFoundError(args.schedule)
    overrides = json.loads(schedule.read_text()) if schedule.is_file() else {}
    defaults = [
        ("final_only", Budget(args.final_steps, args.eval_every), (24,), trainable - heads, args.lr),
        ("heads", Budget(args.warmup, min(args.eval_every, args.warmup)), (8, 16), heads, args.head_lr),
        ("joint", Budget(args.joint_steps, args.eval_every), (8, 16, 24), trainable, args.lr),
    ]
    if set(overrides) - {stage[0] for stage in defaults}:
        raise ValueError("Unknown Tree stage in the training schedule")
    stages = [(name, Budget(**(asdict(default) | overrides.get(name, {}))), depths, active, lr)
              for name, default, depths, active, lr in defaults]
    if pilot and sum(budget.steps for _, budget, _, _, _ in stages) > 1000:
        raise ValueError("The Tree integration pilot schedule exceeds 1000 updates")
    if smoke and sum(budget.steps for _, budget, _, _, _ in stages) > 20:
        raise ValueError("The Tree smoke run is limited to 20 updates")
    if pause is not None:
        first_budget = stages[0][1]
        if pause >= first_budget.steps or not first_budget.due(pause):
            raise ValueError("Pause must be a scheduled validation before the end of the first pilot stage")
    params = dict(MODEL_CONTRACT, task=split["task"], split_sha256=sha256_file(args.split),
                  bar_config_sha256=bar_hash, bar_weights_sha256=config["weights_sha256"],
                  labels_sha256=label_hash, initialization=initialization, backbone_init=backbone_init,
                  seed=args.seed, batch_size=args.batch_size, accumulation=args.accumulation,
                  dtype=str(dtype), dev_indices=dev_ids,
                  grip_report_sha256=sha256_file(report_path) if report_path.is_file() else None,
                  stages={name: dict(budget=asdict(budget), lr=lr, depths=list(depths))
                          for name, budget, depths, _active, lr in stages})
    if exclusions_path is not None:
        params.update(train_exclusions_sha256=sha256_file(exclusions_path), training_windows=len(train_ids))
    if pilot:
        params["tree_run_role"] = "integration_pilot"
    config_sha = verify_config(args.out / "config.json", params, resume=args.resume)
    state = load_training_state(args.out, config_sha) if args.resume else None
    progress = state["progress"] if state else None
    if progress and progress["stage"] not in params["stages"]:
        raise ValueError("Checkpoint has an unknown Tree training stage")
    global_step = progress["global_step"] if progress else 0
    history = progress["history"] if progress else []
    for record in history:
        atomic_json(args.out / f'{record["stage"]}_eval_{record["step"]:06d}.json', record)
    for name, budget, depths, active, lr in stages:
        if progress and progress["stage"] != name:
            continue
        validation = Validation(budget)
        best, best_ref, warmup_start = None, None, None
        last_step, stop_reason = 0, None
        weights = args.out / f"tree_{name}.pt"
        optimizer, active_params = stage_optimizer(model, active, lr)
        if progress:
            restore_training_state(state, model, names, optimizer, sampler, device)
            restore_validation(validation, progress["validation"])
            best, best_ref = progress["best"], progress["best_ref"]
            last_step, stop_reason = progress["step"], progress["stop_reason"]
            warmup_start = progress["warmup_start"]
            best_path(args.out, best_ref)
            del state
            progress = None
            print(f"Tree restored {name} at validation step {last_step}, best={validation.best_step}", flush=True)
        elif name == "heads":
            if not legacy_bar:
                model.readout8.load_state_dict(model.readout.state_dict())
                model.readout16.load_state_dict(model.readout.state_dict())
            warmup_start = final_exit()
        model.train(name != "heads")
        model.bar.vlm.vision_model.eval()
        remaining = range(last_step + 1, budget.steps + 1) if stop_reason is None else ()
        for step in remaining:
            global_step += 1
            optimizer.zero_grad(set_to_none=True)
            updates = []
            for _ in range(args.accumulation):
                rows = [windows[int(i)] for i in train_ids[sampler.integers(len(train_ids), size=args.batch_size)]]
                exit_losses = losses(model, processor, rows, config, labels, device, dtype, depths)
                loss = exit_losses.mean()
                if not torch.isfinite(loss):
                    raise RuntimeError(f"Nonfinite Tree loss at {name}/{step}")
                (loss / args.accumulation).backward()
                updates.append(exit_losses.detach())
            mean_update = torch.stack(updates).mean(dim=0)
            grad_norm = torch.nn.utils.clip_grad_norm_(active_params, 1.0, error_if_nonfinite=True)
            optimizer.step()
            evaluate_now = budget.due(step)
            if step == 1 or step % curves.every == 0 or evaluate_now:
                curve_metrics = {"train/loss": float(mean_update.mean()), "train/grad_norm": float(grad_norm),
                                 "train/lr": optimizer.param_groups[0]["lr"], "train/stage": name,
                                 **{f"train/L{depth}_loss": float(value.detach())
                                    for depth, value in zip(depths, mean_update, strict=True)}}
                if not evaluate_now:
                    curves.log(global_step, curve_metrics)
            if step == 1 or step % 100 == 0 or evaluate_now:
                print(f"Tree {name} {step}/{budget.steps} loss {float(mean_update.mean()):.6f}", flush=True)
            if not evaluate_now:
                continue
            model.eval()
            mean_validation, dev_metrics = validate_tree(model, processor, development, dev_ids, config, labels,
                                                         device, dtype, depths, phase_map)
            curves.log(global_step, {**curve_metrics, **{f"dev/L{depth}_loss": float(value)
                                  for depth, value in zip(depths, mean_validation, strict=True)},
                                  **{f"dev/L{depth}/{region}/{metric}": value
                                     for depth, regions in dev_metrics.items() for region, measured in regions.items()
                                     for metric, value in measured.items() if value is not None}})
            improved, plateau = validation.update(step, float(mean_validation.mean()))
            previous_best = best_ref
            if improved:
                best_ref = save_best(args.out, name, step, model, names)
                best = mean_validation.tolist()
            record = dict(stage=name, step=step, global_step=global_step, best_step=validation.best_step,
                          validation=mean_validation.tolist(), dev_metrics=dev_metrics)
            history.append(record)
            last_step = step
            stop_reason = "validation_plateau" if plateau else "budget_reached" if step == budget.steps else None
            position = dict(stage=name, step=step, global_step=global_step, stop_reason=stop_reason,
                            best=best, best_ref=best_ref, history=history, warmup_start=warmup_start,
                            validation=validation_state(validation))
            save_training_state(args.out, config_sha, position, model, names, optimizer, sampler, device)
            release_superseded_best(args.out, previous_best, best_ref)
            atomic_json(args.out / f"{name}_eval_{step:06d}.json", record)
            if global_step == pause:
                print(f"Tree pilot paused after saving optimizer and RNG at step {global_step}", flush=True)
                return
            if stop_reason:
                break
            model.train(name != "heads")
            model.bar.vlm.vision_model.eval()
        assert best is not None and stop_reason
        selected = best_path(args.out, best_ref)
        last = args.out / f"tree_{name}_last.pt"
        if last_step == validation.best_step:
            publish_weights(selected, last)
        else:
            save_weights(last, model, names)
        restore_weights(model, names, torch.load(selected, map_location="cpu", weights_only=True))
        model.eval()
        if name == "heads" and warmup_start != final_exit():
            raise RuntimeError("Frozen L24 predictions changed during early-exit warmup")
        with torch.no_grad():
            reloaded = [losses(model, processor, [development[i]], config, labels, device, dtype, depths)
                        .cpu().numpy() for i in dev_ids]
        np.testing.assert_allclose(np.mean(reloaded, axis=0), best, rtol=1e-5, atol=1e-6)
        publish_weights(selected, weights)
        if name == "joint":
            publish_weights(last, args.out / "tree_last.pt")
        inputs = {key: config[key] for key in
                  ("source_model", "source_files_sha256", "state_center", "state_scale", "action_center", "action_scale")
                  if key in config}
        atomic_json(args.out / f"{name}.json", dict(
            params, **inputs, horizon=HORIZON, execute=EXECUTE, training_windows=len(train_ids),
            train_exclusions_sha256=params.get("train_exclusions_sha256"),
            bar_parent_best_step=config.get("best_step"),
            tree_run_role="integration_smoke" if smoke else "integration_pilot" if pilot else "full_training",
            stage=name, depths=depths, steps=budget.steps, budget=asdict(budget), seed=args.seed, lr=lr,
            batch_size=args.batch_size, accumulation=args.accumulation,
            best_step=validation.best_step, last_step=last_step, global_step=global_step, stop_reason=stop_reason,
            validation=best, validation_count=len(dev_ids), reload_verified=True,
            weights_sha256=sha256_file(weights)))


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("split", type=Path)
    parser.add_argument("--bar-run", type=Path, required=True)
    parser.add_argument("--legacy-bar-init", action="store_true", help="Use the exact verified legacy BAR backbone without a 14D forward")
    parser.add_argument("--init-tree-run", type=Path, help="Verified legacy joint Tree for the specified legacy BAR")
    parser.add_argument("--smoke", action="store_true", help="Mark a short non-release integration run")
    parser.add_argument("--base", type=Path, required=True)
    parser.add_argument("--labels", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--final-steps", type=int, required=True)
    parser.add_argument("--warmup", type=int, required=True)
    parser.add_argument("--joint-steps", type=int, required=True)
    parser.add_argument("--batch-size", type=int, default=1)
    parser.add_argument("--accumulation", type=int, default=8)
    parser.add_argument("--eval-every", type=int, default=1000)
    parser.add_argument("--schedule", type=Path, help="JSON stage budgets (default: tree_schedule.json beside the run)")
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--dev-count", type=int, default=128)
    parser.add_argument("--grip-report", type=Path, help="Grip labels report with per-demonstration phase intervals")
    parser.add_argument("--train-exclusions", type=Path, help="Reviewed train intervals excluded from Tree windows")
    parser.add_argument("--pilot", action="store_true", help="Integration-only pilot from a verified 20k BAR")
    parser.add_argument("--pause-after-validation", type=int, help="Pause the pilot after committing a validation snapshot")
    parser.add_argument("--seed", type=int, default=101)
    parser.add_argument("--lr", type=float, default=2e-5)
    parser.add_argument("--head-lr", type=float, default=3e-4)
    parser.add_argument("--wandb-config", type=Path, help="JSON settings (default: wandb.json beside the run)")
    train(parser.parse_args())


if __name__ == "__main__":
    main()
