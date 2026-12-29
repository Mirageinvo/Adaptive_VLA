"""Train the PiPER Action Tree from a BAR run with explicit grip labels."""

from argparse import ArgumentParser
from contextlib import nullcontext
from dataclasses import asdict
import json
from pathlib import Path
import sys

import numpy as np
import torch

from .data import EXECUTE, HORIZON, SCHEMA, Windows, sha256_file, write_new_json
from .policy import decode_tree, make_tree, prepare_bar_observation, tree_loss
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


def losses(model, processor, rows, config, labels, device, dtype, depths):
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
    return torch.stack(values)


def train(args):
    split = json.loads(args.split.read_text())
    with TrainingCurves(args.out, "tree", split["task"], args.seed, config_path=args.wandb_config) as curves:
        train_tree(args, split, curves)


def train_tree(args, split, curves):
    from robomimic_bar_fitcheck import CODEC, POSITION_OFFSET, bar_model, bar_processor, snapshot_file_hashes
    from robomimic_can_bar_eval import restore_trainable
    from robomimic_can_bar_train import save_trainable

    if min(args.final_steps, args.warmup, args.joint_steps, args.batch_size, args.accumulation, args.dev_count) < 1:
        raise ValueError("Training budgets and batch sizes must be positive")
    if min(args.lr, args.head_lr) <= 0:
        raise ValueError("Learning rates must be positive")
    if args.out.exists():
        raise FileExistsError(args.out)
    device = torch.device(args.device)
    if device.type == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA is unavailable")
    dtype = torch.bfloat16 if device.type == "cuda" else torch.float32
    config = json.loads((args.bar_run / "train.json").read_text())
    source_weights = args.bar_run / "bar_weights.pt"
    if (config["schema"] != SCHEMA or config["task"] != split["task"]
            or not config["reload_verified"] or config["split_sha256"] != sha256_file(args.split)
            or config["weights_sha256"] != sha256_file(source_weights)
            or config["source_files_sha256"] != snapshot_file_hashes(args.base)):
        raise ValueError("BAR checkpoint and source model must match the frozen PiPER training configuration")
    labels = json.loads(args.labels.read_text())
    for partition in ("train", "dev"):
        for entry in split["partitions"][partition]:
            values = np.asarray(labels.get(entry["sha256"]))
            if values.shape != (entry["rows"],) or not np.isin(values, [-1, 0, 1]).all():
                raise ValueError(f"Missing or invalid grip labels for {entry['file']}")
    if not {-1, 1} <= {v for entry in split["partitions"]["train"] for v in labels[entry["sha256"]]}:
        raise ValueError("Train labels must include both open and close/hold")
    windows = Windows(args.root, split, "train")
    development = Windows(args.root, split, "dev", stride=EXECUTE)
    dev_ids = np.linspace(0, len(development) - 1, min(args.dev_count, len(development)), dtype=int)
    torch.manual_seed(args.seed)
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
    args.out.mkdir(parents=True, exist_ok=False)
    audit_row = development[dev_ids[0]]

    @torch.no_grad()
    def final_exit():
        model.eval()
        batch, state = model_inputs(processor, [audit_row], config, device, dtype)
        ctx = torch.autocast("cuda", dtype=dtype) if device.type == "cuda" else nullcontext()
        with ctx:
            output = model(batch, POSITION_OFFSET, state, exit_depth=24)
        decoded = decode_tree(output, config["action_center"][:6], config["action_scale"][:6])
        return [tensor.cpu() for tensor in decoded.values()]

    schedule = args.schedule or args.out.parent / "tree_schedule.json"
    overrides = json.loads(schedule.read_text()) if schedule.is_file() else {}
    stages = [
        ("final_only", Budget(args.final_steps, args.eval_every), (24,), trainable - heads, args.lr),
        ("heads", Budget(args.warmup, min(args.eval_every, args.warmup)), (8, 16), heads, args.head_lr),
        ("joint", Budget(args.joint_steps, args.eval_every), (8, 16, 24), trainable, args.lr),
    ]
    audit_plan = None
    global_step = 0
    for name, default, depths, active, lr in stages:
        budget = Budget(**(asdict(default) | overrides.get(name, {})))
        validation = Validation(budget)
        best = None
        weights = args.out / f"tree_{name}.pt"
        included = [key for key, p in model.named_parameters() if id(p) in trainable]
        if name == "heads":
            model.readout8.load_state_dict(model.readout.state_dict())
            model.readout16.load_state_dict(model.readout.state_dict())
            audit_plan = final_exit()
        for p in model.parameters():
            p.requires_grad_(id(p) in active)
        optimizer = torch.optim.AdamW((p for p in model.parameters() if p.requires_grad), lr=lr)
        model.train(name != "heads")
        model.bar.vlm.vision_model.eval()
        for step in range(1, budget.steps + 1):
            global_step += 1
            optimizer.zero_grad(set_to_none=True)
            updates = []
            for _ in range(args.accumulation):
                rows = [windows[int(i)] for i in sampler.integers(len(windows), size=args.batch_size)]
                exit_losses = losses(model, processor, rows, config, labels, device, dtype, depths)
                loss = exit_losses.mean()
                if not torch.isfinite(loss):
                    raise RuntimeError(f"Nonfinite Tree loss at {name}/{step}")
                (loss / args.accumulation).backward()
                updates.append(exit_losses.detach())
            mean_update = torch.stack(updates).mean(dim=0)
            grad_norm = torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0, error_if_nonfinite=True)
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
            with torch.no_grad():
                evaluated = [losses(model, processor, [development[i]], config, labels, device, dtype, depths)
                             .cpu().numpy() for i in dev_ids]
            mean_validation = np.mean(evaluated, axis=0)
            curves.log(global_step, {**curve_metrics, **{f"dev/L{depth}_loss": float(value)
                                  for depth, value in zip(depths, mean_validation, strict=True)}})
            improved, plateau = validation.update(step, float(mean_validation.mean()))
            if improved:
                save_trainable(model, weights, include_frozen=included)
                best = mean_validation.tolist()
            save_trainable(model, args.out / "tree_last.pt", include_frozen=included)
            temporary = args.out / "training_state.tmp"
            torch.save(dict(stage=name, step=step, optimizer=optimizer.state_dict(),
                            sampler=sampler.bit_generator.state, cpu_rng=torch.get_rng_state(),
                            cuda_rng=torch.cuda.get_rng_state(device) if device.type == "cuda" else None), temporary)
            temporary.replace(args.out / "training_state.pt")
            write_new_json(args.out / f"{name}_eval_{step:06d}.json",
                           dict(step=step, best_step=validation.best_step, validation=mean_validation.tolist()))
            if plateau or step == budget.steps:
                break
            model.train(name != "heads")
            model.bar.vlm.vision_model.eval()
        assert best is not None
        restore_trainable(model, weights, include_frozen=included)
        if name == "heads":
            for before, after in zip(audit_plan, final_exit(), strict=True):
                torch.testing.assert_close(before, after, atol=0, rtol=0)
        with torch.no_grad():
            reloaded = [losses(model, processor, [development[i]], config, labels, device, dtype, depths)
                        .cpu().numpy() for i in dev_ids]
        np.testing.assert_allclose(np.mean(reloaded, axis=0), best, rtol=1e-5, atol=1e-6)
        write_new_json(args.out / f"{name}.json", dict(
            config, bar_weights_sha256=config["weights_sha256"], labels_sha256=sha256_file(args.labels),
            stage=name, depths=depths, steps=budget.steps, budget=asdict(budget), seed=args.seed, lr=lr,
            batch_size=args.batch_size, accumulation=args.accumulation, best_step=validation.best_step, last_step=step,
            stop_reason="validation_plateau" if plateau else "budget_reached",
            validation=best, validation_count=len(dev_ids), reload_verified=True,
            weights_sha256=sha256_file(weights)))


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("split", type=Path)
    parser.add_argument("--bar-run", type=Path, required=True)
    parser.add_argument("--base", type=Path, required=True)
    parser.add_argument("--labels", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--final-steps", type=int, required=True)
    parser.add_argument("--warmup", type=int, required=True)
    parser.add_argument("--joint-steps", type=int, required=True)
    parser.add_argument("--batch-size", type=int, default=1)
    parser.add_argument("--accumulation", type=int, default=4)
    parser.add_argument("--eval-every", type=int, default=1000)
    parser.add_argument("--schedule", type=Path, help="JSON stage budgets (default: tree_schedule.json beside the run)")
    parser.add_argument("--dev-count", type=int, default=32)
    parser.add_argument("--seed", type=int, default=101)
    parser.add_argument("--lr", type=float, default=2e-5)
    parser.add_argument("--head-lr", type=float, default=3e-4)
    parser.add_argument("--wandb-config", type=Path, help="JSON settings (default: wandb.json beside the run)")
    train(parser.parse_args())


if __name__ == "__main__":
    main()
