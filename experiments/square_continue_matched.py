"""Continue the full matched Square policies with a shared optimizer restart."""
import argparse
from contextlib import contextmanager
import fcntl
import hashlib
import math
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import torch

import k21_model
import k34_model
import k34_progressive_flat
import k34_train
from robomimic_can_bar_eval import restore_trainable
from robomimic_can_bar_train import save_trainable
from robomimic_can_replay import lock_output, sha256, write_json
from robomimic_square_tree import matched_windows, window_inputs
from robomimic_square_tree_exits import POSITION_OFFSET, parameter_groups, train_update, warmup_fingerprint
from smolvla_prepare import read
from square_progressive_flat_eval import ARMS, load_matched_policy
from square_progressive_flat_pilot import new_policy


START, END = 4500, 9000
MILESTONES = (5500, 6500, 7500, 9000)
WARM = 200
PEAK_SCALE = .5


def continuation_lr(index, base, floor):
    peak = PEAK_SCALE * base
    if index < WARM:
        return floor + (peak - floor) * index / WARM
    progress = (index - WARM) / (END - START - 1 - WARM)
    return floor + (peak - floor) * .5 * (1 + math.cos(math.pi * progress))


def schedule(seed, size, accumulation):
    return np.random.default_rng(seed).integers(size, size=(END, accumulation), dtype=np.int64)


def schedule_hash(rows):
    return hashlib.sha256(rows.astype("<i8").tobytes()).hexdigest()


@contextmanager
def checkpoint_write_lock(seed_dir):
    with (seed_dir.parent / ".checkpoint_writes.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        yield


@torch.inference_mode()
def evaluate(policy, windows, split, indices):
    policy.model.eval()
    scores = {depth: dict(objective=[], segments=np.zeros((3, 6))) for depth in k34_model.EXITS}
    for index in indices:
        inputs, state, target, valid = window_inputs(policy, windows, split, index, include_valid=True)
        valid = valid.bool()
        with torch.autocast(policy.device.type, dtype=policy.dtype):
            output = policy.model.forward_all(inputs, POSITION_OFFSET, k21_model.state11(state))
        for depth, prediction in output["exits"].items():
            score = scores[depth]
            objective, _, _ = k21_model.loss_fn(torch, prediction, target, valid)
            score["objective"].append(float(objective.mean()))
            error = (prediction["arm"].float() - target[..., :6].float()).abs()
            grip = target[..., 6]
            logits = prediction["grip_logit"].float()
            bce = torch.nn.functional.binary_cross_entropy_with_logits(logits, (grip > 0).float(), reduction="none")
            for row, segment in enumerate((slice(None), slice(None, policy.execute), slice(policy.execute, None))):
                keep = valid[..., segment]
                grip_keep = keep & (grip[..., segment] != 0)
                e = error[..., segment, :]
                wrong = (logits[..., segment] > 0) != (grip[..., segment] > 0)
                score["segments"][row] += [float(e[..., :3][keep].sum()), float(e[..., 3:][keep].sum()),
                                            float(keep.sum()), float(bce[..., segment][grip_keep].sum()),
                                            float(wrong[grip_keep].sum()), float(grip_keep.sum())]
    result = {}
    for depth, score in scores.items():
        entry = dict(composite_loss=float(np.mean(score["objective"])))
        for label, (position, rotation, count, bce, wrong, grip_count) in zip(
                ("full", "prefix", "tail"), score["segments"], strict=True):
            entry[label] = dict(position_mae=position / (3 * count) if count else None,
                                rotation_mae=rotation / (3 * count) if count else None,
                                gripper_bce=bce / grip_count if grip_count else None,
                                gripper_error_rate=wrong / grip_count if grip_count else None,
                                motion_steps=int(count), gripper_steps=int(grip_count))
        result[str(depth)] = entry
    return result


def gradient_sample(model):
    results = {}
    groups = ("q0", "exp1", "exp2", "inserted_queries", "readout8", "readout16", "readout")
    for group in groups:
        norms = [p.grad.detach().float().norm() for n, p in model.named_parameters()
                 if (n == group or n.startswith(group + ".")) and p.grad is not None]
        if norms:
            results[group] = float(torch.stack(norms).norm())
    return results


def verify_reload(args, policy, windows, valid, checkpoint):
    def prediction_hashes(target):
        return [warmup_fingerprint(target, windows, valid[:2], depth=depth) for depth in k34_model.EXITS]

    with torch.random.fork_rng(devices=[policy.device]):
        builder = k34_model.build
        if args.arm == ARMS[1]:
            progressive = k34_progressive_flat.build(torch)
            builder = lambda _: {"make": lambda _mode, *a, **kw: progressive(*a, matched_readout=True, **kw)}
        clone, _ = new_policy(args, args.arm, builder)
        restore_trainable(clone.model, checkpoint)
        clone.model.eval()
        if prediction_hashes(policy) != prediction_hashes(clone):
            raise RuntimeError(f"Reload changed predictions for {checkpoint}")


def publish(args, start_manifest, step, record):
    directory = args.out / f"step_{step:05d}"
    directory.mkdir(parents=True, exist_ok=True)
    with (directory / ".pilot.json.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        path = directory / f"{args.arm}.json"
        if record is not None:
            if path.exists() and read(path) != record:
                raise ValueError(f"{path}: refusing to replace a different continuation result")
            if not path.exists():
                write_json(path, record)
        paths = [directory / f"{mode}.json" for mode in ARMS]
        if all(path.is_file() for path in paths):
            reports = [read(path) for path in paths]
            if any(r["continuation"]["seed"] != start_manifest["seed"] or r["step"] != step
                   or r["policy_mode"] != mode for mode, r in zip(ARMS, reports, strict=True)):
                raise ValueError("Continuation records do not match the requested seed, step and arms")
            for key in ("batch_schedule_sha256", "validation_windows", "dataset_sha256", "bar_weights_sha256",
                        "readout_geometry_sha256", "query_layers", "continuation"):
                if reports[0][key] != reports[1][key]:
                    raise ValueError(f"Continuation pair differs on {key}")
            manifest = {k: start_manifest[k] for k in (
                "seed", "warm_updates", "accumulation", "matched_readout", "full", "source_revision",
                "implementation_sha256")}
            manifest.update(dict(zip(ARMS, reports, strict=True)), status="completed", updates=step,
                            continuation=reports[0]["continuation"])
            destination = directory / "pilot.json"
            if not destination.exists() or read(destination) != manifest:
                for mode, arm in zip(ARMS, reports, strict=True):
                    if sha256(directory / f"{mode}.pt") != arm["weights_sha256"]:
                        raise ValueError(f"{directory}: {mode} weights do not match the rollout contract")
                write_json(destination, manifest)


def run(args):
    policy, parent, source, manifest_path, baseline = load_matched_policy(args, args.arm)
    if baseline["updates"] != START or not baseline["full"]:
        raise ValueError("Use the fully trained 4500-update matched pair")
    args.seed, args.matched_readout = baseline["seed"], True
    windows, counts = matched_windows(parent, args.dataset)
    valid = source["validation_windows"]
    train_probe = np.linspace(0, counts["train"] - 1, len(valid), dtype=int).tolist()
    batches = schedule(args.seed, counts["train"], baseline["accumulation"])
    if schedule_hash(batches[:START]) != source["batch_schedule_sha256"]:
        raise ValueError("The original batch schedule or dataset differs")
    floors = source["updates"][-1]["lr"]
    if floors != baseline[ARMS[1] if args.arm == ARMS[0] else ARMS[0]]["updates"][-1]["lr"]:
        raise ValueError("Both arms must start at identical archived final learning rates")
    config = dict(seed=args.seed, accumulation=baseline["accumulation"], start_update=START,
                  end_update=END, start_manifest_sha256=sha256(manifest_path), optimizer="fresh AdamW at 4500",
                  initial_lr=floors, peak_scale=PEAK_SCALE, warmup_steps=WARM,
                  final_lr=floors, evaluation_steps=list(MILESTONES),
                  training_code_sha256=sha256(Path(__file__)), device_name=torch.cuda.get_device_name(policy.device),
                  dtype=str(policy.dtype), train_probe_windows=train_probe)
    trace_path = args.out / f"{args.arm}_trace.json"
    trace = read(trace_path) if trace_path.exists() else dict(config=config, validation={}, updates=[])
    if trace["config"] != config:
        raise ValueError("Continuation trace uses a different protocol")
    if str(START) not in trace["validation"]:
        trace["validation"][str(START)] = dict(valid=evaluate(policy, windows, "valid", valid),
                                              train=evaluate(policy, windows, "train", train_probe))
        write_json(trace_path, trace)
        print(f"{args.arm}: 4500 diagnostic complete", flush=True)
    if args.baseline_only:
        return
    model = policy.model
    groups = parameter_groups(model)
    k34_train.set_phase(groups, "main")
    optimizer = k34_train.make_opt(torch, groups, "main")
    scaler = torch.amp.GradScaler("cuda", init_scale=256, enabled=policy.dtype == torch.float16)
    params = [p for group in optimizer.param_groups for p in group["params"]]
    state_dir = args.optimizer_dir or args.out
    state_dir.mkdir(parents=True, exist_ok=True)
    resume = state_dir / f"{args.arm}_resume.pt"
    step = START
    if resume.exists():
        state = torch.load(resume, map_location="cpu", weights_only=True)
        if state["config"] != config:
            raise ValueError("Optimizer snapshot has a different protocol")
        step = state["step"]
        directory = args.out / f"step_{step:05d}"
        checkpoint = directory / f"{args.arm}.pt"
        if sha256(checkpoint) != state["record"]["weights_sha256"]:
            raise ValueError("Optimizer snapshot does not match the saved model")
        restore_trainable(model, checkpoint)
        optimizer.load_state_dict(state["optimizer"])
        scaler.load_state_dict(state["scaler"])
        torch.set_rng_state(state["rng_cpu"])
        torch.cuda.set_rng_state(state["rng_cuda"], policy.device)
        publish(args, baseline, step, state["record"])
        del state
    trace["updates"] = [row for row in trace["updates"] if row["step"] <= step]
    trace["validation"] = {k: v for k, v in trace["validation"].items() if int(k) <= step}
    for number in range(step + 1, END + 1):
        model.train()
        model.bar.vlm.vision_model.eval()
        for group in optimizer.param_groups:
            group["lr"] = continuation_lr(number - START - 1, group["base"], floors[group["name"]])
        losses, norm = train_update(policy, windows, batches[number - 1], optimizer, scaler, params)
        row = dict(step=number, loss=losses, gradient_norm=norm,
                   lr={group["name"]: group["lr"] for group in optimizer.param_groups})
        if number == START + 1 or number % 100 == 0:
            row["module_postclip_gradient_norm"] = gradient_sample(model)
            print(f"{args.arm} {number}/{END} {losses}", flush=True)
        trace["updates"].append(row)
        if number % 500 == 0:
            trace["validation"][str(number)] = dict(valid=evaluate(policy, windows, "valid", valid),
                                                   train=evaluate(policy, windows, "train", train_probe))
        if number == START + 1 or number % 100 == 0:
            write_json(trace_path, trace)
        if number in MILESTONES:
            directory = args.out / f"step_{number:05d}"
            directory.mkdir(parents=True, exist_ok=True)
            checkpoint = directory / f"{args.arm}.pt"
            # The two seeds share a volume. Serialize the large transient files.
            with checkpoint_write_lock(args.out):
                save_trainable(model, checkpoint)
            verify_reload(args, policy, windows, valid, checkpoint)
            record = {k: source[k] for k in ("bar_weights_sha256", "dataset_sha256", "validation_windows",
                                            "query_layers", "readout_geometry_sha256", "joint_exit_parity")}
            record.update(policy_mode=args.arm, step=number, continuation=config,
                          weights_sha256=sha256(checkpoint), reload_parity=True,
                          batch_schedule_sha256=schedule_hash(batches[:number]),
                          validation=trace["validation"][str(number)])
            staging = resume.with_suffix(".tmp")
            with checkpoint_write_lock(args.out):
                torch.save(dict(step=number, config=config, record=record, optimizer=optimizer.state_dict(),
                                scaler=scaler.state_dict(), rng_cpu=torch.get_rng_state(),
                                rng_cuda=torch.cuda.get_rng_state(policy.device)), staging)
                staging.replace(resume)
            publish(args, baseline, number, record)
            print(f"Saved and reloaded {checkpoint}", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for flag in ("pilot", "base", "out"):
        parser.add_argument(f"--{flag}", type=Path, required=True)
    parser.add_argument("--arm", choices=ARMS, required=True)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--profile", default="v100")
    parser.add_argument("--dataset", type=Path)
    parser.add_argument("--optimizer-dir", type=Path, help="Seed-specific storage for the latest optimizer state")
    parser.add_argument("--baseline-only", action="store_true")
    args = parser.parse_args()
    final = args.out / f"step_{END:05d}" / f"{args.arm}.json"
    with lock_output(args.out / f"{args.arm}.training"):
        if args.baseline_only or not final.is_file():
            run(args)
        else:
            baseline = read(args.pilot / "pilot.json")
            record = read(final)
            if record["continuation"]["start_manifest_sha256"] != sha256(args.pilot / "pilot.json"):
                raise ValueError("The completed continuation refers to another starting checkpoint")
            publish(args, baseline, END, None)


if __name__ == "__main__":
    main()
