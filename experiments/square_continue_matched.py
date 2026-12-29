"""Continue matched Square policies through 9000 and 18000 updates."""
import argparse
from contextlib import contextmanager
import errno
import gc
import fcntl
import hashlib
import math
import os
from pathlib import Path
from shutil import disk_usage
from time import perf_counter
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
LONG_END = 18000
LONG_MILESTONES = (13500, LONG_END)
PUBLISHED_STEPS = (*MILESTONES, *LONG_MILESTONES)
RECOVERY_STEPS = (8500, *range(10000, LONG_END, 1000))
WARM = 200
PEAK_SCALE = .5
LONG_FLOORS = dict(expert=2e-6, lora=1e-6, new=1e-5, heads=1e-5)
LEGACY_CODE_SHA256 = "d6cc69770e035b95041183a1287434814b7c30e2277c7c64b3b354ae22fb3b76"
F68FC15_CODE_SHA256 = "b6f7f446fa3f3f1489952f638a48c46898a17a801a14c4224d1435479868f03d"


def continuation_lr(index, base, floor, *, updates=END - START):
    if not 0 <= index < updates or updates <= WARM + 1:
        raise ValueError("Invalid continuation step")
    peak = PEAK_SCALE * base
    if index < WARM:
        return floor + (peak - floor) * index / WARM
    progress = (index - WARM) / (updates - 1 - WARM)
    return floor + (peak - floor) * .5 * (1 + math.cos(math.pi * progress))


def schedule(seed, size, accumulation, *, end=END):
    return np.random.default_rng(seed).integers(size, size=(end, accumulation), dtype=np.int64)


def schedule_hash(rows):
    return hashlib.sha256(rows.astype("<i8").tobytes()).hexdigest()


@contextmanager
def checkpoint_write_lock(seed_dir):
    with (seed_dir.parent / ".checkpoint_writes.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        yield


@torch.inference_mode()
def evaluate(policy, windows, split, indices, *, detailed=False, phases=None):
    policy.model.eval()
    scores = {depth: dict(objective=[], segments=np.zeros((3, 6))) for depth in k34_model.EXITS}
    if detailed:
        for score in scores.values():
            score["distributions"] = [[], [], []]
            score["phases"] = {}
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
            wrong = (logits > 0) != (grip > 0)
            if detailed:
                command_errors = torch.stack((error[..., :3].mean(-1), error[..., 3:].mean(-1), bce,
                                              wrong.float(), valid.float(), (grip != 0).float()), -1)[0]
                command_errors = command_errors.cpu().numpy()
                if phases is not None:
                    from robomimic_square_progress import motion_phase

                    _, demo, start = windows.splits[split][index]
                    for t, command in enumerate(command_errors):
                        if command[4]:
                            label = motion_phase(phases[demo], start + t)
                            score["phases"].setdefault(label, []).append(command)
            for row, segment in enumerate((slice(None), slice(None, policy.execute), slice(policy.execute, None))):
                keep = valid[..., segment]
                grip_keep = keep & (grip[..., segment] != 0)
                e = error[..., segment, :]
                score["segments"][row] += [float(e[..., :3][keep].sum()), float(e[..., 3:][keep].sum()),
                                            float(keep.sum()), float(bce[..., segment][grip_keep].sum()),
                                            float(wrong[..., segment][grip_keep].sum()), float(grip_keep.sum())]
                if detailed:
                    score["distributions"][row].extend(command_errors[segment])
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
        if detailed:
            for label, commands in zip(("full", "prefix", "tail"), score["distributions"], strict=True):
                entry[label]["command_distribution"] = command_distribution(commands)
            entry["phases"] = {label: command_distribution(commands) for label, commands in score["phases"].items()}
        result[str(depth)] = entry
    return result


def command_distribution(commands):
    values = np.asarray(commands, dtype=float).reshape(-1, 6)
    valid = values[:, 4] == 1.
    grip_valid = valid & (values[:, 5] == 1.)
    result = {}
    for i, name in enumerate(("position_mae", "rotation_mae", "gripper_bce", "gripper_error_rate")):
        observed = values[valid if i < 2 else grip_valid, i]
        result[name] = dict(count=len(observed), mean=float(observed.mean()) if len(observed) else None,
                            p95=float(np.quantile(observed, .95)) if len(observed) else None,
                            p99=float(np.quantile(observed, .99)) if len(observed) else None)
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


def prediction_hashes(policy, windows, valid):
    return [warmup_fingerprint(policy, windows, valid[:2], depth=depth) for depth in k34_model.EXITS]


def open_policy(args, weights):
    builder = k34_model.build
    if args.arm == ARMS[1]:
        progressive = k34_progressive_flat.build(torch)
        builder = lambda _: {"make": lambda _mode, *a, **kw: progressive(*a, matched_readout=True, **kw)}
    policy, _ = new_policy(args, args.arm, builder)
    restore_trainable(policy.model, weights)
    policy.model.eval()
    return policy


def compatible_contracts(left, right, *, legacy_codes=()):
    if left == right:
        return True
    old, new = set(legacy_codes), sha256(Path(__file__))
    left, right = dict(left), dict(right)
    codes = {left.pop("training_code_sha256", None), right.pop("training_code_sha256", None)}
    return left == right and len(codes) == 2 and codes <= old | {new}


def legacy_codes(args):
    return (LEGACY_CODE_SHA256, F68FC15_CODE_SHA256, *getattr(args, "legacy_code_sha256", ()))


def write_checkpoint_report(path, report):
    staging = path.with_suffix(".pending.json")
    write_json(staging, report)
    sync_path(staging)
    staging.replace(path)
    sync_path(path.parent)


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
                write_checkpoint_report(path, record)
        paths = [directory / f"{mode}.json" for mode in ARMS]
        if all(path.is_file() for path in paths):
            reports = [read(path) for path in paths]
            if any(r["continuation"]["seed"] != start_manifest["seed"] or r["step"] != step
                   or r["policy_mode"] != mode for mode, r in zip(ARMS, reports, strict=True)):
                raise ValueError("Continuation records do not match the requested seed, step and arms")
            for key in ("batch_schedule_sha256", "validation_windows", "dataset_sha256", "bar_weights_sha256",
                        "readout_geometry_sha256", "query_layers"):
                if reports[0][key] != reports[1][key]:
                    raise ValueError(f"Continuation pair differs on {key}")
            contracts = [report["continuation"] for report in reports]
            if not compatible_contracts(*contracts, legacy_codes=legacy_codes(args)):
                raise ValueError("Continuation pair differs on continuation")
            manifest = {k: start_manifest[k] for k in (
                "seed", "warm_updates", "accumulation", "matched_readout", "full", "source_revision",
                "implementation_sha256")}
            manifest.update(dict(zip(ARMS, reports, strict=True)), status="completed", updates=step,
                            continuation=contracts[0])
            if contracts[0] != contracts[1]:
                manifest["continuation_code_sha256_by_arm"] = {
                    mode: contract["training_code_sha256"] for mode, contract in zip(ARMS, contracts, strict=True)
                }
            destination = directory / "pilot.json"
            if not destination.exists() or read(destination) != manifest:
                for mode, arm in zip(ARMS, reports, strict=True):
                    if sha256(directory / f"{mode}.pt") != arm["weights_sha256"]:
                        raise ValueError(f"{directory}: {mode} weights do not match the rollout contract")
                write_checkpoint_report(destination, manifest)


def optimizer_for(model, policy):
    groups = parameter_groups(model)
    k34_train.set_phase(groups, "main")
    optimizer = k34_train.make_opt(torch, groups, "main")
    scaler = torch.amp.GradScaler("cuda", init_scale=256, enabled=policy.dtype == torch.float16)
    return optimizer, scaler


def set_learning_rates(optimizer, number, floors):
    start, end, initial = (START, END, floors) if number <= END else (END, LONG_END, LONG_FLOORS)
    for group in optimizer.param_groups:
        group["lr"] = continuation_lr(number - start - 1, group["base"], initial[group["name"]],
                                      updates=end - start)
    return {group["name"]: group["lr"] for group in optimizer.param_groups}


def checkpoint_path(args, step):
    directory = f"recovery_{step:05d}" if step in RECOVERY_STEPS else f"step_{step:05d}"
    return args.out / directory / f"{args.arm}.pt"


def load_resume(args, path, contracts, source, batches):
    state = torch.load(path, map_location="cpu", weights_only=True)
    step, record = state["step"], state["record"]
    if step not in (*PUBLISHED_STEPS, *RECOVERY_STEPS):
        raise ValueError("Resume snapshot is outside the allowed checkpoint budgets")
    expected = contracts[str(END if step <= END else LONG_END)]
    if (not compatible_contracts(state["config"], expected,
                                legacy_codes=legacy_codes(args))
            or record["continuation"] != state["config"]):
        raise ValueError("Optimizer snapshot has a different protocol")
    if (record["step"] != step or record["policy_mode"] != args.arm
            or record["batch_schedule_sha256"] != schedule_hash(batches[:step])
            or any(record[k] != source[k] for k in ("dataset_sha256", "bar_weights_sha256",
                                                  "readout_geometry_sha256", "query_layers",
                                                  "validation_windows", "joint_exit_parity"))
            or sha256(checkpoint_path(args, step)) != record["weights_sha256"]):
        raise ValueError("Optimizer snapshot does not match the saved model or training arm")
    if "fingerprints" not in state and not record.get("reload_parity"):
        raise ValueError("Resume snapshot lacks verification evidence")
    return state


def restore_runtime(state, optimizer, scaler, device):
    optimizer.load_state_dict(state["optimizer"])
    scaler.load_state_dict(state["scaler"])
    torch.set_rng_state(state["rng_cpu"])
    torch.cuda.set_rng_state(state["rng_cuda"], device)


def sync_path(path):
    descriptor = os.open(path, os.O_RDONLY)
    try:
        os.fsync(descriptor)
    finally:
        os.close(descriptor)


def tensor_bytes(value):
    if isinstance(value, torch.Tensor):
        return value.numel() * value.element_size()
    if isinstance(value, dict):
        return sum(tensor_bytes(item) for item in value.values())
    if isinstance(value, (list, tuple)):
        return sum(tensor_bytes(item) for item in value)
    return 0


def check_checkpoint_space(weights_dir, optimizer_dir, weights_bytes, optimizer_bytes):
    required = {}
    for directory, size in ((weights_dir, weights_bytes), (optimizer_dir, optimizer_bytes)):
        device = directory.stat().st_dev
        _, previous = required.get(device, (directory, 0))
        required[device] = (directory, previous + size)
    for directory, size in required.values():
        needed = size + 64 * 1024**2
        free = disk_usage(directory).free
        if free < needed:
            raise OSError(errno.ENOSPC, f"Checkpoint needs {needed} free bytes, found {free}", str(directory))


def persist_checkpoint(args, model, optimizer, scaler, device, resume, number, record, trace, fingerprints):
    checkpoint = checkpoint_path(args, number)
    checkpoint.parent.mkdir(parents=True, exist_ok=True)
    if checkpoint.with_suffix(".json").exists():
        raise ValueError(f"{checkpoint}: a published result already exists. Resume its optimizer state first.")
    with checkpoint_write_lock(args.out):
        resume.parent.mkdir(parents=True, exist_ok=True)
        moments = optimizer.state_dict()
        weight_bytes = sum(tensor_bytes(p) for p in model.parameters() if p.requires_grad)
        check_checkpoint_space(checkpoint.parent, resume.parent, weight_bytes, tensor_bytes(moments))
        weights = checkpoint.with_suffix(".staged")
        staging = resume.with_suffix(".tmp")
        try:
            save_trainable(model, weights)
            sync_path(weights)
            record["weights_sha256"] = sha256(weights)
            torch.save(dict(step=number, config=record["continuation"], record=record,
                            optimizer=moments, scaler=scaler.state_dict(),
                            rng_cpu=torch.get_rng_state(), rng_cuda=torch.cuda.get_rng_state(device),
                            trace=trace, fingerprints=fingerprints), staging)
            sync_path(staging)
            weights.replace(checkpoint)
            sync_path(checkpoint.parent)
            sync_path(checkpoint.parent.parent)
            staging.replace(resume)
            sync_path(resume.parent)
            sync_path(resume.parent.parent)
            pin_optimizer(resume, number)
            rotate_recovery(args, resume)
        finally:
            for temporary in (staging, weights, weights.with_suffix(".tmp")):
                temporary.unlink(missing_ok=True)


def pin_optimizer(path, step):
    if step in RECOVERY_STEPS or step >= END:
        prefix = "recovery" if step in RECOVERY_STEPS else "step"
        destination = path.parent / f"{prefix}_{step:05d}" / path.name
        destination.parent.mkdir(parents=True, exist_ok=True)
        if not destination.exists():
            # Keep a full optimizer snapshot at each published long-budget
            # checkpoint without copying the latest state to the same volume.
            destination.hardlink_to(path)
        elif not destination.samefile(path):
            raise ValueError(f"{destination}: refusing to replace the archived optimizer")
        sync_path(destination.parent)
        sync_path(path.parent)


def rotate_recovery(args, resume):
    archived = [step for step in RECOVERY_STEPS
                if (resume.parent / f"recovery_{step:05d}" / resume.name).is_file()]
    for step in archived[:-2]:
        weights = checkpoint_path(args, step)
        snapshot = resume.parent / weights.parent.name / resume.name
        snapshot.unlink()
        weights.unlink(missing_ok=True)
        sync_path(snapshot.parent)
        sync_path(weights.parent)


def verify_and_publish(args, baseline, state, policy, windows, valid):
    record = dict(state["record"])
    path = checkpoint_path(args, state["step"])
    if "fingerprints" in state:
        with torch.random.fork_rng(devices=[policy.device]):
            if prediction_hashes(policy, windows, valid) != state["fingerprints"]:
                raise RuntimeError(f"Reload changed predictions for {path}")
        record["reload_parity"] = True
    if state["step"] in PUBLISHED_STEPS:
        publish(args, baseline, state["step"], record)
    print(f"Saved and reloaded {path}", flush=True)


def recover_trace(trace, state, configs, args):
    step = state["step"] if state else START
    if state and "trace" in state:
        # The optimizer file is the checkpoint transaction. Its copy of the history
        # can restore a missing or more recent sidecar after an interruption.
        trace = state["trace"]
    stages = trace.get("stage_contracts", {str(END): trace["config"]})
    for name, old in stages.items():
        if not compatible_contracts(old, configs[name], legacy_codes=legacy_codes(args)):
            raise ValueError("Continuation trace uses a different protocol")
    trace["updates"] = [row for row in trace["updates"] if row["step"] <= step]
    trace["validation"] = {k: v for k, v in trace["validation"].items() if int(k) <= step}
    if [r["step"] for r in trace["updates"]] != list(range(START + 1, step + 1)):
        raise ValueError("Resume requires the uninterrupted training trace from step 4501")
    if state and trace["validation"].get(str(step)) != state["record"]["validation"]:
        raise ValueError("Resume trace and checkpoint disagree on checkpoint validation")
    if step == START:
        stages = {str(END): configs[str(END)]}
    trace["stage_contracts"] = stages
    trace["config"] = stages[str(LONG_END if step > END else END)]
    return trace


def run(args):
    policy, parent, source, manifest_path, baseline = load_matched_policy(args, args.arm)
    if (baseline["updates"] != START or not baseline["full"] or baseline["accumulation"] != 4):
        raise ValueError("Use the fully trained 4500-update matched pair with accumulation 4")
    args.seed, args.matched_readout = baseline["seed"], True
    windows, counts = matched_windows(parent, args.dataset)
    valid = source["validation_windows"]
    train_probe = np.linspace(0, counts["train"] - 1, len(valid), dtype=int).tolist()
    batches = schedule(args.seed, counts["train"], baseline["accumulation"], end=LONG_END)
    if schedule_hash(batches[:START]) != source["batch_schedule_sha256"]:
        raise ValueError("The original batch schedule or dataset differs")
    floors = source["updates"][-1]["lr"]
    if floors != baseline[ARMS[1] if args.arm == ARMS[0] else ARMS[0]]["updates"][-1]["lr"]:
        raise ValueError("Both arms must start at identical archived final learning rates")
    device = policy.device
    short = dict(seed=args.seed, accumulation=baseline["accumulation"], start_update=START,
                 end_update=END, start_manifest_sha256=sha256(manifest_path), optimizer="fresh AdamW at 4500",
                 initial_lr=floors, peak_scale=PEAK_SCALE, warmup_steps=WARM,
                 final_lr=floors, evaluation_steps=list(MILESTONES),
                 training_code_sha256=sha256(Path(__file__)), device_name=torch.cuda.get_device_name(device),
                 dtype=str(policy.dtype), train_probe_windows=train_probe)
    long = dict(short, start_update=END, end_update=LONG_END, history_start_update=START,
                optimizer="AdamW state restored from 9000", initial_lr=LONG_FLOORS, final_lr=LONG_FLOORS,
                evaluation_steps=list(LONG_MILESTONES))
    configs = {str(END): short, str(LONG_END): long}
    trace_path = args.out / f"{args.arm}_trace.json"
    trace = read(trace_path) if trace_path.exists() else dict(config=short, validation={}, updates=[])
    state_dir = args.optimizer_dir or args.out
    state_dir.mkdir(parents=True, exist_ok=True)
    resume = state_dir / f"{args.arm}_resume.pt"
    state_path = resume if resume.exists() else args.resume_from or resume
    state = load_resume(args, state_path, configs, source, batches) if state_path.exists() else None
    if args.resume_from and state is None:
        raise FileNotFoundError(state_path)
    if state is None and any(checkpoint_path(args, n).with_suffix(".json").exists() for n in MILESTONES):
        raise ValueError("A continuation has already been published. Supply its valid optimizer snapshot.")
    step = state["step"] if state else START
    if step > args.end_update:
        raise ValueError("Resume snapshot is beyond the requested training budget")
    trace = recover_trace(trace, state, configs, args)
    if str(START) not in trace["validation"]:
        if state:
            raise ValueError("Resume requires the original 4500 validation and train probe")
        trace["validation"][str(START)] = dict(valid=evaluate(policy, windows, "valid", valid),
                                               train=evaluate(policy, windows, "train", train_probe))
        write_json(trace_path, trace)
        print(f"{args.arm}: 4500 diagnostic complete", flush=True)
    if args.baseline_only:
        return

    if state:
        if state_path == resume:
            pin_optimizer(resume, step)
            rotate_recovery(args, resume)
        restore_trainable(policy.model, checkpoint_path(args, step))
        verify_and_publish(args, baseline, state, policy, windows, valid)
        write_json(trace_path, trace)
        if step == args.end_update:
            return
    optimizer, scaler = optimizer_for(policy.model, policy)
    if state:
        restore_runtime(state, optimizer, scaler, device)
    del state
    phases = None
    snapshot_steps = {*PUBLISHED_STEPS, *RECOVERY_STEPS}
    clock = perf_counter()
    last_logged = step
    torch.cuda.reset_peak_memory_stats(device)
    for number in range(step + 1, args.end_update + 1):
        model = policy.model
        model.train()
        model.bar.vlm.vision_model.eval()
        cycle = str(END if number <= END else LONG_END)
        config = trace["stage_contracts"].setdefault(cycle, configs[cycle])
        trace["config"] = config
        rates = set_learning_rates(optimizer, number, floors)
        params = [p for group in optimizer.param_groups for p in group["params"]]
        losses, norm = train_update(policy, windows, batches[number - 1], optimizer, scaler, params)
        row = dict(step=number, loss=losses, gradient_norm=norm, lr=rates)
        report_progress = number == step + 1 or number % 100 == 0
        if report_progress:
            elapsed = perf_counter() - clock
            row.update(module_postclip_gradient_norm=gradient_sample(model),
                       updates_per_s=(number - last_logged) / elapsed,
                       peak_cuda_allocated_bytes=torch.cuda.max_memory_allocated(device),
                       peak_cuda_reserved_bytes=torch.cuda.max_memory_reserved(device))
            print(f"{args.arm} {number}/{args.end_update} {losses} {row['updates_per_s']:.3f} updates/s", flush=True)
            torch.cuda.reset_peak_memory_stats(device)
        trace["updates"].append(row)
        if number % 500 == 0:
            detailed = number in (END, *LONG_MILESTONES)
            if detailed and args.phase_metrics and phases is None:
                from square_prefix_error_analysis import demonstration_phases

                demos = sorted({windows.splits["valid"][i][1] for i in valid}
                               | {windows.splits["train"][i][1] for i in train_probe})
                phases = demonstration_phases(windows.sources["square"], parent["env_metadata"], demos)
            phase_map = phases if args.phase_metrics else None
            trace["validation"][str(number)] = dict(
                valid=evaluate(policy, windows, "valid", valid, detailed=detailed, phases=phase_map),
                train=evaluate(policy, windows, "train", train_probe, detailed=detailed, phases=phase_map))
        if report_progress:
            write_json(trace_path, trace)
            clock, last_logged = perf_counter(), number
        if number not in snapshot_steps:
            continue

        checkpoint = checkpoint_path(args, number)
        with torch.random.fork_rng(devices=[device]):
            fingerprints = prediction_hashes(policy, windows, valid)
        record = {k: source[k] for k in ("bar_weights_sha256", "dataset_sha256", "validation_windows",
                                        "query_layers", "readout_geometry_sha256", "joint_exit_parity")}
        record.update(policy_mode=args.arm, step=number, continuation=config,
                      batch_schedule_sha256=schedule_hash(batches[:number]),
                      validation=trace["validation"][str(number)])
        persist_checkpoint(args, model, optimizer, scaler, device, resume, number, record, trace, fingerprints)
        if number in RECOVERY_STEPS:
            print(f"Saved recovery checkpoint {checkpoint}", flush=True)
            continue
        # All aliases holding GPU parameters or AdamW moments must be released
        # before constructing the checkpoint verification instance.
        del model, params, policy, optimizer, scaler
        gc.collect()
        torch.cuda.empty_cache()
        state = load_resume(args, resume, configs, source, batches)
        policy = open_policy(args, checkpoint)
        verify_and_publish(args, baseline, state, policy, windows, valid)
        if number == args.end_update:
            return
        # The verification instance becomes the next training instance.
        optimizer, scaler = optimizer_for(policy.model, policy)
        restore_runtime(state, optimizer, scaler, device)
        del state
        gc.collect()
        torch.cuda.reset_peak_memory_stats(device)
        clock, last_logged = perf_counter(), number


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for flag in ("pilot", "base", "out"):
        parser.add_argument(f"--{flag}", type=Path, required=True)
    parser.add_argument("--arm", choices=ARMS, required=True)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--profile", default="v100")
    parser.add_argument("--dataset", type=Path)
    parser.add_argument("--optimizer-dir", type=Path, help="Seed-specific persistent disk for optimizer snapshots")
    parser.add_argument("--resume-from", type=Path, help="Import a verified optimizer snapshot, e.g. legacy step 9000")
    parser.add_argument("--legacy-code-sha256", action="append", default=[],
                        help="An additional verified pre-migration runner SHA-256")
    parser.add_argument("--end-update", type=int, choices=(END, LONG_END), default=END)
    parser.add_argument("--phase-metrics", action="store_true",
                        help="Probe demonstration phases at 9000, 13500 and 18000 using the simulator")
    parser.add_argument("--baseline-only", action="store_true")
    args = parser.parse_args()
    final = checkpoint_path(args, args.end_update).with_suffix(".json")
    with lock_output(args.out / f"{args.arm}.training"):
        if args.baseline_only or not final.is_file():
            run(args)
        else:
            baseline = read(args.pilot / "pilot.json")
            record = read(final)
            if record["continuation"]["start_manifest_sha256"] != sha256(args.pilot / "pilot.json"):
                raise ValueError("The completed continuation refers to another starting checkpoint")
            publish(args, baseline, args.end_update, None)


if __name__ == "__main__":
    main()
