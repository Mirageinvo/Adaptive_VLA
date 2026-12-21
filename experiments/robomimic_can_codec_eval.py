#!/usr/bin/env python3
"""Play recorded and ActionCodec-reconstructed Can/PH commands on paired starts."""

import argparse
import hashlib
import json
from pathlib import Path
import sys

import numpy as np

from robomimic_tasks import TASKS, task_paths
from robomimic_actions import (
    CONTRACT, DEFAULT_ACTION_SPEC, EXECUTE, HORIZON, action_spec, check_codec_spec,
    padded_action_windows, recorded_actions, simulator_actions,
)
from robomimic_bar_fitcheck import CODEC, checked_tokens, decode_unclipped_actions
from robomimic_can_replay import (
    CAN_SHA256, REPORTS, ROOT, SQUARE_REPORTS, SQUARE_ROOT, SQUARE_SHA256, TASK_ENVS, checked_source, episode, lock_output,
    raw_replay, require_passed_replay, sha256, source_splits, write_json,
)


ARM_AXES = ("x", "y", "z", "rx", "ry", "rz")
XYZ_DEV = ("demo_18", "demo_109", "demo_123", "demo_129", "demo_135", "demo_147", "demo_196", "demo_197")


def codec_dev_scenes(task, train_names, seed):
    if task == "can":
        return list(XYZ_DEV)
    ranked = sorted(train_names, key=lambda name: hashlib.sha256(f"{task}|{seed}|{name}".encode()).digest())
    if len(ranked) <= len(XYZ_DEV):
        raise SystemExit("The codec needs more than eight training demonstrations for the codec split")
    return ranked[:len(XYZ_DEV)]


def reconstruct(codec, actions, embodiment, *, clip=True, spec=DEFAULT_ACTION_SPEC):
    windows, valid = padded_action_windows(actions, spec.horizon, spec.execute, dimension=spec.action_dim)
    labels = checked_tokens(codec.encode(windows, embodiment_ids=embodiment, padding_mask=valid),
                            len(windows), spec)
    decoded = decode_unclipped_actions(codec, labels, embodiment, spec)
    decoded = (simulator_actions(decoded, dimension=spec.action_dim) if clip
               else recorded_actions(decoded, dimension=spec.action_dim))
    return decoded[:, :spec.execute][valid[:, :spec.execute]]


def hybrid_commands(recorded, decoded, spec=DEFAULT_ACTION_SPEC):
    if recorded.shape != decoded.shape or recorded.shape[-1] != spec.action_dim:
        raise ValueError("Hybrid replay requires aligned actions of the codec width")
    if len(spec.grippers) == 1:
        channels = dict(decoded_arm=spec.arm_axes, decoded_gripper=spec.grippers)
    else:
        channels = dict(decoded_robot0=tuple(range(spec.grippers[0] + 1)),
                        decoded_robot1=tuple(range(spec.grippers[0] + 1, spec.action_dim)),
                        decoded_grippers=spec.grippers,
                        decoded_robot0_gripper=(spec.grippers[0],),
                        decoded_robot1_gripper=(spec.grippers[1],))
    variants = {}
    for name, axes in channels.items():
        values = recorded.copy()
        values[:, axes] = decoded[:, axes]
        variants[name] = values
    return variants


def transport_rotation_commands(recorded, decoded, trash_step):
    """Intervene in rotation only, slicing at the recorded trash completion step."""
    if recorded.shape != decoded.shape or recorded.ndim != 2 or recorded.shape[1] != 14:
        raise ValueError("Transport rotation replay requires aligned 14-channel actions")
    if not 0 < trash_step < len(recorded):
        raise ValueError("The recorded trash completion must split the trajectory")
    first_arm = slice(3, 6)
    second_arm = slice(10, 13)
    rounded = recorded.astype(np.float32).astype(recorded.dtype)
    full = slice(None)
    before, after = slice(None, trash_step), slice(trash_step, None)
    variants = {"identity_rounded": rounded}
    for name, steps, axes, source in (
        ("rotation_robot0", full, first_arm, decoded),
        ("rotation_robot1", full, second_arm, decoded),
        ("rotation_both", full, (3, 4, 5, 10, 11, 12), decoded),
        ("rotation_robot0_before_trash", before, first_arm, decoded),
        ("rotation_robot0_after_trash", after, first_arm, decoded),
        ("rounded_rotation_robot0_before_trash", before, first_arm, rounded),
        ("rounded_rotation_robot0_after_trash", after, first_arm, rounded),
    ):
        values = recorded.copy()
        values[steps, axes] = source[steps, axes]
        variants[name] = values
    return variants


def arm_metrics(recorded, decoded):
    recorded = recorded[:, :6].astype(np.float64, copy=False)
    decoded = decoded[:, :6].astype(np.float64, copy=False)
    error = decoded - recorded
    rmse = np.sqrt(np.square(error).mean(axis=0))
    bias = error.mean(axis=0)
    raw_rms = np.sqrt(np.square(recorded).mean(axis=0))
    decoded_rms = np.sqrt(np.square(decoded).mean(axis=0))
    return {axis: dict(rmse=float(rmse[i]), bias=float(bias[i]),
                       raw_rms=float(raw_rms[i]), decoded_rms=float(decoded_rms[i]))
            for i, axis in enumerate(ARM_AXES)}


def analyze_arm(codec, embodiment, demos, names, report, path):
    recorded_chunks, decoded_chunks = [], []
    spec = action_spec(report)
    for index, name in enumerate(names, 1):
        actions = demos[name]["actions"][:]
        reconstructed = reconstruct(codec, actions, embodiment, spec=spec)
        recorded_chunks.append(actions[:, :6])
        decoded_chunks.append(reconstructed[:, :6])
        report["episodes"].append(dict(demo=name, steps=len(actions), axes=arm_metrics(actions, reconstructed)))
        write_json(path, report)
        print(f"{index}/{len(names)} {name}: {len(actions)} commands", flush=True)

    recorded = np.concatenate(recorded_chunks, axis=0)
    summary = arm_metrics(recorded, np.concatenate(decoded_chunks, axis=0))
    report.update(status="completed", steps=len(recorded), arm_errors=summary)
    write_json(path, report)
    for axis, row in summary.items():
        print(f"{axis}: RMSE {row['rmse']:.5f}, bias {row['bias']:+.5f}, "
              f"raw RMS {row['raw_rms']:.5f}, decoded RMS {row['decoded_rms']:.5f}", flush=True)
    print(f"Saved {path}", flush=True)


def load_codec_check(path, replay):
    doc = json.loads(path.read_text(encoding="utf-8"))
    if (doc.get("passed") is not True or doc.get("action_contract") != CONTRACT
            or doc.get("horizon") != HORIZON or doc.get("execute") != EXECUTE
            or doc.get("data", {}).get("can") != replay["mini_sha256"]):
        raise SystemExit(f"{path}: fitcheck must pass on the current Can mini dataset and action contract")
    codec_path = Path(doc["codec"]["snapshot"])
    if sha256(codec_path / "config.json") != doc["codec"]["config_sha256"]:
        raise SystemExit(f"{codec_path}: config SHA-256 changed since the fitcheck")
    return doc, codec_path


def codec_weight_hashes(path):
    return {p.name: sha256(p) for p in sorted(path.iterdir())
            if p.is_file() and p.suffix in (".bin", ".safetensors")}


def load_trained_codec(run, source_sha256):
    path = run / "train.json"
    doc = json.loads(path.read_text(encoding="utf-8"))
    spec = action_spec(doc)
    if (doc.get("status") != "completed" or doc.get("source_sha256") != source_sha256
            or doc.get("action_contract") != spec.contract or doc.get("horizon") != spec.horizon
            or doc.get("execute") != spec.execute):
        raise SystemExit(f"{path}: expected a completed codec run for this action contract and source")
    best = doc["best"]
    checkpoint = run / best["checkpoint"]
    hashes = codec_weight_hashes(checkpoint)
    if (not hashes or hashes != best["weights_sha256"]
            or sha256(checkpoint / "config.json") != best["config_sha256"]):
        raise SystemExit(f"{checkpoint}: codec files changed since training")
    check_codec_spec(checkpoint, doc["embodiment"], spec)
    info = dict(snapshot=str(checkpoint.resolve()), step=best["step"], config_sha256=best["config_sha256"],
                train_report_sha256=sha256(path))
    return dict(codec=info, embodiment=doc["embodiment"], split_seed=doc["split_seed"], action_spec=spec.as_dict(),
                train=doc["fit"], dev=doc["dev"], validation=doc["validation"]), checkpoint


def summarize(rows, variant="decoded"):
    original = sum(r["raw"]["success"] for r in rows)
    decoded = sum(r[variant]["success"] for r in rows)
    wins = sum(r[variant]["success"] and not r["raw"]["success"] for r in rows)
    losses = sum(r["raw"]["success"] and not r[variant]["success"] for r in rows)
    return dict(count=len(rows), raw_successes=original, decoded_successes=decoded,
                wins=wins, losses=losses, retained_successes=original - losses,
                delta_sr=(wins - losses) / len(rows))


def calibrate_xyz_gain(raw, decoded):
    raw_xyz = raw[:, :3].astype(np.float64)
    decoded_xyz = decoded[:, :3].astype(np.float64)
    energy = np.square(decoded_xyz).sum(axis=0)
    if np.any(energy == 0):
        raise ValueError("Cannot fit an xyz gain for a decoder channel with zero energy")
    return np.maximum((raw_xyz * decoded_xyz).sum(axis=0) / energy, 0)


def calibrated_commands(decoded, gain):
    scaled = decoded.copy()
    scaled[:, :3] *= gain
    return simulator_actions(scaled)


def calibration_rollouts(codec, embodiment, demos, env_meta, gain, report, phase, args):
    bank = report[phase]
    spec = action_spec(report)
    for i, name in enumerate(bank["selection"], 1):
        actions, states, initial = episode(demos, name)
        unclipped = reconstruct(codec, actions, embodiment, clip=False, spec=spec)
        scaled = calibrated_commands(unclipped, gain)
        variants = {"raw": actions}
        if phase == "dev":
            variants.update(xyz=actions.copy(), calibrated_xyz=actions.copy())
            variants["xyz"][:, :3] = simulator_actions(unclipped)[:, :3]
            variants["calibrated_xyz"][:, :3] = scaled[:, :3]
        else:
            variants["calibrated_full"] = scaled
        outcomes = {key: raw_replay(env_meta, commands, states, initial, args.seed, args.state_atol)
                    for key, commands in variants.items()}
        bank["episodes"].append(dict(demo=name, **outcomes))
        write_json(args.out, report)
        status = ", ".join(f"{key}={int(row['success'])}" for key, row in outcomes.items())
        print(f"{phase} {i}/{len(bank['selection'])} {name}: {status}", flush=True)


def calibrate_xyz(codec, embodiment, demos, env_meta, split, report, args):
    spec = action_spec(report)
    if not set(XYZ_DEV) <= set(split["train"]) or len(split["valid"]) != 20:
        raise SystemExit("Expected the eight calibration dev scenes in train and 20 validation scenes")
    train = [name for name in split["train"] if name not in XYZ_DEV]
    if not train:
        raise SystemExit("No training scenes remain to fit the xyz gains")
    report.update(fit=dict(method="nonnegative_least_squares_no_intercept", selection=train),
                  dev=dict(selection=list(XYZ_DEV), episodes=[]),
                  validation=dict(selection=split["valid"], episodes=[]))
    write_json(args.out, report)

    recorded, decoded = [], []
    for i, name in enumerate(train, 1):
        actions = demos[name]["actions"][:]
        recorded.append(actions)
        decoded.append(reconstruct(codec, actions, embodiment, clip=False, spec=spec))
        if i % 20 == 0 or i == len(train):
            print(f"fit {i}/{len(train)} scenes", flush=True)
    raw, reconstructed = np.concatenate(recorded), np.concatenate(decoded)
    gain = calibrate_xyz_gain(raw, reconstructed)
    before = arm_metrics(raw, simulator_actions(reconstructed))
    after = arm_metrics(raw, calibrated_commands(reconstructed, gain))
    report["fit"].update(steps=len(raw), gain=dict(zip(ARM_AXES[:3], gain.tolist())),
                         rmse_before={axis: before[axis]["rmse"] for axis in ARM_AXES[:3]},
                         rmse_after={axis: after[axis]["rmse"] for axis in ARM_AXES[:3]})
    write_json(args.out, report)
    print(f"xyz gains {report['fit']['gain']}", flush=True)

    calibration_rollouts(codec, embodiment, demos, env_meta, gain, report, "dev", args)
    dev_rows = report["dev"]["episodes"]
    recovered = [row["demo"] for row in dev_rows if row["raw"]["success"]
                 and not row["xyz"]["success"] and row["calibrated_xyz"]["success"]]
    report["dev"].update(xyz=summarize(dev_rows, "xyz"), calibrated_xyz=summarize(dev_rows, "calibrated_xyz"),
                         recovered=recovered)
    report["validation"]["status"] = "pending" if recovered else "skipped_no_recoveries"
    write_json(args.out, report)
    print(f"dev recovered {len(recovered)}/{len(dev_rows)} scenes", flush=True)

    if recovered:
        calibration_rollouts(codec, embodiment, demos, env_meta, gain, report, "validation", args)
        summary = summarize(report["validation"]["episodes"], "calibrated_full")
        report["validation"].update(status="completed", summary=summary,
                                    retained_at_least_16=(summary["raw_successes"] == 20
                                                          and summary["retained_successes"] >= 16))
        print(f"validation retained {summary['retained_successes']}/{summary['raw_successes']} raw successes", flush=True)
    report["status"] = "completed"
    write_json(args.out, report)
    print(f"Saved {args.out}", flush=True)


def run(args):
    write_json(args.out, {"status": "incomplete"})

    import torch

    replay = require_passed_replay(args.replay_report, args.mini, source_sha256=args.source_sha256, task=args.task)
    if args.codec_run is None:
        fit, path = load_codec_check(args.fitcheck, replay)
    else:
        fit, path = load_trained_codec(args.codec_run, args.source_sha256)
    spec = action_spec(fit)
    if spec.action_dim != TASKS[args.task].action_dim:
        raise SystemExit("The saved codec action width does not match the Robomimic task")
    device = torch.device(args.device)
    if device.type == "cuda":
        if not torch.cuda.is_available():
            raise SystemExit("CUDA is unavailable in the robomimic environment")
        torch.cuda.set_device(device)
    sys.path.insert(0, str(CODEC))
    from actioncodec import ActionCodec

    weights_sha256 = codec_weight_hashes(path)
    codec = ActionCodec.from_pretrained(str(path)).to(device=device, dtype=torch.float32).eval()
    rows = []
    with checked_source(args.source, args.source_sha256, args.task) as (source, env_meta, digest):
        split, split_source = source_splits(source, fit.get("split_seed", args.seed))
        if args.task != "can" and set(replay["validation"]) != set(split["valid"]):
            raise SystemExit("Replay did not cover the codec validation split")
        if args.codec_run is not None:
            dev = codec_dev_scenes(args.task, split["train"], fit["split_seed"])
            if (fit["dev"] != dev or fit["validation"] != split["valid"]
                    or set(fit["train"]) != set(split["train"]) - set(dev)):
                raise SystemExit("The codec training split does not match this source")
        else:
            dev = list(XYZ_DEV)
        report = dict(status="incomplete", source_sha256=digest, replay=replay,
                      codec=fit["codec"], weights_sha256=weights_sha256, device=str(device),
                      gpu=torch.cuda.get_device_name(device) if device.type == "cuda" else None,
                      embodiment=fit["embodiment"], action_spec=spec.as_dict(), horizon=spec.horizon, execute=spec.execute,
                      seed=args.seed, split_source=split_source)
        if args.codec_run is None:
            report["fitcheck_sha256"] = sha256(args.fitcheck)
        if args.calibrate_xyz:
            calibrate_xyz(codec, fit["embodiment"], source["data"], env_meta, split, report, args)
            return
        bank = dev if args.eval_split == "dev" else split["valid"]
        if args.eval_split == "dev" and not set(bank) <= set(split["train"]):
            raise SystemExit("The eight dev scenes must belong to the source train split")
        indices = np.linspace(0, len(bank) - 1, min(args.count, len(bank)), dtype=int)
        names = [bank[i] for i in indices]
        report.update(selection=names, episodes=rows)
        if args.transport_rotation:
            report["diagnostic"] = "transport_rotation"
        write_json(args.out, report)
        if args.arm_errors:
            analyze_arm(codec, fit["embodiment"], source["data"], names, report, args.out)
            return
        for name in names:
            actions, states, initial = episode(source["data"], name, action_dim=spec.action_dim)
            reconstructed = reconstruct(codec, actions, fit["embodiment"], spec=spec)
            variants = dict(raw=actions, decoded=reconstructed)
            outcomes = {}
            if args.hybrids:
                variants.update(hybrid_commands(actions, reconstructed, spec))
            if args.transport_rotation:
                raw = raw_replay(env_meta, variants.pop("raw"), states, initial, args.seed, args.state_atol,
                                 transport_subtasks=True)
                trash_step = raw["first_subtask_steps"]["trash"]
                if trash_step is None:
                    raise ValueError(f"{name}: recorded commands did not complete the trash subtask")
                outcomes["raw"] = raw
                variants.update(transport_rotation_commands(actions, reconstructed, trash_step))
            outcomes.update({variant: raw_replay(env_meta, commands, states, initial, args.seed, args.state_atol,
                                                 transport_subtasks=args.transport_rotation)
                             for variant, commands in variants.items()})
            if args.transport_rotation and len({row["state_sha256"] for row in outcomes.values()}) != 1:
                raise RuntimeError(f"{name}: Transport rotation variants start from different states")
            arm_diff = reconstructed[:, spec.arm_axes] - actions[:, spec.arm_axes]
            rows.append(dict(demo=name, **outcomes, arm_rmse=float(np.sqrt(np.square(arm_diff).mean())),
                             gripper_sign_changes=int(np.count_nonzero(
                                 np.sign(reconstructed[:, spec.grippers]) != np.sign(actions[:, spec.grippers])))))
            results = ", ".join(f"{variant}={int(outcome['success'])}" for variant, outcome in outcomes.items())
            print(f"{len(rows)}/{len(names)} {name}: {results}, arm RMSE={rows[-1]['arm_rmse']:.4f}", flush=True)
            write_json(args.out, report)
    summary = summarize(rows)
    report.update(status="completed", summary=summary)
    if args.codec_run is not None and args.eval_split == "valid" and len(rows) == 20 and not args.transport_rotation:
        report["retained_at_least_16"] = summary["raw_successes"] == 20 and summary["retained_successes"] >= 16
    if args.hybrids:
        report["hybrids"] = {name: summarize(rows, name) for name in variants if name not in ("raw", "decoded")}
    if args.transport_rotation:
        report["transport_rotation"] = {
            name: dict(summarize(rows, name), **{
                f"{subtask}_successes": sum(row[name]["first_subtask_steps"][subtask] is not None for row in rows)
                for subtask in ("trash", "payload")
            }) for name in outcomes
        }
    write_json(args.out, report)
    for name, row in report.get("hybrids", {}).items():
        print(f"{name}: {row['decoded_successes']}/{row['count']}, W/L={row['wins']}/{row['losses']}", flush=True)
    print(f"raw {summary['raw_successes']}/{len(rows)}, decoded {summary['decoded_successes']}/{len(rows)}, "
          f"W/L={summary['wins']}/{summary['losses']}. Saved {args.out}", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--task", choices=TASK_ENVS, default="can")
    parser.add_argument("--source", type=Path)
    parser.add_argument("--source-sha256")
    parser.add_argument("--replay-report", type=Path)
    parser.add_argument("--mini", type=Path)
    source = parser.add_mutually_exclusive_group()
    source.add_argument("--fitcheck", type=Path, default=REPORTS / "bar_fitcheck/fitcheck.json")
    source.add_argument("--codec-run", type=Path, help="Directory of a completed Can codec training run")
    parser.add_argument("--out", type=Path, help="Override the report path for the selected mode")
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--hybrids", action="store_true",
                      help="Replay one reconstructed robot or gripper group at a time")
    mode.add_argument("--arm-errors", action="store_true", help="Measure arm reconstruction errors without rollouts")
    mode.add_argument("--calibrate-xyz", action="store_true", help="Fit three xyz gains on train and run paired replay")
    mode.add_argument("--transport-rotation", action="store_true",
                      help="Replay Transport rotation errors by arm and by recorded trash completion step")
    parser.add_argument("--eval-split", choices=("dev", "valid"), default="valid")
    parser.add_argument("--count", type=int, default=20, help="Scene limit for replay, hybrids or arm errors")
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--seed", type=int, default=101)
    parser.add_argument("--state-atol", type=float, default=1e-6)
    args = parser.parse_args()
    if args.task == "transport" and args.arm_errors:
        parser.error("--arm-errors is defined for a single-arm codec. Use --hybrids for Transport.")
    if args.transport_rotation and args.task != "transport":
        parser.error("--transport-rotation requires --task transport")
    root, reports = task_paths(args.task)
    args.source = args.source or root / "source/demo_v15.hdf5"
    args.source_sha256 = args.source_sha256 or TASKS[args.task].source_sha256
    args.replay_report = args.replay_report or reports / "replay.json"
    args.mini = args.mini or root / "mini_image.hdf5"
    if args.task != "can" and (args.codec_run is None or args.calibrate_xyz):
        parser.error("Use a trained codec via --codec-run for this task")
    if args.out is None:
        if args.codec_run is not None:
            parser.error("--codec-run requires a report path via --out")
        elif args.calibrate_xyz:
            args.out = REPORTS / "codec_xyz_calibration.json"
        elif args.arm_errors:
            args.out = REPORTS / "codec_arm_errors.json"
        elif args.hybrids:
            args.out = REPORTS / "codec_hybrids.json"
        else:
            args.out = REPORTS / "codec_replay.json"
    if args.count < 1 or args.state_atol < 0:
        parser.error("Expected a positive count and a nonnegative state tolerance")
    inputs = [args.source, args.mini, args.replay_report, args.fitcheck]
    if args.codec_run is not None:
        inputs.append(args.codec_run / "train.json")
    if any(args.out.resolve() == path.resolve() for path in inputs):
        parser.error("The codec report must be a separate file")
    with lock_output(args.out):
        run(args)


if __name__ == "__main__":
    main()
