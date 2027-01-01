"""Replay held-out observations through checked Cobot Magic checkpoints."""

from argparse import ArgumentParser
from contextlib import nullcontext
from hashlib import sha256
import json
from pathlib import Path
import sys
from time import monotonic_ns

import numpy as np
import torch

from .bar import bar_plan
from .data import (ATTRS, EXECUTE, HORIZON, MODEL_CONTRACT, SCHEMA, TASKS, Windows, observation_stamps_ns,
                   sha256_file, write_new_json)
from .observe import Observation, ObservationRunner, Plan
from .policy import check_model_contract, checked_affine, decode_tree, make_tree
from .tree import model_inputs
from .verify_codec import load_verified_best


def require_hash(path, digest):
    if digest != sha256_file(path):
        raise ValueError(f"Checkpoint provenance mismatch: {path}")


class ReplayPolicy:
    def __init__(self, args, split):
        self.mode = args.policy
        self.depth = args.depth
        self.device = torch.device(args.device)
        self.dtype = torch.bfloat16 if self.device.type == "cuda" else torch.float32
        self.grip_mode = "open_probability" if args.policy == "tree" else "width_m"
        self.manifest = dict(MODEL_CONTRACT)
        if args.policy == "hold":
            self.digest = "hold_current_right_state"
            return
        from robomimic_bar_fitcheck import CODEC, POSITION_OFFSET, bar_model, bar_processor, snapshot_file_hashes
        from robomimic_can_bar_eval import restore_trainable

        self.offset = POSITION_OFFSET
        if args.bar_run is None or args.base is None:
            raise ValueError("Trained policies require --base and --bar-run")
        train_json = args.bar_run / "train.json"
        backbone = json.loads(train_json.read_text())
        report = None
        common = dict(task=split["task"], split_sha256=sha256_file(args.split), horizon=HORIZON, execute=EXECUTE,
                      reload_verified=True, source_files_sha256=snapshot_file_hashes(args.base))
        if any(backbone.get(key) != val for key, val in common.items()):
            raise ValueError("BAR source differs from the selected input files")
        if args.policy == "tree":
            if args.tree_run is None or args.stage not in ("final_only", "joint") or self.depth not in (8, 16, 24):
                raise ValueError("Tree inference requires a stage, depth and run")
            tree_config_path = args.tree_run / f"{args.stage}.json"
            report = json.loads(tree_config_path.read_text())
            check_model_contract(report)
            initializer = report.get("backbone_init", {})
            expected = dict(schema=backbone["schema"], report_sha256=sha256_file(train_json),
                            weights_sha256=backbone["weights_sha256"])
            if any(initializer.get(key) != val for key, val in expected.items()):
                raise ValueError("Tree backbone initializer does not match the supplied BAR")
            if initializer.get("mode") == "legacy_bar_initializer":
                if (backbone["schema"] != SCHEMA or backbone.get("run_role", "selected_final") != "selected_final"
                        or report.get("initialization", {}).get("mode") != "legacy_joint_action_tree"):
                    raise ValueError("An adapted Tree is required to use a legacy initializer")
            else:
                if initializer.get("mode") != "right7_bar":
                    raise ValueError("Unknown Tree backbone contract")
                check_model_contract(backbone)
                if any(report[k] != backbone[k] for k in ("state_center", "state_scale")):
                    raise ValueError("Tree and its 7D BAR disagree on normalization")
            if (any(report.get(key) != val for key, val in common.items())
                    or any(report[key] != backbone[key] for key in ("action_center", "action_scale"))):
                raise ValueError("Tree checkpoint differs from the frozen training contract")
            self.bar_config = report
        else:
            check_model_contract(backbone)
            self.bar_config = backbone
        checked_affine(self.bar_config["state_center"], self.bar_config["state_scale"], 7)
        checked_affine(self.bar_config["action_center"], self.bar_config["action_scale"], 7)
        source_weights = args.bar_run / "bar_weights.pt"
        require_hash(source_weights, backbone["weights_sha256"])
        self.digest = backbone["weights_sha256"]
        self.manifest.update(bar_weights_sha256=self.digest, bar_report_sha256=sha256_file(train_json))
        sys.path.insert(0, str(CODEC))
        self.processor = bar_processor(args.base)
        self.model = bar_model(args.base, self.device, self.dtype, "eager")
        restore_trainable(self.model, source_weights)
        if args.policy == "bar":
            self.load_codec(args)
        elif args.policy == "tree":
            self.load_tree(args, tree_config_path, report)
        self.model.eval()

    def load_codec(self, args):
        from actioncodec import ActionCodec

        if args.codec_run is None:
            raise ValueError("BAR inference requires --codec-run")
        report, checkpoint, config_hash, weights_hash = load_verified_best(args.codec_run, args.split)
        verified_path = args.codec_run / "best_verified.json"
        if (report["split_sha256"] != self.bar_config["split_sha256"]
                or self.bar_config["codec_weights_sha256"] != weights_hash
                or self.bar_config["codec_config_sha256"] != config_hash):
            raise ValueError("BAR requires its best ActionCodec and the matching full-dev verification")
        self.codec, info = ActionCodec.from_pretrained(checkpoint, local_files_only=True, use_safetensors=True,
                                                       output_loading_info=True)
        if any(info.get(key) for key in ("missing_keys", "unexpected_keys", "mismatched_keys", "error_msgs")):
            raise ValueError("Cannot restore the entire ActionCodec for BAR")
        self.codec.eval().to(self.device)
        self.manifest.update(codec_weights_sha256=weights_hash,
                             codec_verification_sha256=sha256_file(verified_path))

    def load_tree(self, args, tree_config_path, report):
        from robomimic_can_bar_eval import restore_trainable

        if (report["stage"] != args.stage or self.depth not in report["depths"]
                or report["bar_weights_sha256"] != self.digest
                or report["bar_config_sha256"] != self.manifest["bar_report_sha256"]):
            raise ValueError("Tree report does not match the requested stage, depth or BAR parent")
        if getattr(args, "labels", None) is not None:
            require_hash(args.labels, report["labels_sha256"])
        weights = args.tree_run / f"tree_{args.stage}.pt"
        require_hash(weights, report["weights_sha256"])
        text_lora = [p for p in self.model.vlm.text_model.parameters() if p.requires_grad]
        tree = make_tree(self.model, report["state_center"], report["state_scale"], seed=report["seed"],
                         joint=True, train_text_lora=False, checkpoint=False).to(self.device)
        for parameter in text_lora:
            parameter.requires_grad_(True)
        restore_trainable(tree, weights)
        self.model = tree
        self.digest = report["weights_sha256"]
        self.manifest.update(tree_weights_sha256=self.digest, tree_report_sha256=sha256_file(tree_config_path),
                             stage=args.stage, depth=args.depth, labels_sha256=report["labels_sha256"],
                             backbone_init=report["backbone_init"])

    @torch.no_grad()
    def __call__(self, observation):
        ids = (observation.session_id, observation.observation_id, observation.task, self.digest,
               observation.observation_id)
        if self.mode == "hold":
            plan = np.repeat(observation.state[None], HORIZON, axis=0)
        else:
            sample = dict(images=observation.images, cameras=observation.cameras, state=observation.state,
                          instruction=TASKS[observation.task])
            config = self.bar_config
            if self.mode == "bar":
                plan = bar_plan(self.model, self.processor, self.codec, sample, config["state_center"],
                                config["state_scale"], config["action_center"], config["action_scale"],
                                self.device, self.dtype)
            else:
                batch, state = model_inputs(self.processor, [sample], config, self.device, self.dtype)
                mixed = (torch.autocast("cuda", dtype=self.dtype) if self.device.type == "cuda" else nullcontext())
                with mixed:
                    output = self.model(batch, self.offset, state, exit_depth=self.depth)
                prediction = decode_tree(output, config["action_center"][:6], config["action_scale"][:6])
                return Plan(*ids, prediction["joints_rad"][0].cpu().numpy(),
                            prediction["gripper_open_probability"][0].cpu().numpy())
        return Plan(*ids, plan[:, :6], None, grip_mode="width_m", grip_width_m=plan[:, 6])


def joint_errors(records, selected):
    errors = np.concatenate([row[selected] for row in records], axis=0)
    if len(errors) == 0:
        return dict(commands=0, joint_mae_rad=None, joint_rmse_rad=None)
    mae, rmse = np.abs(errors).mean(axis=0), np.sqrt(np.square(errors).mean(axis=0))
    return dict(commands=len(errors), joint_mae_rad=mae.tolist(), joint_rmse_rad=rmse.tolist(),
                mean_joint_mae_rad=float(mae.mean()), mean_joint_rmse_rad=float(rmse.mean()))


def summarize(records, grip_mode):
    metrics = dict(all=joint_errors(records, "joint"), moving=joint_errors(records, "moving"))
    if grip_mode == "width_m":
        errors = np.concatenate([row["grip"] for row in records], axis=0)
        metrics["gripper_width_mae_mm"] = float(1000 * np.abs(errors).mean())
    else:
        intent = np.concatenate([row["intent"] for row in records])
        grip = np.concatenate([row["grip"] for row in records])[intent != 0]
        human_open = intent[intent != 0] == 1
        predicted_open = grip >= 0.5
        metrics["gripper_intent"] = dict(labeled=len(grip),
                                        brier=float(np.square(grip - human_open).mean()) if len(grip) else None,
                                        tp=int((predicted_open & human_open).sum()),
                                        tn=int((~predicted_open & ~human_open).sum()),
                                        fp=int((predicted_open & ~human_open).sum()),
                                        fn=int((~predicted_open & human_open).sum()))
    return metrics


GRIP_STABLE_STEPS = 3
PREMATURE_RELEASE_SCOPE = "reviewed_close_to_hold_end_v2"
WIDTH_SWITCH_MM = 2.
WIDTH_ANCHOR_SPREAD_MM = 1.4
WIDTH_SETTLED_SPREAD_MM = .6


def grip_changes(signal, mode):
    values = np.asarray(signal, dtype=float)
    if values.ndim != 1 or not np.isfinite(values).all():
        raise ValueError("Expected a finite sequence of grip predictions")
    n = GRIP_STABLE_STEPS
    if mode == "open_probability":
        opening = values >= .5
        return [(int(i), "open" if opening[i] else "close")
                for i in np.flatnonzero(opening[1:] != opening[:-1]) + 1
                if n <= i <= len(opening) - n and np.all(opening[i - n:i] != opening[i])
                and np.all(opening[i:i + n] == opening[i])]
    if mode != "width_m":
        raise ValueError(f"Unsupported grip representation: {mode}")
    return width_changes(1000 * values)


def width_changes(width_mm):
    """Detect cumulative jaw movement from a fixed plateau, with hysteresis."""
    changes, anchor, active, confirmed_at = [], None, 0, 0
    n = GRIP_STABLE_STEPS
    # Avoid representation noise at exactly 2 mm after conversion from metres.
    threshold = WIDTH_SWITCH_MM - 1e-9
    for end in range(n - 1, len(width_mm)):
        block = width_mm[end - n + 1:end + 1]
        center = np.median(block)
        if anchor is None:
            if np.ptp(block) <= WIDTH_ANCHOR_SPREAD_MM:
                anchor = center
            continue
        delta = block - anchor
        direction = 0
        if np.all(delta >= threshold):
            direction = 1
        elif np.all(delta <= -threshold):
            direction = -1
        if direction and direction != active:
            changes.append((end - n + 1, "open" if direction > 0 else "close"))
            anchor, active, confirmed_at = center, direction, end
        elif active > 0:
            anchor = max(anchor, center)
        elif active < 0:
            anchor = min(anchor, center)
        # Track the extreme after confirmation to allow a reversal. Only rearm
        # movement in the same direction after a settled plateau, not mid-ramp.
        if active and end - confirmed_at >= EXECUTE:
            plateau = width_mm[end - EXECUTE + 1:end + 1]
            if np.ptp(plateau) <= WIDTH_SETTLED_SPREAD_MM:
                anchor, active = np.median(plateau), 0
    return changes


def grip_switch_timing(signal, events, *, mode="open_probability", changes=None):
    """Match reviewed onsets to sustained switches in the concatenated R8 plans."""
    remaining = list(grip_changes(signal, mode) if changes is None else changes)
    observed = []
    previous = -1
    for event in events:
        index, direction = event["action_index"], event["direction"]
        if type(index) is not int or not previous < index < len(signal) or direction not in ("open", "close"):
            raise ValueError("Grip events need distinct ordered action indices and open/close directions")
        previous = index
        candidates = [(i, kind) for i, kind in remaining if kind == direction and abs(i - index) <= EXECUTE]
        if candidates:
            candidate = min(candidates, key=lambda item: (abs(item[0] - index), item[0]))
            remaining.remove(candidate)
            predicted = int(candidate[0])
        else:
            predicted = None
        observed.append(dict(event, predicted_action_index=predicted,
                             offset_commands=predicted - index if predicted is not None else None))
    return observed


def timing_summary(rows, events, *, mode="open_probability", hold_intervals=None):
    hold_intervals = hold_intervals or {}
    if set(hold_intervals) - set(events):
        raise ValueError("Hold intervals require reviewed events in the same episode")
    results, hold, phase_errors = {}, {}, {}
    for digest, reference in events.items():
        if digest not in rows or not reference:
            raise ValueError("Grip events must identify nonempty annotations in the selected partition")
        key = "grip" if mode == "open_probability" else "grip_width_prediction"
        signal = np.concatenate([entry[key] for entry in rows[digest]])
        changes = grip_changes(signal, mode)
        results[digest] = grip_switch_timing(signal, reference, mode=mode, changes=changes)
        if digest not in hold_intervals:
            continue
        start, stop = hold_intervals[digest]
        close = next((event["action_index"] for event in reference if event["direction"] == "close"), None)
        release = next((event["action_index"] for event in reference if event["direction"] == "open"), None)
        if (type(start) is not int or type(stop) is not int or close is None or release is None
                or not 0 <= close < start < stop <= release < len(signal)):
            raise ValueError("Expected a reviewed hold strictly between closing and release")
        if mode == "open_probability":
            held = signal[start:stop] < .5
        else:
            measured = np.concatenate([entry["grip_width_target"] for entry in rows[digest]])
            held = np.abs(signal[start:stop] - measured[start:stop]) * 1000 <= WIDTH_SWITCH_MM
        hold[digest] = dict(commands=len(held), consistent_commands=int(held.sum()),
                            premature_open_indices=[i for i, direction in changes
                                                    if direction == "open" and close <= i < stop])
        if "joint" in rows[digest][0]:
            joint = np.concatenate([entry["joint"] for entry in rows[digest]])
            for phase, selected in (("close", joint[close:start]), ("hold", joint[start:stop]),
                                    ("open", joint[release:release + EXECUTE])):
                phase_errors.setdefault(phase, []).append({"joint": selected})
    by_direction = {}
    hz = ATTRS["fps_target"]
    for direction in ("close", "open"):
        offsets = [entry["offset_commands"] for episode in results.values() for entry in episode
                   if entry["direction"] == direction]
        matched = np.asarray([value for value in offsets if value is not None], dtype=float)
        by_direction[direction] = dict(reviewed=len(offsets), matched=len(matched),
                                       missed_in_tolerance=len(offsets) - len(matched),
                                       median_signed_commands=float(np.median(matched)) if len(matched) else None,
                                       mean_absolute_commands=float(np.abs(matched).mean()) if len(matched) else None,
                                       median_signed_ms=float(np.median(matched) * 1000 / hz) if len(matched) else None,
                                       mean_absolute_ms=float(np.abs(matched).mean() * 1000 / hz) if len(matched) else None)
    commands = sum(x["commands"] for x in hold.values())
    consistent = sum(x["consistent_commands"] for x in hold.values())
    return dict(tolerance_commands=EXECUTE, stable_commands=GRIP_STABLE_STEPS, nominal_hz=hz,
                grip_mode=mode, width_threshold_mm=WIDTH_SWITCH_MM if mode == "width_m" else None,
                switch_detector="anchored_width_v2" if mode == "width_m" else "stable_intent_v1",
                premature_release_scope=PREMATURE_RELEASE_SCOPE,
                by_direction=by_direction, per_episode=results,
                premature_release=dict(episodes=sum(bool(x["premature_open_indices"]) for x in hold.values()),
                                       reviewed_episodes=len(hold)),
                hold_consistency=dict(reviewed_commands=commands, consistent_commands=consistent,
                                      rate=consistent / commands if commands else None, per_episode=hold),
                phase_joint_errors={phase: joint_errors(values, "joint") for phase, values in phase_errors.items()})


def replay(args):
    split = json.loads(args.split.read_text())
    split_hash = sha256_file(args.split)
    events_path = getattr(args, "grip_events", None)
    events = None
    if events_path is not None:
        if args.policy not in ("tree", "bar") or args.max_windows:
            raise ValueError("Grip timing requires BAR or Tree and full consecutive R8 replay")
        events = json.loads(events_path.read_text())
        if events["split_sha256"] != split_hash or events["partition"] != args.partition:
            raise ValueError("Reviewed grip events belong to a different split or partition")
        if not events["episodes"]:
            raise ValueError("Grip timing requires at least one reviewed event")
    dataset = Windows(args.root, split, args.partition, stride=EXECUTE)
    predictor = ReplayPolicy(args, split)
    runner = ObservationRunner(predictor, session_id="offline_replay", task=split["task"],
                               checkpoint_id=predictor.digest, grip_mode=predictor.grip_mode,
                               max_age_ns=int(args.max_latency_s * 1e9))
    limit = min(args.max_windows, len(dataset)) if args.max_windows else len(dataset)
    indices = np.linspace(0, len(dataset) - 1, limit, dtype=int)
    labels = json.loads(args.labels.read_text()) if args.labels else {}
    if args.labels:
        for episode in dataset.episodes:
            intent = np.asarray(labels.get(episode["sha256"]))
            if intent.shape != (episode["rows"],) or not np.isin(intent, [-1, 0, 1]).all():
                raise ValueError(f"Invalid grip labels for {episode['file']}")
    rows, latency = {}, []
    bank = sha256()
    for obs_id, index in enumerate(indices):
        sample = dataset[int(index)]
        start_ns = monotonic_ns()
        observation = Observation("offline_replay", obs_id, split["task"], start_ns,
                                  sample["cameras"], sample["images"], sample["state"],
                                  observation_stamps_ns(sample["timestamps"]))
        arm, grip = runner.run(observation)
        latency.append((monotonic_ns() - start_ns) / 1e6)
        n = int(sample["valid"][:EXECUTE].sum())
        target = sample["target"][:n]
        previous = np.vstack((sample["state"][None], target[:-1]))
        moving = (np.abs(target[:, :6] - previous[:, :6]).max(axis=-1) > args.motion_rad)
        joint_error = arm[:n] - target[:, :6]
        digest = sample["episode_sha256"]
        bank.update(f"{digest}:{sample['start']}:{n}\n".encode())
        record = dict(joint=joint_error, moving=joint_error[moving])
        if predictor.grip_mode == "width_m":
            record["grip"] = grip[:n] - target[:, 6]
            if events is not None:
                record.update(grip_width_prediction=grip[:n], grip_width_target=target[:, 6])
        else:
            start = sample["start"]
            record["grip"] = grip[:n]
            record["intent"] = np.asarray(labels[digest][start:start + n]) if args.labels else np.zeros(n)
        rows.setdefault(digest, []).append(record)
    all_rows = [entry for episode in rows.values() for entry in episode]
    result = dict(status="completed", scope="offline_observations_only", task=split["task"],
                partition=args.partition, windows=len(indices), policy=args.policy,
                checkpoint_id=predictor.digest, horizon=HORIZON, execute=EXECUTE,
                split_sha256=split_hash, evaluation_bank_sha256=bank.hexdigest(), grip_mode=predictor.grip_mode,
                motion_rad_per_command=args.motion_rad, paths_verified=predictor.manifest,
                labels_sha256=sha256_file(args.labels) if args.labels else None,
                latency_ms=dict(p50=float(np.median(latency)), p95=float(np.percentile(latency, 95))),
                metrics=summarize(all_rows, predictor.grip_mode),
                per_episode={digest: summarize(records, predictor.grip_mode) for digest, records in rows.items()})
    if events is not None:
        result["grip_events_sha256"] = sha256_file(events_path)
        result["metrics"]["gripper_switch_timing"] = timing_summary(
            rows, events["episodes"], mode=predictor.grip_mode, hold_intervals=events.get("hold_intervals"))
    return result


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("split", type=Path)
    parser.add_argument("--out", required=True, type=Path)
    parser.add_argument("--policy", choices=("hold", "bar", "tree"), required=True)
    parser.add_argument("--partition", choices=("dev", "test"), default="dev")
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--base", type=Path)
    parser.add_argument("--bar-run", type=Path)
    parser.add_argument("--tree-run", type=Path)
    parser.add_argument("--codec-run", type=Path)
    parser.add_argument("--stage", choices=("final_only", "joint"))
    parser.add_argument("--depth", type=int, choices=(8, 16, 24))
    parser.add_argument("--labels", type=Path)
    parser.add_argument("--grip-events", type=Path, help="Reviewed grip onsets for full BAR or Tree replay")
    parser.add_argument("--motion-rad", type=float, default=0.01)
    parser.add_argument("--max-latency-s", type=float, default=30)
    parser.add_argument("--max-windows", type=int, default=0, help="Uniform subset for a smoke test")
    args = parser.parse_args()
    if (args.max_windows < 0 or not np.isfinite(args.motion_rad) or args.motion_rad <= 0
            or not np.isfinite(args.max_latency_s) or args.max_latency_s <= 0):
        parser.error("Positive motion and latency bounds are required, and max-windows must be nonnegative")
    if args.grip_events and (args.policy not in ("bar", "tree") or args.max_windows):
        parser.error("--grip-events requires a full BAR or Tree replay")
    if args.out.exists():
        raise FileExistsError(args.out)
    result = replay(args)
    write_new_json(args.out, result)
    print(json.dumps(result["metrics"], ensure_ascii=False))


if __name__ == "__main__":
    main()
