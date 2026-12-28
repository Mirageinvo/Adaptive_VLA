"""Compare held-out Square prefix errors by demonstration and physical phase."""
import argparse
from collections import defaultdict
from pathlib import Path

import numpy as np
import torch
import h5py

import k21_model
from robomimic_can_replay import environment, episode, sha256, write_json
from robomimic_square_progress import LIFT_M, PEG_XY_M, SquareProgress, motion_phase
from robomimic_square_tree import matched_windows, window_inputs
from robomimic_square_tree_exits import POSITION_OFFSET
from smolvla_prepare import read
from square_progressive_flat_eval import ARMS, load_matched_policy


METRICS = ("position_mae", "rotation_mae", "gripper_bce", "gripper_error_rate")


def demonstration_phases(dataset, meta, demos):
    with h5py.File(dataset, "r") as archive:
        phases = {}
        with environment(meta, 101) as env:
            for demo in demos:
                _, states, initial = episode(archive["data"], demo)
                env.reset()
                env.reset_to(initial)
                progress = SquareProgress(env)
                sim = env.base_env.sim
                for index, state in enumerate(states):
                    sim.set_state_from_flattened(state)
                    sim.forward()
                    progress.step(index)
                phases[demo] = progress.first_steps
    return phases


def distribution(values):
    values = np.asarray(values, dtype=float)
    if not len(values):
        return dict(count=0)
    p95, p99 = np.quantile(values, [.95, .99])
    return dict(count=len(values), mean=float(values.mean()), p95=float(p95), p99=float(p99))


def summarize(rows):
    groups = defaultdict(list)
    windows = defaultdict(list)
    for row in rows:
        demo = row["demo"]
        for key in ("all", f"demo:{demo}"):
            windows[key].append(row["commands"])
        for command in row["commands"]:
            for key in ("all", f"demo:{demo}", f"phase:{command['phase']}"):
                groups[key].append(command)
    output = {}
    for key, commands in groups.items():
        output[key] = dict(commands=len(commands), errors={})
        for metric in METRICS:
            values = [r[metric] for r in commands if r[metric] is not None]
            result = distribution(values)
            if key in windows:
                samples = [[r[metric] for r in window if r[metric] is not None] for window in windows[key]]
                result["window_means"] = distribution([np.mean(sample) for sample in samples if sample])
            output[key]["errors"][metric] = result
    return output


@torch.inference_mode()
def errors(policy, windows, indices, phases, depth):
    rows = []
    for index in indices:
        _, demo, start = windows.splits["valid"][index]
        inputs, state, target, valid = window_inputs(policy, windows, "valid", index, include_valid=True)
        with torch.autocast(policy.device.type, dtype=policy.dtype):
            prediction = policy.model.forward_all(inputs, POSITION_OFFSET, k21_model.state11(state))["exits"][depth]
        movement = (prediction["arm"][0].float() - target[0, :, :6].float()).abs()
        grip = target[0, :, 6]
        logits = prediction["grip_logit"][0].float()
        bce = torch.nn.functional.binary_cross_entropy_with_logits(logits, (grip > 0).float(), reduction="none")
        wrong = (logits > 0) != (grip > 0)
        measurements = torch.stack((movement[:, :3].mean(-1), movement[:, 3:].mean(-1), bce,
                                    wrong.float(), valid[0].float(), (grip != 0).float()), dim=1).cpu().tolist()
        commands = [dict(step=start + t, phase=motion_phase(phases[demo], start + t),
                         position_mae=pos, rotation_mae=rot, gripper_bce=loss if grip_valid else None,
                         gripper_error_rate=miss if grip_valid else None)
                    for t, (pos, rot, loss, miss, keep, grip_valid) in enumerate(measurements[:policy.execute]) if keep]
        rows.append(dict(index=index, demo=demo, start=start, commands=commands))
    return rows


def run(args):
    contract = read(args.pilot / "pilot.json")
    dataset, demo_steps, outputs = None, None, {}
    for mode in ARMS:
        policy, parent, report, manifest, _ = load_matched_policy(args, mode)
        windows, _ = matched_windows(parent, args.dataset)
        if dataset is None:
            dataset = report["dataset_sha256"]
            demos = windows.episode_splits["square"]["valid"]
            demo_steps = demonstration_phases(windows.sources["square"], parent["env_metadata"], demos)
        indices = report["validation_windows"]
        keys = {key: i for i, key in enumerate(windows.splits["valid"])}
        phase_indices = set()
        for demo, milestones in demo_steps.items():
            landmarks = [0, *[step for step in milestones.values() if step is not None]]
            for step in landmarks:
                key = ("square", demo, step)
                if key in keys:
                    phase_indices.add(keys[key])
        rows = errors(policy, windows, sorted(set(indices) | phase_indices), demo_steps, args.depth)
        outputs[mode] = dict(weights_sha256=report["weights_sha256"], rows=rows,
                             frozen_validation=summarize([r for r in rows if r["index"] in indices]),
                             phase_landmarks=summarize([r for r in rows if r["index"] in phase_indices]))
        del policy
        torch.cuda.empty_cache()
    comparisons = {}
    for panel in ("frozen_validation", "phase_landmarks"):
        tree, flat = (outputs[mode][panel] for mode in ARMS)
        if tree.keys() != flat.keys():
            raise ValueError("The model panels use different demonstrations or phases")
        comparisons[panel] = {}
        for key, group in tree.items():
            comparisons[panel][key] = {}
            for metric, left in group["errors"].items():
                right = flat[key]["errors"][metric]
                if left["count"] != right["count"]:
                    raise ValueError("The model panels use different action masks")
                if left["count"]:
                    comparisons[panel][key][metric] = {stat: left[stat] - right[stat]
                                                        for stat in ("mean", "p95", "p99")}
    return dict(status="completed", seed=contract["seed"], updates=contract["updates"], depth=args.depth,
                pilot_sha256=sha256(manifest), dataset_sha256=dataset,
                lift_m=LIFT_M, near_peg_xy_m=PEG_XY_M, demonstration_milestones=demo_steps, arms=outputs,
                tree_minus_progressive_flat=comparisons,
                notes="Normalized command errors, descriptive quantiles. Landmark windows are selected from the simulator states.")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("pilot", "base", "out"):
        parser.add_argument(f"--{key}", type=Path, required=True)
    parser.add_argument("--dataset", type=Path)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--depth", type=int, choices=(16, 24), default=16)
    args = parser.parse_args()
    args.profile = "v100"
    write_json(args.out, run(args))


if __name__ == "__main__":
    main()
