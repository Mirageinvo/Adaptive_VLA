"""Repeat K-28 on fixed Square windows with Tree, uniform geometry, or Flat features."""
import argparse
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import torch

import k34_train

from robomimic_can_replay import checked_source, environment, episode, sha256
from robomimic_measurements import freeze_arm, linked_parent
from robomimic_square_tree import matched_windows, window_inputs
from robomimic_square_tree_exits import load_trained
from robomimic_square_aa_trace import save_trace
from smolvla_prepare import read
from tree_ablation_manifest import freeze_json
from tree_mechanisms_cache import capture, load_cache
from tree_mechanisms_k35_panel import check_stages
from tree_mechanisms_probes import HORIZON, fit_probe, paired_pose_errors, pose_errors, sample_batch
from tree_mechanisms_square import load_square


DEPTHS = (8, 16, 24)
NODE_COUNTS = (4, 8, 16)
PHASES = ("approach", "grasp", "carry", "insertion")


def fixed_window_indices(windows, split, saved):
    """Resolve recorded demo and step identities, independently of window ordering."""
    candidates = {}
    for i, (task, demo, step) in enumerate(windows.splits[split]):
        key = (str(demo), int(step))
        if task != "square" or key in candidates:
            raise ValueError(f"Unexpected or duplicate {split} window: {task}, {key}")
        candidates[key] = i
    wanted = list(zip(saved["demo"].astype(str), saved["start"].astype(int), strict=True))
    if not wanted or len(wanted) != len(set(wanted)):
        raise ValueError(f"Empty or duplicate windows in the frozen {split} bank")
    missing = set(wanted) - candidates.keys()
    if missing:
        raise ValueError(f"{split} windows missing from this checkpoint: {sorted(missing)[:5]}")
    return [candidates[key] for key in wanted]


def temporal_control(data, mode):
    """Pool adjacent Flat queries and set exact uniform intervals when requested."""
    result = dict(data)
    if mode == "tree":
        return result
    if mode not in ("flat", "uniform"):
        raise ValueError(f"Unknown pose control: {mode}")
    for depth, count in zip(DEPTHS, NODE_COUNTS, strict=True):
        key = f"h{depth}"
        h = data[key]
        if h.ndim != 3 or h.shape[1] != (16 if mode == "flat" else count):
            raise ValueError(f"Unexpected {mode} features at L{depth}: {h.shape}")
        if mode == "flat":
            result[key] = h.reshape(len(h), count, 16 // count, h.shape[-1]).mean(axis=2)
        edges = np.linspace(0, HORIZON, count + 1, dtype=np.float32)
        intervals = np.stack((edges[:-1], edges[1:]), axis=-1)
        result[f"iv{depth}"] = np.broadcast_to(intervals, (len(h), count, 2)).copy()
    return result


@torch.inference_mode()
def extract_matched(policy, windows, saved, split):
    keys = [f"{name}{depth}" for depth in DEPTHS for name in ("h", "iv")]
    features = {key: [] for key in keys}
    for row, index in enumerate(fixed_window_indices(windows, split, saved)):
        inputs, states, target, valid = window_inputs(policy, windows, split, index, include_valid=True)
        np.testing.assert_array_equal(states[0], saved["state"][row])
        np.testing.assert_array_equal(target[0].cpu().numpy(), saved["actions"][row])
        np.testing.assert_array_equal(valid[0].cpu().numpy(), saved["valid"][row])
        selected = capture(policy, inputs, states)
        for key in keys:
            features[key].append(selected[key][0].cpu().numpy())
    return {**saved, **{key: np.stack(rows) for key, rows in features.items()}}


def check_flat_budget(manifest, parent, reference):
    # A 24-only control can have the same architecture, step count and BAR as a joint model.
    if (manifest.get("control_of") or manifest.get("depths") != list(DEPTHS)
            or manifest.get("loss") != k34_train.LOSS
            or manifest.get("accumulation") != 4 or parent.get("accumulation") != 4
            or manifest.get("include_tail_windows", False) or parent.get("include_tail_windows", False)
            or parent.get("window_counts") != reference["window_counts"]
            or manifest.get("split_regularization", {}).get("mode", "none") != "none"):
        raise ValueError("Expected joint Flat exits with the registered Square training budget and windows")


def load_flat(run, device, dataset, reference, *, expected_policy_seed=None):
    path = run / "train.json"
    manifest = read(path)
    entry = freeze_arm(path, 24)
    if expected_policy_seed is not None and entry["seed"] != expected_policy_seed:
        raise ValueError(f"Expected Flat policy seed {expected_policy_seed}, got {entry['seed']}")
    parent_path, parent = linked_parent(path, manifest, "source", "source")
    bar_path, _ = linked_parent(parent_path, parent, "base_run", "base")
    check_flat_budget(manifest, parent, reference)
    if (entry["task"] != "square" or entry["mode"] != "k34_flat_attn24_exits" or entry["step"] != 4500
            or parent.get("mode") != "flat_attn24" or parent["step"] != 16000 or parent["seed"] != entry["seed"]
            or (manifest["warm_updates"], manifest["main_updates"]) != (500, 4000)
            or entry["policy"]["execute"] != 8 or entry["policy"]["temporal_ensemble"]
            or manifest["dataset_sha256"] != reference["dataset_sha256"]
            or sha256(bar_path) != reference["bar"]["train_sha256"]):
        raise ValueError("Expected a matched-budget Flat K-34 checkpoint from the same Square BAR and data")
    policy, training, _ = load_trained(SimpleNamespace(run=run, device=device, profile="v100"))
    windows, _ = matched_windows(training, dataset)
    return policy, windows, entry


def phase_labels(dataset, digest, valid):
    """Label future state times after contact, lift and near-peg events."""
    from robomimic_square_routing_phases import LIFT_M, PEG_XY_M, square_entities

    per_demo = {}
    with checked_source(dataset, digest, task="square") as (source, metadata, _):
        with environment(metadata, 101) as env:
            for demo in np.unique(valid["demo"]):
                _, states, initial = episode(source["data"], str(demo))
                env.reset()
                env.reset_to(initial)
                task, nut, gripper = square_entities(env)
                sim = task.sim
                nut_body = task.obj_body_id[nut.name]
                phase = 0
                labels = []
                for i, state in enumerate(states):
                    sim.set_state_from_flattened(state)
                    sim.forward()
                    p = sim.data.body_xpos[nut_body]
                    if i == 0:
                        z0 = float(p[2])
                    held = task._check_grasp(gripper=gripper, object_geoms=nut.contact_geoms)
                    if phase == 0 and held:
                        phase = 1
                    if phase == 1 and held and p[2] - z0 >= LIFT_M:
                        phase = 2
                    if phase == 2 and held and np.linalg.norm(p[:2] - sim.data.body_xpos[task.peg1_body_id, :2]) <= PEG_XY_M:
                        phase = 3
                    labels.append(phase)
                per_demo[demo] = labels
    return np.asarray([per_demo[demo][t + 1:t + 1 + HORIZON]
                       for demo, t in zip(valid["demo"], valid["start"], strict=True)])


def phase_errors(errors, labels):
    result = {}
    for i, name in enumerate(PHASES):
        selected = labels == i
        if selected.any():
            metrics = {arm: dict(p50=np.median(value[selected], axis=0).tolist(),
                                 p95=np.percentile(value[selected], 95, axis=0).tolist())
                       for arm, value in errors.items()}
            result[name] = dict(state_times=int(selected.sum()), windows=int(selected.any(axis=1).sum()), models=metrics)
        else:
            result[name] = dict(state_times=0, windows=0, models={})
    return result


@torch.no_grad()
def predictions(model, data, device, nested):
    positions, rotations, errors = [], [], []
    for start in range(0, len(data["demo"]), 64):
        batch = sample_batch(data, slice(start, start + 64), device)
        position, rotation = model(batch, nested=nested)
        distance, angle = pose_errors((position, rotation), batch)
        positions.append(position.cpu().numpy())
        rotations.append(rotation.cpu().numpy())
        errors.append(torch.stack((1000 * distance, torch.rad2deg(angle)), dim=-1).cpu().numpy())
    return np.concatenate(positions), np.concatenate(rotations), np.concatenate(errors)


@torch.no_grad()
def position_landmarks(model, batch):
    """Recover the actual position knots used by the trained nested probe."""
    residuals = []
    hooks = [head.register_forward_hook(lambda _, inputs, output: residuals.append(output[0, :, :3].cpu().numpy()))
             for head in model.heads]
    try:
        dense, _ = model(batch, nested=True)
    finally:
        for hook in hooks:
            hook.remove()
    initial = batch["position"][0, 0].cpu().numpy()
    points, times, levels = {0: initial}, {0: 0.0}, {}
    for level, depth in enumerate(DEPTHS):
        ends = batch[f"iv{depth}"][0, ::(1 if level == 0 else 2), 1].cpu().numpy()
        for j, (end, residual) in enumerate(zip(ends, residuals[level], strict=True)):
            if level == 0:
                index, anchor = 4 * (j + 1), initial
            else:
                stride = 4 >> level
                index = stride * (2 * j + 1)
                left, right = index - stride, index + stride
                alpha = np.clip((end - times[left]) / (times[right] - times[left]), 0, 1)
                anchor = (1 - alpha) * points[left] + alpha * points[right]
            times[index], points[index] = end, anchor + 0.1 * residual
        indices = sorted(points)
        levels[depth] = (np.array([times[i] for i in indices]), np.stack([points[i] for i in indices]))
    grid, positions = levels[24]
    expected = np.stack([np.interp(np.arange(1, 21), grid, v) for v in positions.T], axis=-1)
    np.testing.assert_allclose(expected, dense[0].cpu().numpy(), atol=1e-6, rtol=0)
    return levels


def plot_trajectory(path, forecast, levels):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(3, 1, sharex=True, figsize=(7, 6), layout="constrained")
    reference = forecast["position"][0]
    direct = np.vstack((reference[:1], forecast["direct_position"][0]))
    for coordinate, ax in enumerate(axes):
        origin = reference[0, coordinate]
        ax.plot(np.arange(21), 1000 * (reference[:, coordinate] - origin), color="black", label="Recorded")
        ax.plot(np.arange(21), 1000 * (direct[:, coordinate] - origin), "--", color="#8a5aa6", label="Direct")
        for depth, color in zip(DEPTHS, ("#a5bacd", "#5b92b8", "#114a70"), strict=True):
            times, positions = levels[depth]
            ax.plot(times, 1000 * (positions[:, coordinate] - origin), color=color, marker=".", label=f"Nested L{depth}")
        ax.set_ylabel(f"{'XYZ'[coordinate]} (mm)")
    axes[0].legend(ncol=3, fontsize=8)
    axes[-1].set_xlabel("State step")
    fig.suptitle(f"Square · {forecast['demo'][0]}, step {forecast['start'][0]}")
    fig.savefig(path)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--plan", type=Path, required=True, help="The completed reference study with its frozen X07 windows")
    parser.add_argument("--run", type=Path, help="Checkpoint to replay on the reference bank")
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--device", required=True)
    parser.add_argument("--variant", choices=("tree", "uniform", "flat"), required=True)
    parser.add_argument("--phase-metrics", action="store_true", help="Label held-out times from simulation contacts")
    parser.add_argument("--plot", action="store_true", help="Export the first fixed validation window as a PDF")
    args = parser.parse_args()
    if args.variant == "flat" and args.run is None:
        parser.error("Flat requires its trained --run checkpoint")
    plan = read(args.plan)
    inputs = check_stages(args.plan.parent, sha256(args.plan), "X07")
    cache = args.plan.parent / "X07" / "cache_manifest.json"
    reference = read(cache)["contract"]["source"]
    dataset = Path(plan["dataset"])
    data = {split: load_cache(cache, split) for split in ("train", "valid")}
    if tuple(len(data[split]["demo"]) for split in ("train", "valid")) != (512, 160):
        raise ValueError("Expected the registered 512+160-window K-28 bank")
    entry = reference["k34"]
    if args.run is not None:
        if args.variant == "flat":
            policy, windows, entry = load_flat(args.run, args.device, dataset, reference)
        else:
            policy, windows, source = load_square(args.run, args.device, dataset)
            if source["dataset_sha256"] != reference["dataset_sha256"] or source["bar"] != reference["bar"]:
                raise ValueError("Tree source uses different data or a different BAR")
            entry = source["k34"]
        data = {split: extract_matched(policy, windows, saved, split) for split, saved in data.items()}
        del policy
    data = {split: temporal_control(saved, args.variant) for split, saved in data.items()}
    valid = data["valid"]
    labels = phase_labels(dataset, reference["dataset_sha256"], valid) if args.phase_metrics else None
    args.out.mkdir(parents=True, exist_ok=False)
    errors, models = {}, {}
    landmarks = None
    forecast = {key: valid[key] for key in ("demo", "start", "position", "rotation")}
    for label, nested in (("nested", True), ("direct", False)):
        model, history = fit_probe(data["train"], data["valid"], steps=plan["probe_updates"],
                                   device=args.device, seed=plan["seed"], nested=nested)
        path = args.out / f"{label}.pt"
        torch.save({key: value.detach().cpu() for key, value in model.state_dict().items()}, path)
        models[label] = dict(weights=path.name, sha256=sha256(path), metrics=history,
                             parameters=sum(param.numel() for param in model.parameters()))
        position, rotation, errors[label] = predictions(model, valid, args.device, nested)
        forecast.update({f"{label}_position": position, f"{label}_rotation": rotation, f"{label}_errors": errors[label]})
        if nested and args.plot:
            landmarks = position_landmarks(model, sample_batch(valid, slice(0, 1), args.device))
    path = args.out / "forecasts.npz"
    if labels is not None:
        forecast["phase"] = labels
    save_trace(path, forecast)
    if landmarks is not None:
        plot_trajectory(args.out / "trajectory.pdf", forecast, landmarks)
    first8 = None if labels is None else phase_errors({k: v[:, :8] for k, v in errors.items()}, labels[:, :8])
    freeze_json(args.out / "pose_control.json", dict(
        runner_sha256=sha256(Path(__file__)), phase_metrics_first8=first8,
        status="completed", variant=args.variant, source=entry, reference_seed=plan["seed"],
        plan_sha256=sha256(args.plan), inputs=inputs, probe_updates=plan["probe_updates"], models=models,
        forecasts_sha256=sha256(path), phase_metrics=phase_errors(errors, labels) if labels is not None else None,
        windows={split: list(zip(saved["demo"].astype(str).tolist(), saved["start"].astype(int).tolist(), strict=True))
                 for split, saved in data.items()},
        paired_pose=paired_pose_errors(errors["nested"], errors["direct"], valid["demo"])))


if __name__ == "__main__":
    main()
