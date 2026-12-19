"""Measure where Square Tree queries look and which commands their intervals cover."""

import argparse
from pathlib import Path

import numpy as np

from robomimic_actions import EXECUTE, HORIZON
from robomimic_can_replay import PROPRIO, SQUARE_ROOT, checked_source, environment, episode, lock_output, sha256, write_json
from robomimic_square_attention_maps import CAMERAS, CAMERA_LABELS, capture, selected_maps
from robomimic_square_map_metrics import aggregate
from robomimic_square_tree_exits import load_trained
from robomimic_tasks import TASKS


PHASES = ("approach", "carry", "near_peg")
OBJECTS = ("nut", "peg", "gripper")
LIFT_M, PEG_XY_M = .025, .05


def named_arm(value):
    label, separator, path = value.partition("=")
    if not separator or not label.replace("_", "").isalnum() or not path:
        raise argparse.ArgumentTypeError("Expected LABEL=CHECKPOINT")
    return label, Path(path)


def square_entities(env):
    task = env.base_env
    nut = task.nuts[0]
    return task, nut, task.robots[0].gripper


def phase_indices(env, states):
    task, nut, gripper = square_entities(env)
    body = task.obj_body_id[nut.name]
    sim = task.sim
    grasp, carry, close = [], [], []
    initial_z = None
    for t, state in enumerate(states):
        sim.set_state_from_flattened(state)
        sim.forward()
        pos = sim.data.body_xpos[body]
        if initial_z is None:
            initial_z = float(pos[2])
        held = task._check_grasp(gripper=gripper, object_geoms=nut.contact_geoms)
        if held:
            grasp.append(t)
        if held and pos[2] - initial_z >= LIFT_M:
            xy = np.linalg.norm(pos[:2] - sim.data.body_xpos[task.peg1_body_id, :2])
            (close if xy <= PEG_XY_M else carry).append(t)
    result = {}
    if grasp:
        result["approach"] = max(0, grasp[0] - EXECUTE)
    if carry:
        result["carry"] = carry[0]
    close = [t for t in close if not carry or t > carry[0]]
    if close:
        result["near_peg"] = close[0]
    return result


def camera_masks(env, images):
    from mujoco import mjtObj

    task, nut, gripper = square_entities(env)
    sim = task.sim
    body = sim.model.geom_bodyid
    slots = gripper.values() if isinstance(gripper, dict) else (gripper,)
    hand = [sim.model.geom_name2id(name) for g in slots for name in (*g.contact_geoms, *g.visual_geoms)]
    ids = dict(nut=np.flatnonzero(body == task.obj_body_id[nut.name]),
               peg=np.flatnonzero(body == task.peg1_body_id), gripper=hand)
    masks = {key: [] for key in OBJECTS}
    errors = []
    for cam, reference in zip(CAMERAS, images, strict=True):
        height, width = reference.shape[:2]
        rgb = sim.render(width=width, height=height, camera_name=cam)[::-1]
        error = float(np.abs(rgb.astype(np.float32) - reference).mean())
        if error > 2.5:
            raise RuntimeError(f"{cam}: segmentation RGB differs from the archive by {error:.2f}/255")
        errors.append(error)
        seg = sim.render(width=width, height=height, camera_name=cam, segmentation=True)[::-1]
        is_geom = seg[..., 0] == int(mjtObj.mjOBJ_GEOM)
        for key in OBJECTS:
            masks[key].append(is_geom & np.isin(seg[..., 1], ids[key]))
    return {key: np.stack(values) for key, values in masks.items()}, errors


def token_coverage(masks, side, fraction):
    _, h, w = masks.shape

    def pixel_weights(size):
        edges = np.linspace(0, size * fraction, side + 1)
        pixels = np.arange(size)
        overlap = np.minimum(edges[1:, None], pixels + 1) - np.maximum(edges[:-1, None], pixels)
        return overlap.clip(min=0) / np.diff(edges)[:, None]

    if side < 1 or not 0 < fraction <= 1:
        raise ValueError("Invalid token-grid extent")
    return np.einsum("yh,chw,xw->cyx", pixel_weights(h), masks, pixel_weights(w), optimize=True)


def joint_metrics(rec, masks):
    p = rec["prob_24"][:, -16:].mean(axis=0, dtype=np.float64)
    w = rec["leaf_weights"].astype(np.float64)
    np.testing.assert_allclose(p.sum((1, 2, 3)), 1, atol=1e-5)
    np.testing.assert_allclose(w.sum(1), 1, atol=1e-5)
    near = w[:EXECUTE].mean(0)
    late = w[EXECUTE:].mean(0)
    near_map, late_map = np.einsum("tn,ncyx->tcyx", np.stack((near, late)), p)
    width = np.diff(rec["leaves"], axis=1)[:, 0]
    metrics = dict(near_wrist_mass=float(near_map[1].sum()), late_wrist_mass=float(late_map[1].sum()),
                   near_max_leaf_weight=float(near.max()), late_max_leaf_weight=float(late.max()),
                   leaf_width_std_steps=float(width.std()), leaf_width_min_steps=float(width.min()),
                   leaf_width_max_steps=float(width.max()), near_late_tv=float(.5 * abs(near_map - late_map).sum()))
    for key in OBJECTS:
        coverage = token_coverage(masks[key], int(rec["grid_side"]), float(rec["image_fraction_covered"]))
        if not coverage.any():
            continue
        for label, values in (("near", near_map), ("late", late_map)):
            mass = float((values * coverage).sum())
            expected = float(coverage.mean((1, 2)) @ values.sum((1, 2)))
            metrics[f"{label}_{key}_mass"] = mass
            metrics[f"{label}_{key}_above_camera_uniform"] = mass - expected
        metrics[f"near_minus_late_{key}_mass"] = metrics[f"near_{key}_mass"] - metrics[f"late_{key}_mass"]
    return metrics


def plot_examples(path, examples):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.cm import ScalarMappable
    from matplotlib.colors import Normalize

    fig, axes = plt.subplots(2 * len(examples), 5, figsize=(14, 4 * len(examples)), squeeze=False,
                             layout="constrained", gridspec_kw=dict(width_ratios=[1.5, 1, 1, 1, 1]))
    panels = []
    for demo, phase, step, rec, masks in examples:
        near = selected_maps(rec, (8, 16, 24))
        late_leaf = int(rec["leaf_weights"][EXECUTE:].mean(0).argmax())
        late = rec["prob_24"][:, 12 + late_leaf].mean(0)
        panels.append((demo, phase, step, rec, np.concatenate((near, late[None])), late_leaf, masks))
    norm = Normalize(0, max(float(panel[4].max()) for panel in panels))
    for i, (demo, phase, step, rec, heat, late_leaf, masks) in enumerate(panels):
        near_leaf = int(rec["branch_indices"][-1])
        for cam, image in enumerate(rec["images"]):
            time, *maps = axes[2 * i + cam]
            if cam == 0:
                time.axvspan(0, EXECUTE, color="#e2e8f0")
                for y, level in enumerate(("leaves", "mid", "root")):
                    for node, (lo, hi) in enumerate(rec[level]):
                        color = "#d97706" if level == "leaves" and node == near_leaf else "#517793"
                        if level == "leaves" and node == late_leaf and late_leaf != near_leaf:
                            color = "#8b5fb8"
                        time.barh(y, hi - lo, left=lo, height=.52, color=color, edgecolor="white")
                time.set(xlim=(0, HORIZON), yticks=(0, 1, 2), yticklabels=("Leaves", "Mid", "Roots"),
                         xlabel="Plan step", title=f"{phase} · {demo}, t={step}")
            else:
                time.axis("off")
                time.text(.04, .8, "Shaded 0–8 · executed prefix\nAmber · largest first-8 weight\nPurple · largest later weight\nGreen outline · nut\nCyan outline · peg",
                          va="top", transform=time.transAxes, fontsize=9)
            for ax, m, label in zip(maps, heat[:, cam], ("Root · L8", "Mid · L16", "Near leaf · L24", "Later leaf · L24")):
                h, w = image.shape[:2]
                fraction = float(rec["image_fraction_covered"])
                ax.imshow(image, extent=(0, w, h, 0))
                ax.imshow(m, extent=(0, w * fraction, h * fraction, 0), cmap="magma", norm=norm,
                          alpha=.58, interpolation="nearest")
                for key, color in (("nut", "#b6ef64"), ("peg", "#49ddf4")):
                    if masks[key][cam].any():
                        ax.contour(masks[key][cam], levels=(.5,), colors=(color,), linewidths=.65)
                ax.set(xlim=(0, w), ylim=(h, 0), xticks=[], yticks=[],
                       title=f"{label} · {m.sum():.0%}\n{CAMERA_LABELS[cam]}")
    fig.colorbar(ScalarMappable(norm=norm, cmap="magma"), ax=axes, label="Attention probability per token", shrink=.5)
    fig.savefig(path, dpi=140)
    plt.close(fig)


def run(args):
    import h5py

    models = dict(args.arm)
    source_spec = TASKS["square"]
    dataset_sha = sha256(args.dataset)
    report = dict(status="incomplete", source_sha256=source_spec.source_sha256,
                  runner_sha256=sha256(Path(__file__)), dataset_sha256=dataset_sha, execute=EXECUTE, horizon=HORIZON,
                  lift_m=LIFT_M, peg_xy_m=PEG_XY_M, arms={})
    with checked_source(args.source, source_spec.source_sha256, "square") as (source, meta, _):
        with h5py.File(args.dataset, "r") as images, environment(
                meta, 101, image_size=224, cameras=source_spec.cameras) as env:
            selected, frames = {}, []
            for label, run_path in models.items():
                args.run = run_path
                policy, parent, snapshot = load_trained(args)
                if parent["task"] != "square" or parent["dataset_sha256"] != dataset_sha or not policy.model.hierarchical:
                    raise ValueError(f"{label}: expected a tree trained on the supplied Square HDF5")
                demos = parent["episode_splits"]["valid"][:args.count]
                if frames and list(selected) != demos:
                    raise ValueError("The policies use different validation demonstrations")
                if not selected:
                    for i, name in enumerate(demos, 1):
                        _, states, initial = episode(source["data"], name)
                        env.reset()
                        env.reset_to(initial)
                        selected[name] = phase_indices(env, states)
                        group = images["data"][name]
                        for phase, step in selected[name].items():
                            np.testing.assert_array_equal(group["states"][step], states[step])
                            obs = {key: group["obs"][key][step] for key in (*PROPRIO, *(f"{c}_image" for c in CAMERAS))}
                            env.reset_to({"states": states[step]})
                            masks, rgb_error = camera_masks(env, np.stack([obs[f"{c}_image"] for c in CAMERAS]))
                            frames.append((name, phase, step, obs, masks, rgb_error))
                        if i % 5 == 0 or i == len(demos):
                            print(f"Located {len(frames)} phase frames in {i}/{len(demos)} demonstrations", flush=True)
                    if not frames:
                        raise RuntimeError("No phase frames detected")
                    report["selected"] = selected
                examples, rows = {}, []
                example_demo = next((n for n in selected if len(selected[n]) == len(PHASES)), None)
                for i, (name, phase, step, obs, masks, rgb_error) in enumerate(frames):
                    rec, _ = capture(policy, obs, leaf=None, verify_order=i == 0)
                    rows.append(dict(demo=name, phase=phase, step=step, rgb_mae=rgb_error,
                                     nodes={key: rec[key].tolist() for key in ("root", "mid", "leaves")},
                                     near_leaf_weights=rec["leaf_weights"][:EXECUTE].mean(0).tolist(),
                                     late_leaf_weights=rec["leaf_weights"][EXECUTE:].mean(0).tolist(),
                                     metrics=joint_metrics(rec, masks)))
                    if name == example_demo:
                        examples[phase] = (name, phase, step, rec, masks)
                if examples:
                    plot_examples(args.out / f"{label}_phases.png", [examples[k] for k in PHASES])
                summary = {phase: aggregate([(x["demo"], x["metrics"]) for x in rows if x["phase"] == phase])
                           for phase in PHASES}
                report["arms"][label] = dict(weights_sha256=snapshot["weights_sha256"], rows=rows, summary=summary)
                write_json(args.out / "routing_phases.json", report)
                print(f"{label}: {len(rows)} frames from {len(selected)} demonstrations", flush=True)
                del policy
    report["status"] = "completed"
    write_json(args.out / "routing_phases.json", report)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--arm", action="append", type=named_arm, required=True)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--source", type=Path, default=SQUARE_ROOT / "source/demo_v15.hdf5")
    p.add_argument("--dataset", type=Path, default=SQUARE_ROOT / "full_image.hdf5")
    p.add_argument("--count", type=int, default=20)
    p.add_argument("--device", default="cuda:0")
    a = p.parse_args()
    a.profile = "v100"
    if not 1 <= a.count <= 20 or len(dict(a.arm)) != len(a.arm):
        p.error("Choose 1–20 demos and unique arm labels")
    output = a.out / "routing_phases.json"
    with lock_output(output):
        if output.exists():
            p.error("Choose a fresh output directory")
        run(a)
