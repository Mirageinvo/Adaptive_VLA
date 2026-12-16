#!/usr/bin/env python3
"""Plot K-26 visual routing along a Square tree branch on recorded frames."""

import argparse
import json
from pathlib import Path

import numpy as np
import torch
from PIL import Image

import k26_attention
import k26_model
from robomimic_actions import EXECUTE, HORIZON
from robomimic_bar_fitcheck import bar_inputs, bar_prompt, proprioception
from robomimic_can_replay import CAMERAS, PROPRIO, SQUARE_ROOT, lock_output, sha256, source_metadata, write_json
from robomimic_square_tree import checked_tree_run, load_tree_policy


LEVELS = ("root", "mid", "leaves")
LEVEL_LABELS = ("Root", "Intermediate", "Leaf")
PATH_DEPTHS = (8, 16, 24)
FINAL_DEPTHS = (24, 24, 24)
CAMERA_LABELS = ("External camera", "Wrist camera")


def camera_grid(pixels, mask, ids, attention, image_token_id, patch, scale):
    if pixels.ndim != 5 or pixels.shape[:2] != (1, len(CAMERAS)) or pixels.shape[2] != 3:
        raise RuntimeError("Expected exactly one unsplit RGB input per camera")
    h, w = pixels.shape[-2:]
    if h != w or mask.shape != (1, len(CAMERAS), h, w) or not bool(mask.all()):
        raise RuntimeError("Expected an unpadded square preprocessed frame for each camera")
    patches = h // patch
    if patches < scale or patches % scale:
        raise RuntimeError("The vision patch grid is incompatible with the connector shuffle")
    side = patches // scale
    selected = torch.where((ids[0] == image_token_id) & attention[0].bool())[0].cpu().numpy()
    blocks = np.split(selected, np.flatnonzero(np.diff(selected) != 1) + 1)
    if len(blocks) != len(CAMERAS) or any(len(block) != side ** 2 for block in blocks):
        raise RuntimeError("Image token blocks differ from the camera grids")
    return side, (patches * patch) / h


def branch_points(weights, leaf):
    mass = weights[:EXECUTE].mean(0)
    leaf = int(mass.argmax()) if leaf is None else leaf
    return (leaf // 4, leaf // 2, leaf), float(mass[leaf])


@torch.no_grad()
def capture(policy, observation, leaf, verify_order):
    model = policy.model
    state = proprioception(*(observation[k] for k in PROPRIO), orientation_encoding=policy.orientation_encoding)
    prompt = bar_prompt(policy.task, state, policy.center, policy.scale,
                        state_prompt_format=policy.state_prompt_format)
    images = np.stack([observation[f"{camera}_image"] for camera in CAMERAS])
    if images.dtype != np.uint8 or images.shape != (len(CAMERAS), policy.image_size, policy.image_size, 3):
        raise RuntimeError("Expected the raw square RGB policy inputs")
    frames = [Image.fromarray(img) for img in images]
    batch = bar_inputs(policy.processor, [prompt], [frames], policy.device, policy.dtype)
    vlm = model.bar.vlm.config
    side, coverage = camera_grid(batch["pixel_values"], batch["pixel_attention_mask"],
                                 batch["input_ids"], batch["attention_mask"], model.bar.image_token_id,
                                 vlm.vision_config.patch_size, vlm.scale_factor)
    if verify_order:
        swapped = bar_inputs(policy.processor, [prompt], [frames[::-1]], policy.device, policy.dtype)
        if any(not torch.equal(batch[k].flip(1), swapped[k]) for k in ("pixel_values", "pixel_attention_mask")):
            raise RuntimeError("The processor did not preserve the requested camera order")
    model.keep_maps = True
    try:
        result = policy.forward(batch, state[None])
    finally:
        model.keep_maps = False
    weights = result["weights"][0].float().cpu().numpy()
    indices, mass = branch_points(weights, leaf)
    if not model.hierarchical:
        indices = (indices[-1],) * 3
    records = dict(images=images, leaf_weights=weights, branch_indices=np.array(indices),
                   grid_side=np.array(side), image_fraction_covered=np.array(coverage))
    records["flat"] = np.array(not model.hierarchical)
    for key in LEVELS if model.hierarchical else ("leaves",):
        records[key] = result[key][0].float().cpu().numpy()
    for layer, info in zip(k26_attention.AFTER, result["router"], strict=True):
        for key, name in (("P", "prob"), ("S", "score"), ("log_prior", "log_prior")):
            values = info["maps"][key][0].numpy()
            if values.shape[-1] != len(CAMERAS) * side ** 2:
                raise RuntimeError("Captured visual routing does not match the verified token grids")
            records[f"{name}_{layer + 1}"] = values.reshape(*values.shape[:-1], len(CAMERAS), side, side)
    if policy.counter_problems():
        raise RuntimeError("The diagnostic did not run the full K-26 tree")
    return records, mass


def selected_maps(records, depths):
    offsets = (0, 0, 0) if records["flat"] else (0, 4, 12)
    return np.stack([records[f"prob_{depth}"][:, offset + node].mean(axis=0)
                     for node, offset, depth in zip(records["branch_indices"], offsets, depths, strict=True)])


def plot(path, captures, depths, scale):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.colors import Normalize
    from matplotlib.cm import ScalarMappable

    fig, axes = plt.subplots(2 * len(captures), 4, squeeze=False, layout="constrained",
                             figsize=(11, 4.1 * len(captures)))
    norm = Normalize(0, scale)
    for i, (name, records) in enumerate(captures):
        maps = selected_maps(records, depths)
        for cam, image in enumerate(records["images"]):
            row = axes[2 * i + cam]
            h, w = image.shape[:2]
            extent = (0, w * records["image_fraction_covered"], h * records["image_fraction_covered"], 0)
            for ax in row:
                ax.imshow(image, extent=(0, w, h, 0))
                ax.set(xlim=(0, w), ylim=(h, 0), xticks=[], yticks=[])
            row[0].set_title(f"{name}\n{CAMERA_LABELS[cam]}", loc="left", fontsize=10)
            for k, (ax, heatmap, level, node, depth) in enumerate(zip(
                row[1:], maps[:, cam], LEVELS, records["branch_indices"], depths, strict=True,
            )):
                ax.imshow(heatmap, extent=extent, cmap="magma", norm=norm, alpha=0.55, interpolation="nearest")
                if records["flat"]:
                    level = "leaves"
                lo, hi = records[level][node]
                kind = "Query" if records["flat"] else LEVEL_LABELS[k]
                label = f"{kind} {node + 1} · layer {depth}\nSteps {lo:.1f}–{hi:.1f}"
                ax.set_title(f"{label} · {heatmap.sum():.0%} on camera", fontsize=9)
    fig.colorbar(ScalarMappable(norm=norm, cmap="magma"), ax=axes, shrink=0.45,
                 label="Attention probability per token")
    fig.savefig(path, dpi=180)
    plt.close(fig)


def capture_frames(args):
    import h5py

    report_path = args.out / "maps.json"
    if report_path.exists():
        raise SystemExit("Use a fresh attention output directory")
    if "source_train_sha256" in json.loads((args.run/"train.json").read_text()):
        from robomimic_square_tree_exits import load_trained
        policy, parent, snapshot = load_trained(args)
    else:
        snapshot, base, weights = checked_tree_run(args.run)
        policy, parent = load_tree_policy(args, snapshot, base, weights)
    if parent["task"] != "square" or sha256(args.dataset) != parent["dataset_sha256"]:
        raise SystemExit("Expected the exact Square dataset from training")
    captures, metadata = [], []
    with h5py.File(args.dataset, "r") as source:
        source_metadata(source, "square")
        for i, (demo, step) in enumerate(args.frame):
            if demo not in parent["episode_splits"]["valid"]:
                raise SystemExit(f"{demo}: expected a validation demonstration")
            group = source["data"][demo]
            if not 0 <= step < len(group["actions"]):
                raise SystemExit(f"{demo}:{step}: observation is outside the demonstration")
            obs = {key: group["obs"][key][step] for key in (*PROPRIO, *(f"{c}_image" for c in CAMERAS))}
            rec, mass = capture(policy, obs, args.leaf, verify_order=i == 0)
            out = args.out / f"{demo}_t{step:04d}.npz"
            np.savez_compressed(out, **rec)
            captures.append((f"{demo}, t={step}", rec))
            metadata.append(dict(demo=demo, step=step, data=out.name, branch_indices=rec["branch_indices"].tolist(),
                                 first8_leaf_mass=mass, grid_side=int(rec["grid_side"]),
                                 image_fraction_covered=float(rec["image_fraction_covered"])))
            print(f"{demo}:{step}: {int(rec['grid_side'])}×{int(rec['grid_side'])}, branch {rec['branch_indices']}",
                  flush=True)
    scale = max(float(selected_maps(rec, depths).max()) for _, rec in captures
                for depths in (PATH_DEPTHS, FINAL_DEPTHS))
    for offset in range(0,len(captures),4):
        page = captures[offset:offset+4]
        suffix = "" if offset == 0 else f"_{offset//4+1}"
        plot(args.out / f"branch_8_16_24{suffix}.png", page, PATH_DEPTHS, scale)
        if policy.model.hierarchical:
            plot(args.out / f"branch_at_24{suffix}.png", page, FINAL_DEPTHS, scale)
    write_json(report_path, dict(status="completed", weights_sha256=snapshot["weights_sha256"],
                                 train_sha256=sha256(args.run / "train.json"), dataset_sha256=parent["dataset_sha256"],
                                 execute=EXECUTE, horizon=HORIZON, cameras=list(CAMERAS),
                                 normalization_max=scale, mode=policy.model.mode, records=metadata))


def recorded_frame(value):
    demo, separator, step = value.partition(":")
    if not separator or not demo.startswith("demo_") or not demo[5:].isdigit() or not step.isdigit():
        raise argparse.ArgumentTypeError("Expected demo_N:STEP")
    return demo, int(step)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--dataset", type=Path, default=SQUARE_ROOT / "full_image.hdf5")
    parser.add_argument("--frame", type=recorded_frame, action="append", required=True)
    parser.add_argument("--leaf", type=int, choices=range(16), help="0-based leaf index; defaults to largest first-8 mass")
    parser.add_argument("--device", default="cuda:0")
    args = parser.parse_args()
    args.profile = "v100"
    if not args.device.startswith("cuda:") or len(set(args.frame)) != len(args.frame):
        parser.error("Use an explicit CUDA device and distinct observations")
    with lock_output(args.out / "maps.json"):
        capture_frames(args)


if __name__ == "__main__":
    main()
