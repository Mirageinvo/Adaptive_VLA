"""Repeat Square camera renders at one archived physical state in independent processes."""
import argparse
from contextlib import nullcontext
import os
from pathlib import Path
import subprocess
import sys
from unittest.mock import patch

import numpy as np

from robomimic_can_replay import sha256
from robomimic_measurements import linked_parent
from robomimic_square_aa_trace import save_trace
from robomimic_square_rgb_probe import select_observations, signatures
from robomimic_tasks import camera_keys, proprio_keys
from smolvla_prepare import array_hash, read
from tree_ablation_manifest import freeze_json


CONDITIONS = ("baseline", "reverse_order", "no_shadows", "no_msaa")
CAMERAS = camera_keys("square")
PROPRIO = proprio_keys("square")


def archived_case(traces, seed):
    summary_path = traces / "summary.json"
    summary = read(summary_path)
    entry = summary["policy"]
    if (summary["status"] != "completed" or entry["task"] != "square"
            or summary["observations"] != dict(rgb=list(CAMERAS), proprio=list(PROPRIO))):
        raise ValueError("Expected a completed Square A/A diagnostic")
    row, = (row for row in summary["rows"] if row["seed"] == seed)
    path = traces / row["archive"]
    if sha256(path) != row["archive_sha256"]:
        raise ValueError("The selected trace archive changed")
    with np.load(path, allow_pickle=False) as archive:
        selected = select_observations(archive, CAMERAS, PROPRIO, entry["policy"]["execute"])
        if selected is None:
            raise ValueError("The selected trace has no divergent command")
        step = selected["replan_step"]
        states = archive["closed_a_states"][:step + 1]
        commands = archive["closed_a_commands"][:step]
    manifest = Path(entry["manifest"])
    if sha256(manifest) != entry["train_sha256"]:
        raise ValueError("The traced policy manifest changed")
    parent_path, parent = linked_parent(manifest, read(manifest), "source", "source")
    _, bar = linked_parent(parent_path, parent, "base_run", "base")
    return (dict(seed=seed, replan=step, state_sha256=array_hash(states[-1]), trace_sha256=sha256(summary_path)),
            states, commands, selected["cases"]["AA"], bar, summary["simulator_versions"])


def policy_images(env, raw, convention, live_obs):
    # robosuite camera convention first, then the very same wrapper as env.step.
    # Passing di explicitly avoids a second render in get_observation.
    di = {key: raw[key][::convention].copy() for key in CAMERAS}
    if "object" in live_obs:  # EnvRobosuite 0.4 requires the raw object-state field.
        di["object-state"] = live_obs["object"]
    obs = env.get_observation(di=di)
    images = {}
    for key in CAMERAS:
        if obs[key].dtype != np.uint8 or obs[key].shape != raw[key].shape:
            raise ValueError(f"Unexpected wrapped RGB observation for {key}")
        images[key] = obs[key].copy()
    return images


def render_frames(args, case):
    import mujoco
    from robomimic.utils import env_utils, obs_utils
    from robosuite import macros
    from robosuite.utils.binding_utils import MjRenderContextOffscreen
    from robosuite.utils.mjcf_utils import IMAGE_CONVENTION_MAPPING

    from robomimic_can_bar_eval import seeded_bank
    from robomimic_can_bc_eval import seeded_scene

    contract, states, commands, archived, bar, versions = case
    _, _, installed = seeded_bank(args.seed, 1, bar["env_metadata"])
    if installed != versions:
        raise ValueError("Simulator packages differ from the archived trace")
    obs_utils.initialize_obs_modality_mapping_from_dict(dict(rgb=list(CAMERAS), low_dim=list(PROPRIO)))

    def environment():
        env = env_utils.create_env_from_metadata(env_meta=bar["env_metadata"], render=False,
                                                render_offscreen=False, use_image_obs=True)
        env.postprocess_visual_obs = False
        return env

    original_init = MjRenderContextOffscreen.__init__

    def init_without_msaa(context, sim, *values, **options):
        sim.model.vis.quality.offsamples = 0
        original_init(context, sim, *values, **options)

    modifier = (patch.object(MjRenderContextOffscreen, "__init__", init_without_msaa)
                if args.worker == "no_msaa" else nullcontext())
    convention = IMAGE_CONVENTION_MAPPING[macros.IMAGE_CONVENTION]
    order = CAMERAS[::-1] if args.worker == "reverse_order" else CAMERAS
    frames = {key: [] for key in CAMERAS}
    with modifier, seeded_scene(environment, args.seed) as (env, obs, _):
        sim = env.base_env.sim
        for i, state in enumerate(states):
            if not np.array_equal(state, sim.get_state().flatten()):
                raise ValueError(f"Archived command prefix diverged at state {i}")
            if i < len(commands):
                obs, _, _, _ = env.step(commands[i])
        if any(not np.array_equal(archived[key], obs[key]) for key in PROPRIO):
            raise ValueError("Proprioception changed at the archived state")
        context = sim._render_context_offscreen
        shadow = mujoco.mjtRndFlag.mjRND_SHADOW
        if args.worker == "no_shadows":
            context.scn.flags[shadow] = 0
        if args.worker == "no_msaa" and context.con.offSamples:
            raise ValueError("The offscreen context still uses MSAA")
        live = {key: obs[key].copy() for key in CAMERAS}
        for _ in range(args.repeats):
            raw = {}
            for key in order:
                height, width = archived[key].shape[:2]
                rgb = sim.render(width=width, height=height, camera_name=key.removesuffix("_image"), depth=False)
                raw[key] = rgb.copy()
            for key, image in policy_images(env, raw, convention, obs).items():
                frames[key].append(image)
            if not np.array_equal(states[-1], sim.get_state().flatten()):
                raise ValueError("Rendering changed the physical state")
        if args.worker == "no_shadows" and context.scn.flags[shadow]:
            raise ValueError("The renderer re-enabled shadows")
        contract["first_render"] = {
            key: dict(vs_live=image_delta(live[key][None], frames[key][0][None])[0],
                      vs_archive=image_delta(archived[key][None], frames[key][0][None])[0])
            for key in CAMERAS}
        contract.update(offscreen_samples=int(context.con.offSamples), shadows=bool(context.scn.flags[shadow]),
                        egl_device=int(context.device_id), camera_order=list(order))
    path = args.out / "frames.npz"
    arrays = {key: np.stack(rows) for key, rows in frames.items()}
    arrays.update({f"live_{key}": live[key] for key in CAMERAS})
    save_trace(path, arrays)
    freeze_json(args.out / "worker.json", dict(**contract, pid=os.getpid(), frames_sha256=sha256(path),
                                               variant=args.worker, repeats=args.repeats))


def image_delta(left, right):
    if (left.shape != right.shape or left.ndim != 4 or left.shape[-1] != 3 or not left.size
            or left.dtype != np.uint8 or right.dtype != np.uint8):
        raise ValueError("Expected matching sequences of uint8 RGB frames")
    delta = np.abs(np.subtract(left, right, dtype=np.int16))
    mask = delta.any(axis=-1)
    change = mask.reshape(len(mask), -1).sum(axis=1)
    summary = dict(frames=len(change), different_frames=int(np.count_nonzero(change)),
                   first_difference=next((i for i, n in enumerate(change) if n), None),
                   max_changed_pixels=int(change.max()), max_abs=int(delta.max()),
                   rmse=float(np.sqrt(np.square(delta, dtype=np.float32).mean())))
    return summary, mask.sum(axis=0), delta.max(axis=(0, 3))


def pixel_preprocessor(observation, bar):
    from PIL import Image
    import torch

    from robomimic_bar_fitcheck import (DEFAULT_ORIENTATION_ENCODING, DEFAULT_STATE_PROMPT_FORMAT,
                                        bar_inputs, bar_processor, bar_prompt, observation_state)

    processor = bar_processor(Path(bar["vlm"]["snapshot"]))
    state = observation_state("square", observation, bar.get("orientation_encoding", DEFAULT_ORIENTATION_ENCODING))
    prompt = bar_prompt("square", state, np.asarray(bar["state_center"], np.float32),
                        np.asarray(bar["state_scale"], np.float32),
                        state_prompt_format=bar.get("state_prompt_format", DEFAULT_STATE_PROMPT_FORMAT))
    dtype = getattr(torch, bar["dtype"].removeprefix("torch."))

    def preprocess(frames):
        return bar_inputs(processor, [prompt], [[Image.fromarray(frames[key]) for key in CAMERAS]], "cpu", dtype)

    return preprocess


def compare_preprocessed(a, b):
    delta = (a["pixel_values"].float() - b["pixel_values"].float()).abs()
    return dict(left=signatures(a), right=signatures(b), changed_pixel_values=int(delta.count_nonzero()),
                max_abs=float(delta.max()))


def run(args, case):
    summary, maps = {}, {}
    preprocess = pixel_preprocessor(case[3], case[4])
    for variant in CONDITIONS:
        contracts, frames, live = [], [], []
        for repeat in (1, 2):
            folder = args.out / f"{variant}_{repeat}"
            subprocess.run([sys.executable, "-u", str(Path(__file__).resolve()), "--traces", str(args.traces),
                            "--seed", str(args.seed), "--repeats", str(args.repeats), "--out", str(folder),
                            "--worker", variant], check=True)
            metadata = read(folder / "worker.json")
            npz = folder / "frames.npz"
            if sha256(npz) != metadata["frames_sha256"]:
                raise ValueError(f"Render archive changed: {npz}")
            with np.load(npz, allow_pickle=False) as archive:
                frames.append({key: archive[key] for key in CAMERAS})
                live.append({key: archive[f"live_{key}"] for key in CAMERAS})
            contracts.append(metadata)
        keys = ("state_sha256", "trace_sha256", "offscreen_samples", "shadows", "egl_device", "camera_order")
        if any(contracts[0][key] != contracts[1][key] for key in keys):
            raise ValueError("Independent renderer processes did not share the same state and settings")
        if contracts[0]["pid"] == contracts[1]["pid"]:
            raise ValueError("Expected two independently started render processes")
        results = {}
        for key in CAMERAS:
            results[key] = {}
            a, b = (item[key] for item in frames)
            for label, left, right in (("within_1", np.broadcast_to(a[:1], a.shape), a),
                                       ("within_2", np.broadcast_to(b[:1], b.shape), b),
                                       ("across", a, b)):
                stats, count, intensity = image_delta(left, right)
                results[key][label] = stats
                maps[f"{variant}_{key}_{label}_count"] = count
                maps[f"{variant}_{key}_{label}_max_abs"] = intensity
        prepared = {}
        for j, obs in enumerate(live):
            first = {key: frames[j][key][0] for key in CAMERAS}
            prepared[f"live_vs_first_{j+1}"] = compare_preprocessed(preprocess(obs), preprocess(first))
        for label, left_run, right_run in (("within_1", 0, 0), ("within_2", 1, 1), ("across", 0, 1)):
            earliest = min((stats[label]["first_difference"] for stats in results.values()
                            if stats[label]["first_difference"] is not None), default=0)
            left_index = earliest if label == "across" else 0
            left = preprocess({key: frames[left_run][key][left_index] for key in CAMERAS})
            right = preprocess({key: frames[right_run][key][earliest] for key in CAMERAS})
            prepared[label] = dict(indices=[left_index, earliest], **compare_preprocessed(left, right))
        summary[variant] = dict(workers=contracts, pixels=results, preprocessed=prepared)
    path = args.out / "pixel_maps.npz"
    save_trace(path, maps)
    freeze_json(args.out / "summary.json", dict(status="completed", **case[0], repeats=args.repeats,
                                                pixel_maps_sha256=sha256(path), conditions=summary))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--traces", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--seed", type=int, required=True)
    parser.add_argument("--repeats", type=int, default=100)
    parser.add_argument("--worker", choices=CONDITIONS, help=argparse.SUPPRESS)
    args = parser.parse_args()
    if args.repeats < 2:
        parser.error("At least two renders per process are required")
    case = archived_case(args.traces, args.seed)
    args.out.mkdir(parents=True, exist_ok=False)
    if args.worker:
        render_frames(args, case)
    else:
        run(args, case)


if __name__ == "__main__":
    main()
