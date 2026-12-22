"""LIBERO-Long paired rollouts. Only completed episodes count on resume."""
import argparse
import fcntl
import os
from importlib.metadata import version
from pathlib import Path
import subprocess
import sys
import tempfile
from time import perf_counter

import numpy as np
import torch

from smolvla_prepare import (ROOT, SUITE, H, R, array_hash, digest, load_suite,
                              read, sha, sources, write)
from smolvla_policy import Policy, load, noise_seed, parity

START_CAMERAS = ("image", "image2")
MAX_RENDER_DRIFT_CHANNELS = 64


# The 4k runner on 9e3274f and 8f44f84 used identical SmolVLA code.
LEGACY_CODE = "a14a74dca51377bf694d9bb5a18fbb44baf9733c0b7d90e964cb84586d8dd7d5"
LEGACY_ROLLOUT = "86e6bc76f62308ca4b5eba906a63386da70504bdd684b865ad90cdfc2ba743e9"
# The only shared-file change between these two fingerprints is the two-arm
# Readout in k21_tree.py. SmolVLA supplies its own Readout and uses the unchanged geometry helpers.
TWO_ARM_READOUT_ROLLOUT = "c354b948d87f0ccc96cfd7c86b9e4ef851b3ca4d9a20918ae238d1f71dfc398a"


def rollout_protocol():
    import inspect
    common = ("smolvla_policy.py", "smolvla_tree.py", "smolvla_prepare.py", "k21_tree.py")
    functions = (start_env, match_start_frames, rollout, identity)
    return digest(dict(files={name: sha(Path(__file__).with_name(name)) for name in common},
                       functions=[inspect.getsource(fn) for fn in functions],
                       cameras=START_CAMERAS, max_drift=MAX_RENDER_DRIFT_CHANNELS))


def compatible_env(left, right, *, separate_timing=False):
    if left == right:
        return True
    ignored = {"commit", "code", "rollout_protocol"}
    if separate_timing:
        ignored.update(("gpu", "uuid", "device", "egl_device"))
    if {k:v for k,v in left.items() if k not in ignored} != {k:v for k,v in right.items() if k not in ignored}:
        return False
    if left.get("code") and left["code"] == right.get("code"):
        return True

    def protocol(env):
        if "rollout_protocol" in env:
            value = env["rollout_protocol"]
            return LEGACY_ROLLOUT if value == TWO_ARM_READOUT_ROLLOUT else value
        if digest(env.get("code")) == LEGACY_CODE:
            return LEGACY_ROLLOUT
        return None
    return bool(protocol(left)) and protocol(left) == protocol(right)


def environment(device):
    props = torch.cuda.get_device_properties(device)
    return dict(commit=subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip(),
                code={p.name: sha(p) for p in (*Path(__file__).parent.glob("smolvla_*.py"),
                                               Path(__file__).with_name("k21_tree.py"))},
                rollout_protocol=rollout_protocol(),
                packages={k: version(k) for k in ("torch", "torchvision", "lerobot", "transformers",
                                                   "hf-libero", "robosuite", "mujoco", "PyOpenGL")},
                gpu=props.name, uuid=str(props.uuid), cuda=torch.version.cuda, device=device,
                renderer=os.getenv("MUJOCO_GL"), egl_device=os.getenv("MUJOCO_EGL_DEVICE_ID"),
                precision=torch.get_float32_matmul_precision(), tf32=torch.backends.cuda.matmul.allow_tf32,
                dtype="float32", autocast=False)


def start_env(suite, row):
    from lerobot.envs.libero import LiberoEnv
    env = LiberoEnv(suite, row["task_id"], SUITE, episode_length=520, num_steps_wait=10,
                    control_mode="relative", obs_type="pixels_agent_pos", episode_index=row["init_id"])
    try:
        inner = env._env.env
        if inner.control_freq != 20 or (not inner.ignore_done and inner.horizon < 530):
            raise RuntimeError("Simulator control frequency or time limit differs")
        if array_hash(env._init_states[row["init_id"]]) != row["raw_init_sha256"]:
            raise ValueError("Init state changed")
        raw, _ = env.reset(seed=row["env_seed"])
        if inner.timestep != 10 or not all(r.controller.use_delta for r in env._env.robots):
            raise RuntimeError("Unexpected settling or controller")
        state = env._env.sim.get_state().flatten()
        from smolvla_policy import prepare_observation
        proprio = prepare_observation(raw, row["language"])["observation.state"]
        hashes = dict(state_sha256=array_hash(state), proprio_sha256=array_hash(proprio.numpy()),
                      rgb_sha256=[array_hash(raw["pixels"][k]) for k in START_CAMERAS])
        return env, raw, hashes
    except BaseException:
        env.close()
        raise


def start_frame_path(report, index):
    return report.with_name(report.stem + "_starts") / f"{index:03d}.npz"


def save_start_frame(path, pixels):
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=path.parent) as tmp:
        staging = Path(tmp) / path.name
        np.savez_compressed(staging, **{key: pixels[key] for key in START_CAMERAS})
        # The report is published only after this archive is complete.
        os.replace(staging, path)


def match_start_frames(row, raw, hashes, reference, archive):
    live = {**row, **hashes}
    if identity(live)[:-1] != identity(reference)[:-1]:
        raise ValueError(f"Different physical start or proprioception at {row['task_id']}/{row['init_id']}")
    if hashes["rgb_sha256"] == reference["rgb_sha256"]:
        return raw, hashes

    with np.load(archive, allow_pickle=False) as stored:
        pixels = {key: stored[key] for key in START_CAMERAS}
    if [array_hash(pixels[key]) for key in START_CAMERAS] != reference["rgb_sha256"]:
        raise ValueError(f"Archived RGB does not match the reference report at {archive}")
    drift = {}
    for key, saved in pixels.items():
        current = raw["pixels"][key]
        if current.shape != saved.shape or current.dtype != np.uint8 or saved.dtype != np.uint8:
            raise ValueError(f"Different camera format at {archive}: {key}")
        delta = np.abs(current.astype(np.int16) - saved)
        channels = int(np.count_nonzero(delta))
        maximum = int(delta.max())
        if maximum > 1 or channels > MAX_RENDER_DRIFT_CHANNELS:
            raise ValueError(f"Different RGB at {archive}: {key}, max={maximum}, changed channels={channels}")
        drift[key] = dict(max_delta=maximum, changed_channels=channels)
    return ({**raw, "pixels": {**raw["pixels"], **pixels}},
            {**hashes, "rgb_sha256": reference["rgb_sha256"],
             "rendered_rgb_sha256": hashes["rgb_sha256"], "reset_rgb_drift": drift})


def rollout(suite, row, policy, check=None, capture=None, *, reference=None, frame_path=None):
    env, raw, hashes = start_env(suite, row)
    try:
        if reference is not None:
            raw, hashes = match_start_frames(row, raw, hashes, reference, frame_path)
        elif frame_path is not None:
            save_start_frame(frame_path, raw["pixels"])
        if check is not None:
            check(raw, row)
        policy.reset(row)
        start = perf_counter()
        actions, plans = [], []
        success = False
        for t in range(520):
            if capture is not None and t < R:
                import copy
                capture.append(copy.deepcopy(raw))
            a = policy.act(raw)
            if t % R == 0:
                plans.append(array_hash(policy.last))
            actions.append(a.copy())
            # Bypass LiberoEnv.step's implicit next reset. Preserve all terminal checks.
            obs, _, done, _ = env._env.step(a)
            success = bool(env._env.check_success())
            if success or done:
                break
            raw = env._format_raw_obs(obs)
        elapsed = perf_counter() - start
        if policy.calls != (len(actions) + R - 1) // R:
            raise RuntimeError("Replanning count differs")
        values = np.asarray(actions)
        return dict(**row, **hashes, success=success, steps=len(actions), plan_hashes=plans,
                    seconds=elapsed, calls=policy.calls, actions_sha256=array_hash(values),
                    end="success" if success else ("done" if done else "limit"),
                    saturation=(abs(values) >= 1).mean(0).tolist(),
                    switches=int(np.count_nonzero(np.diff(values[:, 6] > 0))),
                    noise_seeds=[noise_seed(row, i) for i in range(policy.calls)] if policy.direct is None else [])
    finally:
        env.close()


def identity(ep):
    return tuple(ep[k] for k in ("task_id", "init_id", "raw_init_sha256", "env_seed", "state_sha256",
                                  "proprio_sha256", "rgb_sha256"))


def summarize(rows):
    result = {}
    for task in sorted(set(r["task_id"] for r in rows)):
        subset = [r for r in rows if r["task_id"] == task]
        result[str(task)] = dict(successes=sum(r["success"] for r in subset), count=len(subset),
                                 calls=sum(r["calls"] for r in subset),
                                 steps_to_success=[r["steps"] for r in subset if r["success"]],
                                 saturation=np.mean([r["saturation"] for r in subset], axis=0).tolist(),
                                 switches=sum(r["switches"] for r in subset))
    return result


def check_execution(policy, raw, row):
    from unittest.mock import patch

    policy.reset(row)
    if policy.direct is None:
        model = policy.native.model
        with patch.object(model, "denoise_step", wraps=model.denoise_step) as velocity:
            commands = policy.plan(raw)
        if velocity.call_count != policy.native.config.num_steps:
            raise ValueError("Incorrect number of velocity evaluations")
        counters = dict(fm_steps=velocity.call_count)
    else:
        commands = policy.plan(raw)
        counters = policy.direct.counters
        active = {"tree": [4] * 6 + [12] * 4 + [28] * 6,
                  "flat": [16] * 16, "flat4_joint": [4] * 16}[policy.direct.mode]
        if (counters["prefix_layers"] != 16 or counters["active"] != active[:policy.depth]
                or counters["heads"] != [policy.depth]):
            raise ValueError("Early exit executed unexpected layers")
    return dict(plan_sha256=array_hash(commands), **counters)


def run(a):
    torch.cuda.set_device(a.device)
    torch.manual_seed(101)
    from smolvla_prepare import bind_assets
    bind_assets(a.root)
    suite, bank = load_suite()
    if bank != read(a.prepared / "bank.json"):
        raise ValueError("Bank differs from simulator")
    expected = read(a.prepared / "sources.json")
    actual = sources(a.root, dataset=False)
    if any(expected[k] != v for k, v in actual.items()):
        raise ValueError("Model or processor changed")
    native, pre, post = load(a.root, a.device, a.steps)
    direct = None
    if a.checkpoint:
        from smolvla_train import restore
        direct = restore(native, a.checkpoint, a.prepared)
    if direct is not None and a.steps != 10:
        raise ValueError("Only FM checkpoints support changing integration steps")
    if direct is not None and a.depth not in direct.enabled_depths:
        raise ValueError("The requested depth was not trained")
    if direct is None and (a.depth != 16 or native.config.num_steps != a.steps):
        raise ValueError("Wrong FM execution profile")
    policy = Policy(native, pre, post, direct, a.depth)
    rows = bank[a.split]
    selection = read(a.selection) if a.split in ("confirm", "reserve") else None
    if a.split == "reserve":
        if not selection.get("reserve", {}).get("independence_ready"):
            raise ValueError("Audit both historical LIBERO bank spaces before using the independent reserve")
        selected = selection["bank_rows"]
        ordered = [row for row in rows if row in selected]
        if selected != ordered or len({row["task_id"] for row in selected}) != 10:
            raise ValueError("Reserve must be a locked ordered subset of official starts covering all tasks")
        rows = selected
    count = len(rows) if a.count is None else a.count
    if not 1 <= count <= len(rows):
        raise ValueError("Count exceeds available distinct starts")
    arch = direct.mode if direct is not None else "fm"
    ckpt = sha(a.checkpoint) if a.checkpoint else actual["policy"]["files"]["model.safetensors"]
    signature = dict(architecture=arch, depth=a.depth if direct else 16, steps=None if direct else a.steps,
                     weights=ckpt, bank=digest(bank), sources=digest(actual), seed=101, H=H, R=R)
    if a.checkpoint:
        signature["adaptation"] = native.adaptation
    env = environment(a.device)
    excluded = set()
    if a.split in ("confirm", "reserve"):
        if (selection.get("split", "confirm") != a.split or count != len(rows)
                or signature not in selection["policies"] or not compatible_env(selection["environment"], env)):
            raise ValueError("Unregistered confirmation")
        excluded = set(map(tuple, selection["dev_states"]))
        if a.split == "reserve":
            if not selection.get("confirm_states") or (direct is not None and not a.reference):
                raise ValueError("Reserve requires the known confirm starts and a reserve FM-10 reference for adapted policies")
            excluded.update(map(tuple, selection["confirm_states"]))
            excluded.update(map(tuple, selection.get("historical_states", [])))
    plan = dict(policy=signature, environment=env, split=a.split,
                selection=digest(selection) if selection else None, smoke=a.smoke,
                reference_report_sha256=sha(a.reference) if a.reference else None)
    path = a.out
    report = read(path) if path.exists() else dict(plan=plan, episodes=[], command=sys.argv)
    if a.prefix:
        prefix = read(a.prefix)
        if prefix["status"] != "completed" or prefix["target"] != len(prefix["episodes"]) or not 0 < len(prefix["episodes"]) < count:
            raise ValueError("Expected a completed shorter report")
        if path.resolve() == a.prefix.resolve():
            raise ValueError("Use a new path for the expanded report")
        if not compatible_env(prefix["plan"]["environment"], env) or {**prefix["plan"], "environment": env} != plan:
            raise ValueError("Prefix plan differs")
        fingerprint = sha(a.prefix)
        if path.exists():
            if report.get("prefix_sha256") != fingerprint or report["episodes"][:len(prefix["episodes"])] != prefix["episodes"]:
                raise ValueError("Prefix changed")
        else:
            report.update(episodes=prefix["episodes"], prefix_sha256=fingerprint)
    episodes = report["episodes"]
    if (not compatible_env(report["plan"]["environment"], env)
            or {**report["plan"], "environment": env} != plan or len(episodes) > count
            or any(any(e.get(k) != v for k, v in row.items()) for e, row in zip(episodes, rows))):
        raise ValueError("Different inputs on resume")
    ref = read(a.reference) if a.reference else None
    if ref and (ref["status"] != "completed" or len(ref["episodes"]) < count
                or ref["plan"]["split"] != a.split or not compatible_env(ref["plan"]["environment"], env)):
        raise ValueError("Invalid reference")
    if a.split == "reserve" and ref and (ref["plan"]["selection"] != digest(selection)
            or ref["plan"]["policy"] != selection["anchor"]):
        raise ValueError("Reserve reference is not the native FM-10 from this locked selection")
    if ref and any(identity(e) != identity(ref["episodes"][i]) for i, e in enumerate(episodes)):
        raise ValueError("Existing starts differ")
    if not report.get("execution"):
        # Probe the first plan before using this runner for subsequent episodes.
        scene, raw, hashes = start_env(suite, rows[0])
        try:
            if ref:
                raw, _ = match_start_frames(rows[0], raw, hashes, ref["episodes"][0],
                                            start_frame_path(a.reference, 0))
            report["execution"] = check_execution(policy, raw, rows[0])
        finally:
            scene.close()
    if a.prefix and report["execution"]["plan_sha256"] != prefix["episodes"][0]["plan_hashes"][0]:
        raise ValueError("Replayed first plan differs from the completed prefix")
    if report.get("status") == "completed" and len(episodes) == count:
        print(f"Already complete: {path}")
        return
    report.setdefault("commits", [report["plan"]["environment"]["commit"]])
    if env["commit"] not in report["commits"]:
        report["commits"].append(env["commit"])
    report.update(status="incomplete", target=count)
    write(path, report)

    def check(raw, row):
        from PIL import Image
        from smolvla_policy import prepare_observation
        result = parity(policy, raw, row)
        batch = pre(prepare_observation(raw, row["language"]))
        from smolvla_tree import check_expert
        result["expert"] = check_expert(native, batch, policy.noise(0))
        images, _ = native.prepare_images(batch)
        panes = []
        for key, tensor in zip(("image", "image2"), images):
            pixels = ((tensor[0].cpu().permute(1, 2, 0) + 1) * 127.5).round().byte().numpy()
            panes.append(np.hstack([np.asarray(Image.fromarray(raw["pixels"][key]).resize((512, 512))), pixels]))
        Image.fromarray(np.vstack(panes)).save(path.parent / "cameras.png")
        write(path.parent / "parity.json", result)

    if a.smoke:
        from smolvla_inputs import check_inputs
        check_inputs(a, suite, rows[0], policy, path.parent)
        core = native.model.vlm_with_expert
        write(path.parent / "environment.json", env)
        write(path.parent / "contract.json", dict(policy=signature, parameters=sum(p.numel() for p in native.parameters()),
              layer_types=["self" if i % 2 == 0 else "cross" for i in range(len(core.lm_expert.layers))],
              shapes={k:list(v.shape) for k,v in native.named_parameters()}, camera_order=["external", "wrist"]))
    for i in range(len(episodes), count):
        frames = [] if a.frames and i < 80 else None
        frame_path = start_frame_path(a.reference or path, i)
        episode = rollout(suite, rows[i], policy, check if a.smoke and i == 0 else None, frames,
                          reference=ref["episodes"][i] if ref else None, frame_path=frame_path)
        if "reset_rgb_drift" in episode:
            print(f"Matched archived start frame at {i + 1}/{count}: {episode['reset_rgb_drift']}", flush=True)
        if frames is not None:
            from smolvla_latency import save_frames
            save_frames(a.frames, i, frames, rows[i], episode)
        if a.smoke and i == 0:
            repeat = rollout(suite, rows[i], policy, reference=episode, frame_path=frame_path)
            for key in ("state_sha256", "proprio_sha256", "rgb_sha256", "actions_sha256", "plan_hashes",
                        "success", "steps"):
                if repeat[key] != episode[key]:
                    write(path.parent / "mismatch.json", dict(first=episode, repeated=repeat))
                    raise RuntimeError(f"Replay differs at {key}")
            report["repeat_verified"] = True
        if ref and identity(episode) != identity(ref["episodes"][i]):
            raise ValueError(f"Different simulated input at {i}")
        if any(e["state_sha256"] == episode["state_sha256"] and e["task_id"] == episode["task_id"]
               for e in episodes):
            raise ValueError("Duplicate physical start after settling")
        if (episode["task_id"], episode["state_sha256"]) in excluded:
            raise ValueError("Physical overlap with an excluded bank")
        episodes.append(episode)
        report.update(successes=sum(e["success"] for e in episodes), by_task=summarize(episodes),
                      peak_bytes=torch.cuda.max_memory_allocated(), seconds=sum(e["seconds"] for e in episodes))
        write(path, report)
        print(f"{i+1}/{count} successes={report['successes']} steps={episode['steps']}", flush=True)
    report["status"] = "completed"
    write(path, report)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root", type=Path, default=ROOT)
    p.add_argument("--prepared", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--device", default="cuda:0")
    p.add_argument("--steps", type=int, choices=[1,2,5,10], default=10)
    p.add_argument("--split", choices=["dev", "confirm", "reserve"], default="dev")
    p.add_argument("--count", type=int)
    p.add_argument("--smoke", action="store_true")
    p.add_argument("--selection", type=Path)
    p.add_argument("--frames", type=Path)
    p.add_argument("--reference", type=Path)
    p.add_argument("--prefix", type=Path, help="Preserve a completed shorter dev report in a new output file")
    p.add_argument("--checkpoint", type=Path)
    p.add_argument("--depth", type=int, choices=[6,10,16], default=16)
    a = p.parse_args()
    if a.prefix and (not a.reference or a.smoke or a.split != "dev"):
        p.error("Prefix extension requires a dev reference")
    if a.frames and (a.steps != 10 or a.checkpoint or a.split != "dev" or a.smoke):
        p.error("Capture timing inputs only in the native FM10 dev run")
    if a.smoke:
        if a.checkpoint or a.split != "dev" or a.steps != 10:
            p.error("Native smoke requires dev FM10")
        a.count = 2
    if a.split in ("confirm", "reserve") and not a.selection:
        p.error("Freeze selection before confirmation")
    a.out.parent.mkdir(parents=True, exist_ok=True)
    with a.out.with_suffix(".lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        run(a)


if __name__ == "__main__":
    main()
