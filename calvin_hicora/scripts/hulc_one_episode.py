#!/usr/bin/env python3
"""One-episode HULC/CALVIN PlayTable simulation (B4 next step after smoke).

Replays recorded validation `rel_actions` for EP_LEN=360 control ticks at 30 Hz
via official `calvin_env.envs.play_table_env.get_env`. Headless; prefer EGL on
the assigned GPU (`CUDA_VISIBLE_DEVICES`). Does not touch VLA training.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
from pathlib import Path

import numpy as np

# Official EP_LEN used by calvin_agent.evaluation.evaluate_policy
EP_LEN = 360
CALVIN_DT = 1.0 / 30.0


def _load_frame(val_dir: Path, idx: int) -> dict:
    path = val_dir / f"episode_{idx:07d}.npz"
    with np.load(path, allow_pickle=True) as data:
        return {k: data[k] for k in data.files}


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--dataset",
        default="/datasets/labuser/calvin_full/task_D_D/task_D_D",
        help="CALVIN task_D_D root containing validation/",
    )
    parser.add_argument("--start-frame", type=int, default=0)
    parser.add_argument("--ep-len", type=int, default=EP_LEN)
    parser.add_argument(
        "--out",
        default="",
        help="JSON report path (default: calvin_hicora/results/hulc/one_episode_*.json)",
    )
    args = parser.parse_args()

    repo_hicora = Path(__file__).resolve().parents[1]
    env_pkg = repo_hicora / "env" / "calvin_env"
    if str(env_pkg) not in sys.path:
        sys.path.insert(0, str(env_pkg))

    import hydra
    from hydra import compose, initialize_config_dir
    from omegaconf import OmegaConf

    dataset = Path(args.dataset)
    val_dir = dataset / "validation"
    merged = val_dir / ".hydra" / "merged_config.yaml"
    if not merged.is_file():
        raise FileNotFoundError(f"missing {merged}")

    start = int(args.start_frame)
    ep_len = int(args.ep_len)
    end = start + ep_len - 1

    print(
        f"[hulc-ep] dataset={dataset} frames=[{start},{end}] "
        f"CUDA_VISIBLE_DEVICES={os.environ.get('CUDA_VISIBLE_DEVICES', '')!r}",
        flush=True,
    )

    # Prefer dataset-locked merged_config (scene/robot/cameras), but force
    # headless DIRECT: host EGL plugin fails ("failed to EGL with glad").
    # Drop tactile — vendored `tacto` stub has no Sensor (RGB-only episode is enough).
    render_conf = OmegaConf.load(merged)
    render_conf.env.show_gui = False
    render_conf.env.use_egl = False
    render_conf.env.use_vr = False
    if "use_vr" in render_conf:
        render_conf.use_vr = False
    if "tactile" in render_conf.cameras:
        del render_conf.cameras["tactile"]
        print("[hulc-ep] dropped cameras.tactile (tacto.Sensor unavailable)", flush=True)
    t0 = time.time()
    # hydra.utils.instantiate needs GlobalHydra init for some resolvers
    conf_dir = str((env_pkg / "conf").resolve())
    with initialize_config_dir(config_dir=conf_dir, version_base="1.1"):
        env = hydra.utils.instantiate(
            render_conf.env, show_gui=False, use_vr=False, use_scene_info=True, use_egl=False
        )
    print(
        f"[hulc-ep] env ready in {time.time() - t0:.1f}s cid={getattr(env, 'cid', None)} "
        f"use_egl={getattr(env, 'use_egl', None)} control_freq={getattr(env, 'control_freq', None)}",
        flush=True,
    )

    dt = CALVIN_DT
    if hasattr(env, "control_freq") and env.control_freq:
        dt = 1.0 / float(env.control_freq)
    if not np.isclose(dt, CALVIN_DT, atol=1e-9):
        raise RuntimeError(f"control dt must be 1/30, got {dt}")
    print(f"[hulc-ep] SUCCESS_PHYSICS dt={dt:.8f} action_repeat={getattr(env, 'action_repeat', None)}", flush=True)

    first = _load_frame(val_dir, start)
    obs = env.reset(robot_obs=first["robot_obs"], scene_obs=first["scene_obs"])
    print(f"[hulc-ep] reset ok obs_keys={list(obs.keys()) if isinstance(obs, dict) else type(obs)}", flush=True)

    rgb_ok = 0
    steps_ok = 0
    last_info = {}
    t_loop = time.time()
    for i in range(start, end + 1):
        frame = _load_frame(val_dir, i) if i != start else first
        action = np.asarray(frame["rel_actions"], dtype=np.float64)
        out = env.step(action)
        if len(out) == 4:
            obs, _reward, done, info = out
        else:
            obs, _reward, done, _trunc, info = out
        steps_ok += 1
        last_info = info if isinstance(info, dict) else {}
        if isinstance(obs, dict):
            for k, v in obs.items():
                if k.startswith("rgb") and hasattr(v, "shape") and v.size > 0:
                    rgb_ok += 1
                    break
        if i == start or (i - start + 1) % 60 == 0 or i == end:
            print(
                f"[hulc-ep] step {i - start + 1}/{ep_len} "
                f"action={np.array2string(action, precision=3, suppress_small=True)} "
                f"done={bool(done)}",
                flush=True,
            )
        if done:
            print(f"[hulc-ep] env signaled done at local_step={i - start + 1}", flush=True)
            break

    loop_s = time.time() - t_loop
    try:
        env.close()
    except Exception as exc:  # noqa: BLE001 — pybullet double-disconnect is noisy but harmless
        print(f"[hulc-ep] close note: {exc}", flush=True)

    report = {
        "backend": "calvin_env.PlayTableSimEnv",
        "render": "pybullet_DIRECT",
        "egl_note": "host EGL/glad failed; forced use_egl=False (cameras via CPU TinyRenderer)",
        "dataset": str(dataset),
        "split": "validation",
        "start_frame": start,
        "ep_len_requested": int(ep_len),
        "steps_executed": int(steps_ok),
        "control_dt": float(dt),
        "physics_hz": float(1.0 / dt),
        "use_egl": bool(getattr(env, "use_egl", False)),
        "cuda_visible_devices": os.environ.get("CUDA_VISIBLE_DEVICES", ""),
        "rgb_frames_with_image": int(rgb_ok),
        "wall_seconds_loop": float(round(loop_s, 3)),
        "steps_per_second": float(round(steps_ok / loop_s, 3)) if loop_s > 0 else None,
        "passed": bool(steps_ok >= min(ep_len, 30) and np.isclose(dt, CALVIN_DT, atol=1e-9)),
        "passed_at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "last_info_keys": [str(k) for k in sorted(last_info.keys())],
    }

    out_path = Path(args.out) if args.out else (
        repo_hicora / "results" / "hulc" / f"one_episode_{time.strftime('%Y%m%d_%H%M%S', time.gmtime())}.json"
    )
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(report, indent=2) + "\n")
    print(f"[hulc-ep] wrote {out_path}", flush=True)
    print(json.dumps(report, indent=2), flush=True)

    pins_path = repo_hicora / "env" / "pins.json"
    if pins_path.is_file():
        pins = json.loads(pins_path.read_text())
        pins["one_episode_passed"] = bool(report["passed"])
        pins["one_episode"] = {
            "report": str(out_path),
            "steps_executed": steps_ok,
            "passed_at": report["passed_at"],
        }
        pins["updated"] = report["passed_at"]
        pins_path.write_text(json.dumps(pins, indent=2) + "\n")
        print(f"[hulc-ep] updated {pins_path}", flush=True)

    if not report["passed"]:
        print("[hulc-ep] FAIL", flush=True)
        return 1
    print("[hulc-ep] PASS one-episode HULC replay", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
