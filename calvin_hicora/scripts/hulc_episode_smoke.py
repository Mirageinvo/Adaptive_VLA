#!/usr/bin/env python3
"""One-episode / one-step PyBullet smoke for calvin_env (B4).

Uses DIRECT mode (no GUI, no EGL) so it can run headless on aicenter without GPU.
Does not touch VLA training processes.
"""

from __future__ import annotations

import json
import sys
import time
from pathlib import Path


def main() -> int:
    env_root = Path(__file__).resolve().parents[1] / "env" / "calvin_env"
    if str(env_root) not in sys.path:
        sys.path.insert(0, str(env_root))

    import hydra
    import numpy as np
    from hydra import compose, initialize_config_dir
    from omegaconf import OmegaConf

    conf_dir = str((env_root / "conf").resolve())
    with initialize_config_dir(config_dir=conf_dir, version_base=None):
        cfg = compose(config_name="config_data_collection")

    # Headless-safe overrides
    cfg.env.show_gui = False
    cfg.env.use_egl = False
    cfg.env.use_vr = False
    cfg.use_vr = False

    print("[smoke] instantiating PlayTableSimEnv (PyBullet DIRECT)...", flush=True)
    t0 = time.time()
    env = hydra.utils.instantiate(cfg.env, show_gui=False, use_vr=False, use_scene_info=True)
    print(f"[smoke] env ready in {time.time() - t0:.1f}s", flush=True)

    obs = env.reset()
    print(f"[smoke] reset ok; obs_type={type(obs)}", flush=True)

    action = {"action": np.array((0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 1.0)), "type": "cartesian_rel"}
    out = env.step(action)
    print(f"[smoke] step ok; out_len={len(out) if hasattr(out, '__len__') else out}", flush=True)

    env.close()
    print("[smoke] PASS one-step PyBullet episode smoke", flush=True)

    pins_path = Path(__file__).resolve().parents[1] / "env" / "pins.json"
    pins = json.loads(pins_path.read_text())
    pins["episode_smoke_passed"] = True
    pins["episode_smoke"] = {
        "backend": "pybullet_DIRECT",
        "config": "config_data_collection",
        "action": "cartesian_rel_zero_xyz_open_gripper",
        "passed_at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
    }
    pins_path.write_text(json.dumps(pins, indent=2) + "\n")
    print(f"[smoke] wrote {pins_path}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
