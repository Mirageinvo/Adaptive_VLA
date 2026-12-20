"""Apply an archived first camera observation after testing the new render."""
import json
from pathlib import Path

import numpy as np

from robomimic_can_replay import sha256


def camera_drift(raw, reference):
    if raw.shape != reference.shape or raw.dtype != reference.dtype or raw.dtype != np.uint8:
        raise ValueError("RGB frames must have the same shape and uint8 dtype")
    error = raw.astype(np.int16) - reference.astype(np.int16)
    return dict(changed_channels=int(np.count_nonzero(error)), max_delta=int(np.abs(error).max()),
                changed_pixels=float(np.any(error != 0, axis=-1).mean()),
                rmse=float(np.sqrt(np.mean(error.astype(np.float32)**2))))


def check_camera_drift(drift, context):
    changed, maximum = drift.get("changed_channels"), drift.get("max_delta")
    if type(changed) is not int or type(maximum) is not int:
        raise ValueError(f"{context}: missing RGB channel counts. Regenerate the audit with the current runner")
    if not 0 <= maximum <= 1 or not 0 <= changed <= 64:
        raise ValueError(f"{context}: excessive render drift: {changed} channels, max {maximum}")


class StartFrames:
    def __init__(self, root):
        root = Path(root)
        audit_path, frame_path = root / "audit.json", root / "frames.npz"
        self.sha256 = dict(audit=sha256(audit_path), frames=sha256(frame_path))
        self.rows = {r["seed"]: r for r in json.loads(audit_path.read_text())["episodes"]}
        self.arrays = np.load(frame_path)

    def match(self, seed, observation, state, cameras, proprio, fingerprint):
        row = self.rows[seed]
        fresh = fingerprint(observation, cameras, proprio)
        if (state, fresh["proprio_sha256"]) != (row["state_sha256"], row["proprio_sha256"]):
            raise ValueError(f"Seed {seed}: physical state or proprioception differs from archived start")
        matched, drift = dict(observation), {}
        for camera in cameras:
            image = self.arrays[f"{seed}_{camera}"]
            raw = observation[camera]
            metric = camera_drift(raw, image)
            check_camera_drift(metric, f"Seed {seed}, camera {camera}")
            matched[camera] = image
            drift[camera] = {key: metric[key] for key in ("changed_channels", "max_delta")}
        if fingerprint(matched, cameras, proprio)["rgb_sha256"] != row["rgb_sha256"]:
            raise ValueError(f"Seed {seed}: archived RGB digest is invalid")
        return matched, dict(native_rgb_sha256=fresh["rgb_sha256"], cameras=drift)
