"""Apply an archived first camera observation after testing the new render."""
import json
from pathlib import Path

import numpy as np

from robomimic_can_replay import sha256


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
            if raw.shape != image.shape or raw.dtype != image.dtype or raw.dtype != np.uint8:
                raise ValueError(f"Seed {seed}: invalid shape or dtype for {camera}")
            error = np.abs(raw.astype(np.int16) - image.astype(np.int16))
            changed, maximum = int(np.count_nonzero(error)), int(error.max())
            if maximum > 1 or changed > 64:
                raise ValueError(f"Seed {seed}: excessive render drift in {camera}: {changed} channels, max {maximum}")
            matched[camera] = image
            drift[camera] = dict(changed_channels=changed, max_delta=maximum)
        if fingerprint(matched, cameras, proprio)["rgb_sha256"] != row["rgb_sha256"]:
            raise ValueError(f"Seed {seed}: archived RGB digest is invalid")
        return matched, dict(native_rgb_sha256=fresh["rgb_sha256"], cameras=drift)
