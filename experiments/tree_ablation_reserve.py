"""Compare official LIBERO starts with the archived K-33/K-34 pre-wait states."""
import hashlib
import json
from pathlib import Path

import numpy as np

from smolvla_prepare import SUITE, array_hash, read, sha


SPACES = {0: 5, 1: 300}
QPOS_ATOL = 1e-6


def qpos_matches(official, archived, nq, nv):
    """Conservatively exclude matching joints even if velocities or fixtures differ."""
    if (official.ndim != 1 or archived.ndim != 2 or nq <= 0 or nv <= 0
            or official.size != 1 + nq + nv or archived.shape[1] != official.size
            or not np.isfinite(official).all() or not np.isfinite(archived).all()):
        raise ValueError("Incompatible flattened LIBERO simulator states")
    return np.flatnonzero(np.all(np.isclose(archived[:, 1:1 + nq], official[1:1 + nq],
                                           rtol=0, atol=QPOS_ATOL), axis=1))


def legacy_start_exclusions(bank, manifest_path):
    from lerobot.envs.libero import _get_suite, get_task_init_states

    manifest_path = Path(manifest_path).resolve()
    manifest = read(manifest_path)
    files = {Path(path).as_posix().removeprefix("./"): value for path, value in manifest["files"].items()}
    suite = _get_suite(SUITE)
    if len(suite.tasks) != 10:
        raise ValueError("Expected the full LIBERO-Long task suite")
    root = manifest_path.parents[2]  # reports/k33/bank_manifest.json lives under the archive checkout.
    matches, provenance = [], []
    for task, spec in enumerate(suite.tasks):
        official = get_task_init_states(suite, task)
        rows = [row for row in bank["reserve"] if row["task_id"] == task]
        for row in rows:
            if row["task_name"] != spec.name or array_hash(official[row["init_id"]]) != row["raw_init_sha256"]:
                raise ValueError(f"Official start catalog changed for LIBERO task {task}")
        for space, count in SPACES.items():
            relative = f"data/k33/bank/s{space}/t{task}.npz"
            path = root / relative
            expected = files.get(relative) or files.get(path.as_posix())
            with path.open("rb") as stream:
                digest = hashlib.file_digest(stream, "sha1").hexdigest()
            if expected is None or digest != expected:
                raise ValueError(f"{path}: archived start bank differs from its manifest")
            with np.load(path, allow_pickle=False) as data:
                meta = json.loads(str(data["meta"]))
                states, indices = data["S0"], data["idx"]
                if len(states) != count or len(indices) != count or len(set(indices.tolist())) != count:
                    raise ValueError(f"{path}: incomplete coverage of archived space {space}, task {task}")
                for row in rows:
                    state = np.asarray(official[row["init_id"]])
                    for index in qpos_matches(state, states, meta["nq"], meta["nv"]):
                        matches.append(dict(task_id=task, raw_init_sha256=row["raw_init_sha256"],
                                            space=space, index=int(indices[index])))
            provenance.append(dict(path=str(path), sha1=digest, task_id=task, space=space, count=count))
    return dict(manifest=str(manifest_path), manifest_sha256=sha(manifest_path), bank_id=manifest["bank_id"],
                suite=SUITE, coverage=provenance, matches=matches, qpos_atol=QPOS_ATOL)
