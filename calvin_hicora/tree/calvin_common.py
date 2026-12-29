"""Shared helpers for the CALVIN tree/RL transfer (calvin_* modules).

Imports the verified evaluation pieces of ``scripts/hulc_reduced_sr_eval.py``
(environment, task oracle, annotations, BAR loader and adapter) without
modifying them, so every model is rolled out by the same code path.
"""
from __future__ import annotations

import hashlib
import importlib.util
import json
import sys
from pathlib import Path

import numpy as np

TREE_DIR = Path(__file__).resolve().parent
HICORA = TREE_DIR.parent
ACTIONCODEC = HICORA.parent / "third_party" / "actioncodec"
CHAIN_SEED_STRIDE = 100003  # same per-chain seed rule as the SR-300/500 evaluations


def load_module(name: str, path: Path):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    assert spec.loader is not None
    spec.loader.exec_module(module)
    return module


def load_eval_modules():
    """Return (sr_eval, helpers): the reference evaluator module and the HULC helpers."""
    if str(ACTIONCODEC) not in sys.path:
        sys.path.insert(0, str(ACTIONCODEC))
    helpers = load_module("calvin_hicora_helpers_ns", HICORA / "evaluator" / "calvin_hulc_helpers.py")
    sr_eval = load_module("hulc_reduced_sr_eval_ref", HICORA / "scripts" / "hulc_reduced_sr_eval.py")
    return sr_eval, helpers


def sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def canonical_json(obj) -> bytes:
    return json.dumps(obj, sort_keys=True, separators=(",", ":")).encode()


def physical_state_hash(robot_obs: np.ndarray, scene_obs: np.ndarray) -> str:
    """Hash of the physical start state; chains sharing it form one bootstrap cluster."""
    blob = np.concatenate([np.asarray(robot_obs, np.float64), np.asarray(scene_obs, np.float64)])
    return sha256_bytes(np.round(blob, 6).tobytes())[:16]


def chain_seed(base_seed: int, seq_id: int) -> int:
    return (int(base_seed) + CHAIN_SEED_STRIDE * int(seq_id)) % (2**31 - 1)
