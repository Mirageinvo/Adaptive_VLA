"""Minimal CALVIN HULC eval helpers (no calvin_agent.models / pyhash deps).

Vendored from calvin_agent.evaluation.utils + multistep_sequences for reduced
SR eval. Keep behavior aligned with upstream; do not invent success thresholds.
"""

from __future__ import annotations

import contextlib
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from copy import deepcopy
import functools
from itertools import product
import logging
import multiprocessing
from operator import add

import numpy as np
from numpy import pi

logger = logging.getLogger(__name__)


def fnv1_32(data: bytes) -> int:
    """Pure-Python FNV-1 32-bit (matches pyhash.fnv1_32 for ASCII keys)."""
    h = 0x811C9DC5
    for b in data:
        h = (h * 0x01000193) & 0xFFFFFFFF
        h ^= b
    return h


@contextlib.contextmanager
def temp_seed(seed):
    state = np.random.get_state()
    np.random.seed(seed)
    try:
        yield
    finally:
        np.random.set_state(state)


def count_success(results):
    count = Counter(results)
    step_success = []
    for i in range(1, 6):
        n_success = sum(count[j] for j in reversed(range(i, 6)))
        sr = n_success / len(results) if results else 0.0
        step_success.append(sr)
    return step_success


def get_env_state_for_initial_condition(initial_condition):
    robot_obs = np.array(
        [
            0.02586889,
            -0.2313129,
            0.5712808,
            3.09045411,
            -0.02908596,
            1.50013585,
            0.07999963,
            -1.21779124,
            1.03987629,
            2.11978254,
            -2.34205014,
            -0.87015899,
            1.64119093,
            0.55344928,
            1.0,
        ]
    )
    block_rot_z_range = (pi / 2 - pi / 8, pi / 2 + pi / 8)
    block_slider_left = np.array([-2.40851662e-01, 9.24044687e-02, 4.60990009e-01])
    block_slider_right = np.array([7.03416330e-02, 9.24044687e-02, 4.60990009e-01])
    block_table = [
        np.array([5.00000896e-02, -1.20000177e-01, 4.59990009e-01]),
        np.array([2.29995412e-01, -1.19995140e-01, 4.59990010e-01]),
    ]
    seed = fnv1_32(str(initial_condition.values()).encode("utf-8"))
    with temp_seed(seed):
        np.random.shuffle(block_table)

        scene_obs = np.zeros(24)
        if initial_condition["slider"] == "left":
            scene_obs[0] = 0.28
        if initial_condition["drawer"] == "open":
            scene_obs[1] = 0.22
        if initial_condition["lightbulb"] == 1:
            scene_obs[3] = 0.088
        scene_obs[4] = initial_condition["lightbulb"]
        scene_obs[5] = initial_condition["led"]
        if initial_condition["red_block"] == "slider_right":
            scene_obs[6:9] = block_slider_right
        elif initial_condition["red_block"] == "slider_left":
            scene_obs[6:9] = block_slider_left
        else:
            scene_obs[6:9] = block_table[0]
        scene_obs[11] = np.random.uniform(*block_rot_z_range)
        if initial_condition["blue_block"] == "slider_right":
            scene_obs[12:15] = block_slider_right
        elif initial_condition["blue_block"] == "slider_left":
            scene_obs[12:15] = block_slider_left
        elif initial_condition["red_block"] == "table":
            scene_obs[12:15] = block_table[1]
        else:
            scene_obs[12:15] = block_table[0]
        scene_obs[17] = np.random.uniform(*block_rot_z_range)
        if initial_condition["pink_block"] == "slider_right":
            scene_obs[18:21] = block_slider_right
        elif initial_condition["pink_block"] == "slider_left":
            scene_obs[18:21] = block_slider_left
        else:
            scene_obs[18:21] = block_table[1]
        scene_obs[23] = np.random.uniform(*block_rot_z_range)

    return robot_obs, scene_obs


# --- multistep sequences (from calvin_agent.evaluation.multistep_sequences) ---

task_categories = {
    "rotate_red_block_right": 1,
    "rotate_red_block_left": 1,
    "rotate_blue_block_right": 1,
    "rotate_blue_block_left": 1,
    "rotate_pink_block_right": 1,
    "rotate_pink_block_left": 1,
    "push_red_block_right": 1,
    "push_red_block_left": 1,
    "push_blue_block_right": 1,
    "push_blue_block_left": 1,
    "push_pink_block_right": 1,
    "push_pink_block_left": 1,
    "move_slider_left": 2,
    "move_slider_right": 2,
    "open_drawer": 3,
    "close_drawer": 3,
    "lift_red_block_table": 4,
    "lift_red_block_slider": 4,
    "lift_red_block_drawer": 4,
    "lift_blue_block_table": 4,
    "lift_blue_block_slider": 4,
    "lift_blue_block_drawer": 4,
    "lift_pink_block_table": 4,
    "lift_pink_block_slider": 4,
    "lift_pink_block_drawer": 4,
    "place_in_slider": 5,
    "place_in_drawer": 5,
    "stack_block": 6,
    "unstack_block": 6,
    "turn_on_lightbulb": 7,
    "turn_off_lightbulb": 7,
    "turn_on_led": 7,
    "turn_off_led": 7,
    "push_into_drawer": 8,
}


def _flatten(t):
    return [tuple(item.tolist()) for sublist in t for item in sublist]


def _check_sequence(state, seq, tasks):
    for task_name in seq:
        states = _valid_task(state, tasks[task_name])
        if len(states) != 1:
            return False
        state = states[0]
    categories = [task_categories[name] for name in seq]
    return len(categories) == len(set(categories))


def _valid_task(state, task):
    """Placeholder — real valid_task is defined below with full tasks table."""
    raise NotImplementedError


# Load full sequence generator by executing upstream file with our temp_seed.
def _load_upstream_get_sequences():
    import importlib.util
    from pathlib import Path

    upstream = (
        Path(__file__).resolve().parents[1]
        / "env"
        / "calvin"
        / "calvin_models"
        / "calvin_agent"
        / "evaluation"
        / "multistep_sequences.py"
    )
    if not upstream.is_file():
        raise FileNotFoundError(upstream)
    # Build a tiny shim package so `from calvin_agent.evaluation.utils import temp_seed` works.
    import sys
    import types

    utils_mod = types.ModuleType("calvin_agent.evaluation.utils")
    utils_mod.temp_seed = temp_seed
    pkg_calvin = types.ModuleType("calvin_agent")
    pkg_eval = types.ModuleType("calvin_agent.evaluation")
    sys.modules["calvin_agent"] = pkg_calvin
    sys.modules["calvin_agent.evaluation"] = pkg_eval
    sys.modules["calvin_agent.evaluation.utils"] = utils_mod

    spec = importlib.util.spec_from_file_location(
        "calvin_agent.evaluation.multistep_sequences", upstream
    )
    mod = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = mod
    assert spec.loader is not None
    spec.loader.exec_module(mod)
    return mod.get_sequences


get_sequences = None  # set lazily


def ensure_get_sequences():
    global get_sequences
    if get_sequences is None:
        get_sequences = _load_upstream_get_sequences()
    return get_sequences
