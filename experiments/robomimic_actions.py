"""Normalized robosuite controller actions used by replay, codec and rollout."""

import numpy as np


DIM = 7
HORIZON = 20
EXECUTE = 8
CONTRACT = "robosuite-normalized-osc-6d-plus-gripper-v1"


def recorded_actions(value):
    """Keep the recorded precision, order and gripper sign for raw replay."""
    actions = np.asarray(value)
    if (actions.ndim < 1 or actions.shape[-1] != DIM or not actions.size
            or actions.dtype.kind != "f" or not np.isfinite(actions).all()):
        raise ValueError("Expected finite floating robosuite actions with seven channels")
    return actions


def codec_actions(value):
    actions = recorded_actions(value)
    if np.any(np.abs(actions) > 1.000001):
        raise ValueError("Source actions exceed [-1,1]. Establish the codec scale from the controller contract")
    return actions.astype(np.float32, copy=False)


def simulator_actions(decoded):
    """Apply the controller bounds without a LIBERO scale or gripper sign flip."""
    actions = np.asarray(decoded)
    if (actions.ndim < 1 or actions.shape[-1] != DIM or not actions.size
            or actions.dtype.kind != "f" or not np.isfinite(actions).all()):
        raise ValueError("Expected a finite decoded action array with seven channels")
    return np.clip(actions, -1, 1)
