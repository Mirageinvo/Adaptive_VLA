"""Normalized robosuite controller actions used by replay, codec and rollout."""

from dataclasses import asdict, dataclass
import json

import numpy as np


DIM = 7
HORIZON = 20
EXECUTE = 8
CONTRACT = "robosuite-normalized-osc-6d-plus-gripper-v1"
TWO_ARM_CONTRACT = "robosuite-two-osc-6d-plus-gripper-v1"


@dataclass(frozen=True)
class ActionSpec:
    horizon: int
    execute: int
    tokens: int
    blocks: int
    vocab: int = 2048
    action_dim: int = DIM

    @property
    def block_size(self):
        return self.tokens // self.blocks

    def as_dict(self):
        fields = asdict(self)
        if self.action_dim == DIM:
            del fields["action_dim"]
        return fields

    @property
    def contract(self):
        return CONTRACT if self.action_dim == DIM else TWO_ARM_CONTRACT

    @property
    def grippers(self):
        return tuple(range(DIM - 1, self.action_dim, DIM))

    @property
    def arm_axes(self):
        return tuple(i for i in range(self.action_dim) if i not in self.grippers)


DEFAULT_ACTION_SPEC = ActionSpec(HORIZON, EXECUTE, 48, 3)
CODEC_SPECS = {"rvq20": DEFAULT_ACTION_SPEC, "vq8": ActionSpec(8, EXECUTE, 16, 1),
               "rvq20_two_arm": ActionSpec(HORIZON, EXECUTE, 48, 3, action_dim=2 * DIM)}


def action_spec(report):
    fields = report.get("action_spec", DEFAULT_ACTION_SPEC.as_dict())
    if not isinstance(fields, dict) or any(type(value) is not int for value in fields.values()):
        raise ValueError("Invalid action spec in manifest")
    for spec in CODEC_SPECS.values():
        if fields == spec.as_dict():
            return spec
    raise ValueError(f"Unsupported action spec: {fields}")


def check_codec_spec(path, embodiment, spec):
    config = json.loads((path / "config.json").read_text(encoding="utf-8"))
    robot = list(config["embodiment_config"].values())[embodiment]
    actual = (int(robot["duration"] * robot["freq"]), config["n_tokens"],
              config["n_quantizers"], config["vq_codebook_size"])
    if (actual != (spec.horizon, spec.tokens, spec.blocks, spec.vocab)
            or robot["freq"] != 20 or robot["action_dim"] != spec.action_dim
            or config["vq_type"] != ("vq" if spec.blocks == 1 else "rvq")):
        raise SystemExit(f"{path}: codec configuration does not match the recorded action spec")


def recorded_actions(value, *, dimension=DIM):
    """Keep the recorded precision, order and gripper sign for raw replay."""
    actions = np.asarray(value)
    if (actions.ndim < 1 or actions.shape[-1] != dimension or not actions.size
            or actions.dtype.kind != "f" or not np.isfinite(actions).all()):
        raise ValueError(f"Expected finite floating robosuite actions with {dimension} channels")
    return actions


def codec_actions(value, *, dimension=DIM):
    actions = recorded_actions(value, dimension=dimension)
    if np.any(np.abs(actions) > 1.000001):
        raise ValueError("Source actions exceed [-1,1]. Establish the codec scale from the controller contract")
    return actions.astype(np.float32, copy=False)


def padded_action_windows(actions, horizon, stride, *, dimension=DIM):
    actions = codec_actions(actions, dimension=dimension)
    indices = np.arange(0, len(actions), stride)[:, None] + np.arange(horizon)
    valid = indices < len(actions)
    windows = np.zeros((*indices.shape, dimension), dtype=np.float32)
    windows[valid] = actions[indices[valid]]
    return windows, valid


def simulator_actions(decoded, *, dimension=DIM):
    """Apply the controller bounds without a LIBERO scale or gripper sign flip."""
    return np.clip(recorded_actions(decoded, dimension=dimension), -1, 1)
