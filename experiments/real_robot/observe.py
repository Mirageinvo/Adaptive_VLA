"""Run a versioned PiPER planning cycle with an in-memory observation sink."""

from dataclasses import dataclass
from time import monotonic_ns

import numpy as np

from .protocol import (EXECUTE, FREQUENCY_HZ, HORIZON, IMAGE_SHAPE, JOINT_ORDER, MODEL_CAMERAS,
                       PROPRIO_DIM, SCHEMA_VERSION, TASKS)


@dataclass(frozen=True)
class Observation:
    session_id: str
    observation_id: int
    task: str
    received_ns: int
    cameras: tuple[str, ...]
    images: np.ndarray
    state: np.ndarray
    source_stamps_ns: tuple[int, ...] = ()


@dataclass(frozen=True)
class Plan:
    session_id: str
    observation_id: int
    task: str
    checkpoint_id: str
    plan_id: int
    joints_rad: np.ndarray
    open_probability: np.ndarray | None
    schema_version: int = SCHEMA_VERSION
    horizon: int = HORIZON
    execute: int = EXECUTE
    frequency_hz: int = FREQUENCY_HZ
    side: str = "right"
    joint_order: tuple[str, ...] = JOINT_ORDER
    units: str = "rad"
    position_mode: str = "absolute"
    grip_mode: str = "open_probability"
    grip_width_m: np.ndarray | None = None


def validate_observation(observation):
    if (not observation.session_id or len(observation.session_id) > 128 or observation.observation_id < 0
            or observation.task not in TASKS or observation.cameras != MODEL_CAMERAS
            or observation.images.shape != (len(MODEL_CAMERAS), *IMAGE_SHAPE)
            or observation.images.dtype != np.uint8 or observation.state.shape != (PROPRIO_DIM,)
            or observation.state.dtype != np.float32 or not np.isfinite(observation.state).all()):
        raise ValueError("Malformed PiPER observation")


def validate_plan(observation, plan, checkpoint_id, grip_mode, last_plan=-1):
    if ((plan.session_id, plan.observation_id, plan.task, plan.checkpoint_id)
            != (observation.session_id, observation.observation_id, observation.task, checkpoint_id)
            or plan.plan_id <= last_plan):
        raise ValueError("Plan does not match the observation or repeats an old plan ID")
    if ((plan.schema_version, plan.horizon, plan.execute, plan.frequency_hz, plan.side)
            != (SCHEMA_VERSION, HORIZON, EXECUTE, FREQUENCY_HZ, "right")
            or (plan.units, plan.position_mode, plan.grip_mode) != ("rad", "absolute", grip_mode)
            or plan.joint_order != JOINT_ORDER):
        raise ValueError("Plan has an incompatible action contract")
    width_plan = grip_mode == "width_m"
    grip = plan.grip_width_m if width_plan else plan.open_probability
    alternate = plan.open_probability if width_plan else plan.grip_width_m
    if (plan.joints_rad.shape != (HORIZON, 6) or grip is None or grip.shape != (HORIZON,)
            or alternate is not None or not np.isfinite(plan.joints_rad).all() or not np.isfinite(grip).all()
            or (not width_plan and np.any((grip < 0) | (grip > 1)))):
        raise ValueError("Nonfinite or invalid plan values")
    return grip


class ObservationRunner:
    """Records accepted predictions and their prefix. Contains no hardware sink."""

    def __init__(self, predictor, *, session_id, task, checkpoint_id, max_age_ns,
                 grip_mode="open_probability", clock=monotonic_ns):
        if (max_age_ns <= 0 or not session_id or not checkpoint_id or task not in TASKS
                or grip_mode not in ("open_probability", "width_m")):
            raise ValueError("Invalid observation session")
        self.predictor = predictor
        self.session_id = session_id
        self.task = task
        self.checkpoint_id = checkpoint_id
        self.max_age_ns = max_age_ns
        self.grip_mode = grip_mode
        self.clock = clock
        self.last_observation = -1
        self.last_plan = -1
        self.predictions = []

    def run(self, observation):
        if (observation.session_id != self.session_id or observation.task != self.task
                or observation.observation_id <= self.last_observation):
            raise ValueError("Wrong session, wrong task or duplicate observation")
        self.last_observation = observation.observation_id
        if not 0 <= self.clock() - observation.received_ns <= self.max_age_ns:
            raise ValueError("Observation outside the local time budget")
        validate_observation(observation)
        plan = self.predictor(observation)
        if not 0 <= self.clock() - observation.received_ns <= self.max_age_ns:
            raise ValueError("Plan arrived after the observation time budget")
        grip = validate_plan(observation, plan, self.checkpoint_id, self.grip_mode, self.last_plan)
        self.last_plan = plan.plan_id
        prefix = plan.joints_rad[:EXECUTE].copy(), grip[:EXECUTE].copy()
        self.predictions.append((plan.plan_id, *prefix))
        return prefix
