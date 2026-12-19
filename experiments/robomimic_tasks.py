"""Shared Robomimic PH v1.5 task contracts."""
from dataclasses import dataclass
from pathlib import Path


@dataclass(frozen=True)
class Task:
    env_name: str
    cameras: tuple[str, ...]
    instruction: str
    horizon: int
    source_sha256: str
    revision: str | None = None
    action_dim: int = 7


CAMERAS = ("agentview", "robot0_eye_in_hand")
TASKS = {
    "can": Task("PickPlaceCan", CAMERAS, "Pick up the can and place it in the target bin", 400,
                "86961df85af1b9c6b9d4182a3755a8a4db6d0660cd550e45cca1f7accdb6d73d"),
    "square": Task("NutAssemblySquare", CAMERAS, "Put the square nut on the peg", 400,
                   "3d9d6cadfa9395c5b368c029582dd73f1d4f699c1d82f78f0875e9bded61e596"),
    "tool_hang": Task("ToolHang", ("sideview", "robot0_eye_in_hand"),
                      "Assemble the stand and hang the tool on it", 800,
                      "6b7685edbaee2fa4404421ae8ba9aaeaea618b6304aa031fe55fe007eaa05a13",
                      "b979bd5a1a8bb5c445c0030aa9a493a5ccbdd965"),
    "lift": Task("Lift", CAMERAS, "Pick up and lift the cube", 400,
                 "68f2a8cfe2502de1224f0708fb82e46da07abce108c63e721d72fc1618272f37",
                 "b192ae5e3690beeee11c20a0767cea32cb8e36d9"),
    "transport": Task("TwoArmTransport", ("agentview", "robot0_eye_in_hand", "robot1_eye_in_hand"),
                      "Transfer the payload and remove the obstruction from the target bin", 800,
                      "7ab144d2d6d752f3e48f3b030e34ce1567d168955d1c83f88a788364ba811eb4",
                      "2792056779685d084cac4615f3e2da0f0a337f7a", action_dim=14),
}
TASK_ENVS = {name: spec.env_name for name, spec in TASKS.items()}


def task_paths(task):
    stem = f"{task}_ph_v15"
    return Path("data/robomimic") / stem, Path("reports/robomimic") / stem


def task_from_env(metadata):
    for task, spec in TASKS.items():
        if spec.env_name == metadata["env_name"]:
            return task
    raise ValueError(f"Unsupported Robomimic environment {metadata['env_name']}")


def camera_keys(task):
    return tuple(f"{camera}_image" for camera in TASKS[task].cameras)


def proprio_keys(task):
    return tuple(f"robot{arm}_{key}" for arm in range(TASKS[task].action_dim // 7)
                 for key in ("eef_pos", "eef_quat", "gripper_qpos"))
