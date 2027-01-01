"""Shared Cobot Magic observation and action conventions."""

SCHEMA_VERSION = 3
PROPRIO_DIM = 7
HORIZON, EXECUTE, FREQUENCY_HZ = 20, 8, 30
CAMERAS = ("cam_high", "cam_left_wrist", "cam_right_wrist")
MODEL_CAMERAS = (CAMERAS[0], CAMERAS[2])
IMAGE_SHAPE = (480, 640, 3)
JOINT_ORDER = tuple(f"J{i}" for i in range(1, 7))
TASKS = {
    "pick_place_green_beans": "Pick up the green beans can and place it in the green bowl.",
    "stack_cans": "Pick up one can and stack it on the other can.",
}
