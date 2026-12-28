"""Physical milestones for Square rollouts and held-out demonstrations."""
import numpy as np


LIFT_M = .025
PEG_XY_M = .05
EVENTS = ("grasp", "lift", "near_peg", "release_near_peg")


class SquareProgress:
    def __init__(self, env):
        self.task = env.base_env
        self.nut = self.task.nuts[0]
        self.gripper = self.task.robots[0].gripper
        self.body = self.task.obj_body_id[self.nut.name]
        self.initial_z = float(self.task.sim.data.body_xpos[self.body, 2])
        self.first_steps = dict.fromkeys(EVENTS)
        self.max_rise = 0.
        self.was_held = False
        self.releases = 0

    def step(self, index):
        positions = self.task.sim.data.body_xpos
        nut = positions[self.body]
        rise = float(nut[2] - self.initial_z)
        distance = float(np.linalg.norm(nut[:2] - positions[self.task.peg1_body_id, :2]))
        held = bool(self.task._check_grasp(gripper=self.gripper, object_geoms=self.nut.contact_geoms))
        self.max_rise = max(self.max_rise, rise)
        if self.was_held and not held:
            self.releases += 1
        reached = (held, held and rise >= LIFT_M, held and rise >= LIFT_M and distance <= PEG_XY_M,
                   self.was_held and not held and self.first_steps["near_peg"] is not None and distance <= PEG_XY_M)
        for event, hit in zip(EVENTS, reached, strict=True):
            if hit and self.first_steps[event] is None:
                self.first_steps[event] = index
        self.was_held = held

    def summary(self):
        return dict(first_steps=self.first_steps.copy(), max_nut_rise_m=self.max_rise, releases=self.releases)


def failure_stage(progress, success):
    if success:
        return "success"
    for event in EVENTS:
        if progress["first_steps"][event] is None:
            return "before_" + event
    return "after_release_near_peg"


def motion_phase(steps, index):
    for event, label in reversed(tuple(zip(EVENTS, ("grasp", "carry", "near_peg", "after_release"), strict=True))):
        if steps[event] is not None and steps[event] <= index:
            return label
    return "approach"
