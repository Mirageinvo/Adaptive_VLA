"""Physical milestones for Square rollouts and held-out demonstrations."""
import numpy as np


LIFT_M = .025
PEG_XY_M = .05
EVENTS = ("grasp", "lift", "near_peg", "release_near_peg")
RELEASE_STEPS = 3


class ContactHistory:
    """Debounce contact loss. Opening-command evidence is optional."""

    def __init__(self, release_steps=RELEASE_STEPS):
        if release_steps < 2:
            raise ValueError("Release confirmation requires multiple frames")
        self.release_steps = release_steps
        self.samples = []
        self.events = []
        self.held = False
        self.pending = []

    def update(self, index, contact, distance, rise, opening=None):
        if self.samples and index != self.samples[-1]["step"] + 1:
            raise ValueError("Contact samples must be consecutive")
        sample = dict(step=index, contact=bool(contact), peg_distance_m=distance,
                      rise_m=rise, opening_command=opening)
        self.samples.append(sample)
        if contact:
            if not self.held and self.events:
                self.events.append(dict(kind="regrasp", step=index))
            self.pending.clear()
            self.held = True
        elif self.held:
            self.pending.append(sample)
            if len(self.pending) == self.release_steps:
                near = all(s["peg_distance_m"] <= PEG_XY_M for s in self.pending)
                opening_seen = any(s["opening_command"] is True for s in self.pending)
                opened_lifted = opening_seen and max(s["rise_m"] for s in self.pending) >= LIFT_M
                kind = ("commanded_release_near_peg" if near and opened_lifted
                        else "release_near_peg_unclassified" if near else "loss_away_from_peg")
                self.events.append(dict(kind=kind, step=self.pending[0]["step"], confirmed_at=index))
                self.pending.clear()
                self.held = False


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
        self.contact = ContactHistory()

    def step(self, index, action=None):
        positions = self.task.sim.data.body_xpos
        nut = positions[self.body]
        rise = float(nut[2] - self.initial_z)
        distance = float(np.linalg.norm(nut[:2] - positions[self.task.peg1_body_id, :2]))
        held = bool(self.task._check_grasp(gripper=self.gripper, object_geoms=self.nut.contact_geoms))
        # The robosuite Panda gripper uses a negative command to open.
        opening = None if action is None else bool(np.asarray(action)[-1] < 0)
        self.contact.update(index, held, distance, rise, opening)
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
        return dict(first_steps=self.first_steps.copy(), max_nut_rise_m=self.max_rise, releases=self.releases,
                    contact_v2=dict(release_frames=self.contact.release_steps,
                                    samples=self.contact.samples, events=self.contact.events))


def failure_stage(progress, success):
    if success:
        return "success"
    for event in EVENTS:
        if progress["first_steps"][event] is None:
            return "before_" + event
    return "after_release_near_peg"


def contact_failure_stage(progress, success):
    """Summarize the last confirmed loss, retaining legacy results elsewhere."""
    if success:
        return "success"
    events = progress["contact_v2"]["events"]
    if events and events[-1]["kind"] != "regrasp":
        return events[-1]["kind"]
    for event in EVENTS[:-1]:
        if progress["first_steps"][event] is None:
            return "before_" + event
    return "held_or_unconfirmed_loss"


def motion_phase(steps, index):
    for event, label in reversed(tuple(zip(EVENTS, ("grasp", "carry", "near_peg", "after_release"), strict=True))):
        if steps[event] is not None and steps[event] <= index:
            return label
    return "approach"
