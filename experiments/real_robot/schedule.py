"""Validation-based stopping with a minimum training budget."""

from dataclasses import asdict, dataclass
import json
import math


@dataclass(frozen=True)
class Budget:
    steps: int
    eval_every: int
    min_steps: int = 0
    patience: int = 0
    min_delta: float = 0.0

    def __post_init__(self):
        if (min(self.steps, self.eval_every) < 1 or not 0 <= self.min_steps <= self.steps
                or self.patience < 0 or not math.isfinite(self.min_delta) or self.min_delta < 0):
            raise ValueError("Invalid training budget or plateau criteria")

    def due(self, step):
        return step == self.steps or step % self.eval_every == 0


def load_budget(path, default):
    if not path.is_file():
        return default
    return Budget(**(asdict(default) | json.loads(path.read_text())))


class Validation:
    def __init__(self, budget):
        self.budget = budget
        self.best = float("inf")
        self.best_step = None
        self.reference = float("inf")
        self.stale = 0

    def update(self, step, value):
        if not math.isfinite(value):
            raise ValueError("Nonfinite validation score")
        better = value < self.best
        if better:
            self.best, self.best_step = value, step
        if value < self.reference - self.budget.min_delta:
            self.reference, self.stale = value, 0
        elif step >= self.budget.min_steps:
            self.stale += 1
        stop = step >= self.budget.min_steps and 0 < self.budget.patience <= self.stale
        return better, stop
