"""Paired interventions on right-jaw width, RGB and the remaining state of a frozen joint Tree."""
from itertools import product

import numpy as np

from .piper_intent_probe import PATHS, SHIFTS, modified_inputs, predict
from .protocol import EXECUTE


def splice(previous, current, rgb, other, width):
    """Select two-frame input factors, in order RGB, state[:13], state[13]."""
    image_source = current if rgb else previous
    state = (current if other else previous)["state"].copy()
    state[-1] = (current if width else previous)["state"][-1]
    return dict(image_source, state=state)


def intervene(policy, sample, events, limits):
    # All variants are independently evaluated. Do not alter the demonstrator's future state.
    traces = {}
    for event in events:
        kind, index = event["direction"], event["action_index"]
        origin = index - index % EXECUTE
        past, future = sample(origin), sample(origin + EXECUTE)
        pre_width = past["state"][-1]
        memo = {}

        def forward(row, projection=None):
            if projection is None:
                projection = row["state"]
            key = (row["start"], row["state"].tobytes(), projection.tobytes())
            if key not in memo:
                memo[key] = predict(policy, row, projection)
            return memo[key]

        for flags in product((0, 1), repeat=3):
            code = "".join(map(str, flags))
            traces[f"{kind}_mix_{code}"] = forward(splice(past, future, *flags))
        # Change one pathway or both. Omit any out-of-range dose instead of silently clipping it.
        for label, t in (("start", origin), ("onset", index), ("next", origin + EXECUTE)):
            row = sample(t)
            width = float(row["state"][-1])
            traces[f"{kind}_{label}_measured"] = np.float64(width)
            traces[f"{kind}_{label}_zero"] = forward(row)
            for delta in SHIFTS:
                changed = np.float32(width + delta / 1000)
                if not limits.lower[6] <= float(changed) <= limits.upper[6]:
                    continue
                for path in PATHS:
                    traces[f"{kind}_{label}_{path}_{delta}"] = forward(*modified_inputs(row, changed, path))
        # Real successive RGB frames at a fixed pre-event width, and at a fixed full state.
        for t in range(index - 8, index + 13):
            row = sample(t)
            traces[f"{kind}_width_fixed_{t-index}"] = forward(*modified_inputs(row, pre_width, "both"))
            traces[f"{kind}_rgb_only_{t-index}"] = forward(splice(past, row, True, False, False))
        print("perturbations", kind, index, len(memo), flush=True)
    return traces
