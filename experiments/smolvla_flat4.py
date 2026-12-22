"""Four persistent learned queries with joint supervision at all three exits."""
import copy
from pathlib import Path

import torch
from torch import nn

from smolvla_prepare import H, sha
from smolvla_tree import DEPTHS, K21, Readout, Temporal, roots


MODE = "flat4_joint"


def geometry_contract():
    return dict(version="persistent_four_l6_intervals_v1", source_sha256=sha(Path(__file__)))


class Flat4Joint(Temporal):
    def __init__(self, native, horizon=H):
        nn.Module.__init__(self)
        self.native = native.requires_grad_(False).eval()
        self.mode, self.horizon = MODE, horizon
        self.enabled_depths = list(DEPTHS)
        width = native.model.vlm_with_expert.expert_hidden_size
        # Keep the initialization order of Temporal's common parameters.
        template = Readout(width)
        self.heads = nn.ModuleDict({str(d): copy.deepcopy(template) for d in DEPTHS})
        self.query = nn.Parameter(torch.randn(1, 4, width) * 0.02)
        self.duration = K21["Head"](width)

    def decode(self, expert, norm, batch_size, exit_depth):
        x = self.query.expand(batch_size, -1, -1)
        addresses = torch.arange(1, 16, 4, device=x.device)
        self.counters = dict(prefix_layers=16, active=[], heads=[])
        outputs = {}
        for i in range(exit_depth or DEPTHS[-1]):
            self.counters["active"].append(4)
            x = expert.step(i, x, addresses)
            depth = i + 1
            if depth == DEPTHS[0]:
                intervals, weights = roots(self.duration(x), self.horizon)
            if depth in DEPTHS and (exit_depth is None or depth == exit_depth):
                self.counters["heads"].append(depth)
                outputs[depth] = self.heads[str(depth)](norm(x), intervals, weights)
        return outputs if exit_depth is None else outputs[exit_depth]
