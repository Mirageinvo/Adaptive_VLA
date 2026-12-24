"""Bounded Square action residuals shared by the K-53 adaptation controls."""
import torch
from torch import nn

from k32_operator import CLIP, N8, RMS_CAP


LEAVES = 16
MOTION = 6


def bounded_prefix(base, delta, valid):
    """Apply a bounded six-axis edit and preserve the gripper and unexecuted tail."""
    delta = delta.float().clamp(-CLIP, CLIP).masked_fill(~valid[..., None], 0)
    count = valid.sum(dim=1)[:, None, None].clamp_min(1) * MOTION
    rms = (delta.square().sum(dim=(1, 2), keepdim=True) / count).clamp_min(RMS_CAP ** 2).sqrt()
    reference = base[:, :N8, :MOTION]
    arm = (reference.float() + delta * (RMS_CAP / rms)).clamp(-1., 1.).to(reference.dtype)
    if not torch.is_grad_enabled():
        arm = torch.where(delta == 0, reference, arm)
    grip = base[:, :N8, MOTION:]
    return torch.cat((torch.cat((arm, grip), dim=-1), base[:, N8:]), dim=1)


def prefix_features(hidden, weights, valid):
    """Extract eight executed steps and mask padding before measuring contributions."""
    batch = len(hidden)
    if (hidden.ndim != 4 or hidden.shape[1] != LEAVES or hidden.shape[2] < N8
            or weights.ndim != 3 or weights.shape[0] != batch or weights.shape[1] != hidden.shape[2]
            or weights.shape[2] != LEAVES or valid.shape != (batch, N8) or valid.dtype != torch.bool):
        raise ValueError("Expected sixteen Square readout queries and an eight-step execution mask")
    features = hidden[:, :, :N8].float().masked_fill(~valid[:, None, :, None], 0)
    contribution = weights[:, :N8].float().masked_fill(~valid[:, :, None], 0)
    return features, contribution


class LocalGate(nn.Module):
    """Equal-parameter Scalar, Time, Leaf and branch-tied gates for one projection."""

    def __init__(self, width, mode):
        super().__init__()
        if mode not in ("scalar", "time", "leaf", "branch"):
            raise ValueError(f"Unsupported Square gate mode {mode}")
        self.mode = mode
        self.net = nn.Sequential(nn.LayerNorm(width + N8), nn.Linear(width + N8, 32),
                                 nn.GELU(), nn.Linear(32, 1))
        nn.init.zeros_(self.net[-1].weight)
        nn.init.constant_(self.net[-1].bias, 2.)

    def forward(self, hidden, weights, valid):
        hidden, weights = prefix_features(hidden, weights, valid)
        if self.mode in ("scalar", "time"):
            pooled = torch.einsum("btl,blth->bth", weights, hidden)
            indices = torch.eye(N8, dtype=pooled.dtype, device=pooled.device).expand(len(pooled), -1, -1)
            logits = self.net(torch.cat((pooled, indices), dim=-1))
            if self.mode == "scalar":
                logits = (logits * valid[..., None]).sum(1, keepdim=True) / valid.sum(1)[:, None, None].clamp_min(1)
            return logits.sigmoid()

        profile = weights.transpose(1, 2)
        feature_sum = (hidden * profile[..., None]).sum(dim=2)
        leaves_per_gate = 4 if self.mode == "branch" else 1
        if leaves_per_gate > 1:
            profile = profile.unflatten(1, (-1, leaves_per_gate)).sum(2)
            feature_sum = feature_sum.unflatten(1, (-1, leaves_per_gate)).sum(2)
        features = feature_sum / profile.sum(dim=-1, keepdim=True).clamp_min(1e-12)
        gates = self.net(torch.cat((features, profile), dim=-1)).squeeze(-1).sigmoid()
        return gates.repeat_interleave(leaves_per_gate, dim=1)[:, None, :]


class LocalResidual(nn.Module):
    """K-46 style projection in the Square normalized motion coordinates."""

    def __init__(self, width):
        super().__init__()
        self.projection = nn.Linear(width + 1, MOTION, bias=False)
        nn.init.zeros_(self.projection.weight)

    def forward(self, base, latent, hidden, weights, valid, *, gates=None):
        if (base.ndim != 3 or base.shape[-1] != MOTION + 1 or base.shape[1] != hidden.shape[2]
                or latent.shape != base.shape[:-1] + (MOTION,) or len(base) != len(hidden)):
            raise ValueError("Expected aligned Square commands and motion latents")
        with torch.autocast(device_type=base.device.type, enabled=False):
            hidden, weights = prefix_features(hidden, weights, valid)
            if gates is not None:
                if (gates.ndim != 3 or gates.shape[0] != len(base) or gates.shape[1] not in (1, N8)
                        or gates.shape[2] not in (1, LEAVES)):
                    raise ValueError("Gate must broadcast over the configured steps and queries")
                weights = weights * gates.float()
            mass = weights.sum(dim=-1, keepdim=True)
            mixed = torch.einsum("btl,blth->bth", weights, hidden)
            shift = self.projection(torch.cat((mass, mixed), dim=-1))
            z = latent[:, :N8].float()
            return bounded_prefix(base, torch.tanh(z + shift) - torch.tanh(z), valid)
