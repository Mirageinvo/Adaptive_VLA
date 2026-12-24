"""Square PPO actor, bounded correction spaces and clipped update loss."""
from math import log1p

import torch
from torch import nn
from torch.distributions import Independent, Normal

from square_selfroll_operator import CLIP, MOTION, N8, bounded_prefix


DEPTHS = (8, 16, 24)
NODE_COUNTS = (4, 8, 16)


class ResidualActorCritic(nn.Module):
    """Use the same network and parameter count in all correction spaces."""

    def __init__(self, context_width, hidden=128):
        super().__init__()
        self.encoder = nn.Sequential(nn.Linear(context_width, hidden), nn.Tanh(), nn.Linear(hidden, hidden), nn.Tanh())
        self.actor = nn.Sequential(nn.Linear(hidden + N8, hidden), nn.Tanh(), nn.Linear(hidden, MOTION))
        self.value = nn.Linear(hidden, 1)
        self.log_std = nn.Parameter(torch.full((MOTION,), -2.0))
        nn.init.zeros_(self.actor[-1].weight)
        nn.init.zeros_(self.actor[-1].bias)

    def forward(self, context, profiles):
        if context.ndim != 2 or profiles.ndim != 3 or profiles.shape[:2] != (len(context), N8):
            raise ValueError("Expected one context vector and one executed-step profile per PPO decision")
        hidden = self.encoder(context)
        repeated = hidden[:, None, :].expand(-1, profiles.shape[-1], -1)
        means = self.actor(torch.cat((repeated, profiles.transpose(1, 2)), dim=-1))
        active = profiles.ne(0).any(dim=1)[..., None]
        means = torch.where(active, means, 0.)
        scale = torch.where(active, self.log_std.clamp(-5, 1).exp(), 1.)
        distribution = Independent(Normal(means, scale), 2)
        return distribution, self.value(hidden).squeeze(-1)


def correction_profiles(plan, mode):
    """Return (batch, executed step, correction node), with unit total step mass."""
    base = plan["base"]
    if mode == "time":
        return torch.eye(N8, device=base.device, dtype=torch.float32).expand(len(base), -1, -1)
    if mode not in ("leaf", "hierarchical"):
        raise ValueError(f"Unknown PPO correction space {mode}")
    levels = (DEPTHS[-1],) if mode == "leaf" else DEPTHS
    profiles = []
    for depth in levels:
        counts = NODE_COUNTS[DEPTHS.index(depth)]
        weights = plan[f"w{depth}"][:, :N8].float()
        if (weights.shape != (len(base), N8, counts) or not torch.isfinite(weights).all()
                or torch.any(weights < 0) or torch.any(weights.sum(-1) <= 0)):
            raise ValueError(f"Invalid Square node weights at L{depth}")
        profiles.append(weights / weights.sum(-1, keepdim=True))
    return torch.cat(profiles, dim=-1) / len(levels)


def edited_plan(base, profiles, sample, valid):
    if (base.ndim != 3 or base.shape[1] < N8 or base.shape[-1] != MOTION + 1
            or profiles.ndim != 3 or profiles.shape[:2] != (len(base), N8)
            or sample.shape != (len(base), profiles.shape[-1], MOTION)
            or valid.shape != (len(base), N8) or valid.dtype != torch.bool):
        raise ValueError("The Square PPO sample does not match the action prefix")
    if not all(torch.isfinite(x).all() for x in (base, profiles, sample)):
        raise ValueError("Nonfinite Square PPO action input")
    shift = CLIP * torch.bmm(profiles.float(), sample.float().tanh())
    return bounded_prefix(base, shift, valid)


def clipped_loss(distribution, value, sample, old_logp, advantage, returns, *, clip=.2):
    """Evaluate the clipped PPO objective on frozen rollout inputs."""
    if not 0 <= clip < 1 or sample.shape != distribution.batch_shape + distribution.event_shape:
        raise ValueError("Invalid PPO clipping range or stored sample shape")
    logp = distribution.log_prob(sample.detach())
    if not value.shape == logp.shape == old_logp.shape == advantage.shape == returns.shape:
        raise ValueError("The PPO batch must contain one log-probability and value per decision")
    log_ratio = logp - old_logp.detach()
    advantage = advantage.detach()
    if not torch.isfinite(log_ratio).all():
        raise FloatingPointError("Nonfinite PPO log-ratio")
    selected = torch.where(advantage >= 0, log_ratio.clamp(max=log1p(clip)),
                           log_ratio.clamp(min=log1p(-clip)))
    policy = -(selected.exp() * advantage).mean()
    critic = (value - returns.detach()).square().mean()
    if not torch.isfinite(policy) or not torch.isfinite(critic):
        raise FloatingPointError("Nonfinite PPO loss")
    return policy, critic
