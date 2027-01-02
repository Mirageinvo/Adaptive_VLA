"""FP32 anchored delta heads over a frozen right-arm Action Tree."""
from pathlib import Path

import numpy as np
import torch
from torch import nn

from .data import sha256_file
from .grip_refit import GripHead
from .grip_refit_cache import DEPTHS, attach_features, pool
from .observe import Plan
from .policy import decode_tree
from .protocol import TASKS
from .tree import model_inputs


SCHEMA = "stack_cans_delta_r8_observe_v1"


def anchored_targets(state, target):
    return target.float()[..., :6] - state.float()[..., None, :6]


def decode_delta(state, normalized, center, scale):
    # Re-anchor every H20 command independently to the one observation.
    with torch.autocast(device_type=state.device.type, enabled=False):
        return state.float()[..., None, :6] + (normalized.float() * scale.float() + center.float())


class DeltaReadout(nn.Module):
    def __init__(self, state_center, state_scale, delta_center, delta_scale):
        super().__init__()
        self.register_buffer("state_center", torch.as_tensor(state_center, dtype=torch.float32))
        self.register_buffer("state_scale", torch.as_tensor(state_scale, dtype=torch.float32))
        self.register_buffer("delta_center", torch.as_tensor(delta_center, dtype=torch.float32))
        self.register_buffer("delta_scale", torch.as_tensor(delta_scale, dtype=torch.float32))
        self.encode = nn.Sequential(nn.LayerNorm(1024), nn.Linear(1024, 64), nn.GELU())
        self.motion = nn.Sequential(nn.Linear(64*2+7+6+1, 96), nn.GELU(), nn.Linear(96, 6))
        nn.init.zeros_(self.motion[-1].weight)
        nn.init.zeros_(self.motion[-1].bias)
        self.grip = GripHead()

    def forward(self, x, state, arm_prior, grip_prior):
        embed = self.encode(x.float())
        context = embed.mean(1, keepdim=True).expand_as(embed)
        z = ((state.float()-self.state_center)/self.state_scale).clamp(-8, 8)
        z = z[:, None, :].expand(-1, embed.shape[1], -1)
        arm = ((arm_prior.float()-state[:, None, :6].float())/.05).clamp(-6, 6)
        time = torch.linspace(-1, 1, embed.shape[1], device=embed.device)
        time = time[None, :, None].expand(embed.shape[0], -1, -1)
        return self.motion(torch.cat((embed, context, z, arm, time), dim=-1)), self.grip(x, grip_prior)

    def absolute(self, state, norm):
        return decode_delta(state, norm, self.delta_center, self.delta_scale)


class DeltaObserver:
    """V3 predictor for audit. Its manifest blocks physical execution."""
    def __init__(self, policy, depth, checkpoint, expected_sha256):
        checkpoint = Path(checkpoint)
        if sha256_file(checkpoint) != expected_sha256:
            raise ValueError("Delta checkpoint digest mismatch")
        blob = torch.load(checkpoint, map_location="cpu", weights_only=True)
        m = blob["manifest"]
        if (m["schema"] != SCHEMA or not m["observe_only"] or depth not in DEPTHS or
                m["parent"] != policy.digest or m["split"] != policy.bar_config["split_sha256"]
                or policy.mode != "tree" or policy.depth != depth):
            raise ValueError("Delta checkpoint does not match the frozen Tree or split")
        self.head = DeltaReadout(m["state_center"], m["state_scale"], m["delta_center"], m["delta_scale"])
        self.head.load_state_dict(blob["heads"][depth], strict=True)
        if (any(not torch.isfinite(v).all() for v in self.head.state_dict().values())
                or (self.head.delta_scale <= 0).any() or (self.head.state_scale <= 0).any()):
            raise ValueError("Invalid delta head")
        self.policy = policy
        self.head.eval().requires_grad_(False).to(policy.device)
        self.features, self.hooks = attach_features(policy.model.requires_grad_(False), (depth,))
        self.depth, self.digest, self.grip_mode = depth, expected_sha256, "open_probability"
        self.bar_config = policy.bar_config
        self.manifest = dict(policy.manifest, observe_only=True, depth=depth, delta_schema=SCHEMA,
                             delta_head_sha256=expected_sha256, grip_head_sha256=expected_sha256,
                             target_representation="anchored_delta_fp32", feature_bank_sha256=m["features"])

    @torch.inference_mode()
    def __call__(self, observation):
        p = self.policy
        sample = dict(images=observation.images, cameras=observation.cameras, state=observation.state,
                      instruction=TASKS[observation.task])
        batch, state = model_inputs(p.processor, [sample], p.bar_config, p.device, p.dtype)
        self.features.clear()
        with torch.autocast("cuda", dtype=p.dtype, enabled=p.device.type == "cuda"):
            raw = p.model(batch, p.offset, state, exit_depth=self.depth)
        decoded = decode_tree(raw, p.bar_config["action_center"][:6], p.bar_config["action_scale"][:6])
        x = pool(self.features.pop(self.depth), raw["weights"])
        # model_inputs can cast proprioception to BF16. Keep the original
        # observation for the delta anchor, including the smallest motions.
        q = torch.as_tensor(np.asarray(observation.state), device=p.device, dtype=torch.float32)[None]
        norm, grip = self.head(x, q, decoded["joints_rad"], raw["grip_logit"].float())
        absolute = self.head.absolute(q, norm)[0].cpu().numpy()
        return Plan(observation.session_id, observation.observation_id, observation.task, self.digest,
                    observation.observation_id, absolute, grip[0].sigmoid().cpu().numpy())

    def close(self):
        for hook in self.hooks:
            hook.remove()
