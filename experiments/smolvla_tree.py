"""Temporal K-34 with the native LeRobot 0.4.4 attention kernels. No visual router."""
import copy

import torch
from torch import nn

import k21_tree
from smolvla_prepare import H

DEPTHS = (6, 10, 16)
K21 = k21_tree.build(torch)


def prefix(native, batch):
    from lerobot.policies.smolvla.modeling_smolvla import make_att_2d_masks
    from lerobot.utils.constants import OBS_LANGUAGE_ATTENTION_MASK, OBS_LANGUAGE_TOKENS
    m = native.model
    embeds, pad, pattern = m.embed_prefix(*native.prepare_images(batch), batch[OBS_LANGUAGE_TOKENS],
                                          batch[OBS_LANGUAGE_ATTENTION_MASK], native.prepare_state(batch))
    _, kv = m.vlm_with_expert.forward(attention_mask=make_att_2d_masks(pad, pattern),
                                      position_ids=pad.cumsum(1) - 1, inputs_embeds=[embeds, None],
                                      use_cache=True, fill_kv_cache=True)
    return pad, kv


class Expert:
    def __init__(self, core, pad, kv):
        self.core, self.pad, self.kv = core, pad, kv
        self.layers = core.get_model_layers([core.get_vlm_model().text_model, core.lm_expert])
        self.head_dim = core.vlm.config.text_config.head_dim

    def step(self, i, x, addresses, causal=False):
        b, n, _ = x.shape
        pos = self.pad.sum(-1, keepdim=True) + addresses[None]
        visible = torch.ones((b, n, n), device=x.device, dtype=torch.bool)
        if causal:
            visible = visible.tril()
        mask = torch.cat([self.pad[:, None].expand(-1, n, -1), visible], 2)
        fn = self.core.forward_attn_layer if i % 2 == 0 else self.core.forward_cross_attn_layer
        out, _ = fn(self.layers, [None, x], i, pos, mask, b, self.head_dim,
                    use_cache=True, fill_kv_cache=False, past_key_values=self.kv)
        layer = self.layers[1][i]
        proj = layer.self_attn.o_proj
        residual = proj(out[-1].to(proj.weight.dtype)) + x
        return layer.mlp(layer.post_attention_layernorm(residual)) + residual


@torch.no_grad()
def check_expert(native, batch, noise):
    """Check the native suffix path before replacing noisy commands by queries."""
    m = native.model
    core = m.vlm_with_expert
    pad, kv = prefix(native, batch)
    adapter = Expert(core, pad, kv)
    trace = {}
    handles = []
    for d in (1, 2, 6, 10, 16):
        module = core.lm_expert.layers[d].input_layernorm if d < 16 else core.lm_expert.norm
        def record(_, inputs, depth=d):
            trace[depth] = inputs[0].detach().clone()
        handles.append(module.register_forward_pre_hook(record))
    time = noise.new_ones(noise.shape[0])
    try:
        ref = m.denoise_step(pad, kv, noise, time)
    finally:
        for handle in handles:
            handle.remove()
    ids = torch.arange(H, device=noise.device)
    x = noise.clone()
    err = {}
    for step in range(10):
        t = time * (1 - step * 0.1)
        h = m.embed_suffix(x, t)[0]
        for i in range(16):
            h = adapter.step(i, h, ids, causal=True)
            if not step and i + 1 in trace:
                torch.testing.assert_close(h, trace[i+1], rtol=1e-4, atol=1e-5)
                err[str(i+1)] = (h - trace[i+1]).abs().max().item()
        v = m.action_out_proj(core.lm_expert.norm(h).float())
        if not step:
            torch.testing.assert_close(v, ref, rtol=1e-4, atol=1e-5)
        x = x + (-0.1) * v
    plan = native.predict_action_chunk(dict(batch), noise=noise)
    torch.testing.assert_close(x[..., :7], plan, rtol=1e-4, atol=1e-5)
    return dict(layer_max_error=err, plan_max_error=(x[..., :7] - plan).abs().max().item())


def weights(intervals, horizon, parent=None, cut=None):
    x = torch.arange(horizon, device=intervals.device, dtype=torch.float32) + 0.5
    if parent is None:
        edges = intervals[:, 1:, 0]
        s = torch.sigmoid((x[None, :, None] - edges[:, None]) / (0.025 * horizon))
        return torch.nn.functional.pad(s, (1, 0), value=1.) - torch.nn.functional.pad(s, (0, 1))
    width = intervals[..., 1] - intervals[..., 0]
    s = torch.sigmoid((x[None, :, None] - cut[:, None]) / (0.1 * width[:, None]))
    return torch.stack((parent * (1 - s), parent * s), -1).flatten(-2)


def roots(logits, horizon):
    # K-21 root widths and temperature scale linearly in physical time.
    iv = K21["root"](logits.float()) * (horizon / k21_tree.T)
    return iv, weights(iv, horizon)


def children(iv, w, logits, horizon):
    child, cut = K21["split"](iv, logits.float())
    return child, weights(iv, horizon, w, cut)


class Readout(nn.Module):
    def __init__(self, width):
        super().__init__()
        self.norm = nn.LayerNorm(width)
        self.mlp = nn.Sequential(nn.Linear(width + 2 * k21_tree.PHI, 128), nn.GELU(),
                                 nn.Linear(128, 128), nn.GELU(), nn.Linear(128, 7))

    def forward(self, x, iv, w):
        b, n, _ = x.shape
        horizon = w.size(1)
        time = torch.arange(horizon, device=x.device, dtype=torch.float32) + .5
        local = 2 * (time - iv.mean(-1, keepdim=True)) / (iv[..., 1:] - iv[..., :1])
        inp = torch.cat([self.norm(x.float())[:, :, None].expand(-1, -1, horizon, -1),
                         K21["phi"](local.clamp(-2, 2)),
                         K21["phi"](time / horizon).expand(b, n, -1, -1)], -1)
        y = torch.einsum("btn,bntc->btc", w, self.mlp(inp).float())
        return torch.cat([y[..., :6].tanh(), y[..., 6:]], -1)


class Temporal(nn.Module):
    def __init__(self, native, mode, horizon=H):
        super().__init__()
        if mode not in ("tree", "flat"):
            raise ValueError(mode)
        self.native = native.requires_grad_(False).eval()
        self.mode, self.horizon = mode, horizon
        width = native.model.vlm_with_expert.expert_hidden_size
        template = Readout(width)
        self.heads = nn.ModuleDict({str(d): copy.deepcopy(template) for d in DEPTHS})
        self.query = nn.Parameter(torch.randn(1, 4 if mode == "tree" else 16, width) * 0.02)
        if mode == "tree":
            self.duration = K21["Head"](width)
            self.split = nn.ModuleList(K21["Head"](width) for _ in range(2))
            self.expand = nn.ModuleList(K21["Expand"](width) for _ in range(2))

    def forward_all(self, batch):
        return self.forward(batch, exit_depth=None)

    def forward(self, batch, exit_depth=16):
        if exit_depth not in (*DEPTHS, None):
            raise ValueError(exit_depth)
        with torch.no_grad():
            pad, kv = prefix(self.native, batch)
        core = self.native.model.vlm_with_expert
        return self.decode(Expert(core, pad, kv), core.lm_expert.norm, pad.size(0), exit_depth)

    def decode(self, expert, norm, batch_size, exit_depth):
        tree = self.mode == "tree"
        x = self.query.expand(batch_size, -1, -1)
        device = x.device
        addresses = torch.arange(1, 16, 4, device=device) if tree else torch.arange(16, device=device)
        self.counters = dict(prefix_layers=16, active=[], heads=[])
        h = self.horizon
        if not tree:
            iv, w = roots(x.new_zeros((batch_size, 4)), h)
            for _ in range(2):
                iv, w = children(iv, w, torch.zeros_like(iv[..., 0]), h)
        outputs = {}
        for i in range(exit_depth or 16):
            self.counters["active"].append(x.shape[1])
            x = expert.step(i, x, addresses)
            d = i + 1
            if d not in DEPTHS:
                continue
            level = DEPTHS.index(d)
            current = x[:, -(4 << level):] if tree else x
            if tree and level == 0:
                iv, w = roots(self.duration(current), h)
            if exit_depth is None or d == exit_depth:
                self.counters["heads"].append(d)
                outputs[d] = self.heads[str(d)](norm(current), iv, w)
                if exit_depth is not None:
                    return outputs[d]
            if tree and level < 2:
                iv, w = children(iv, w, self.split[level](current), h)
                child = self.expand[level](current, iv * (k21_tree.T / h))
                x = torch.cat((x, child), 1)
                addresses = torch.cat((addresses, torch.arange(0, 16, 2 - level, device=device)))
        return outputs

