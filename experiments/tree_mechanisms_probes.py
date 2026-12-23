"""Offline probes of parent-command inheritance and physical Square subgoals."""
import numpy as np
import torch
from torch import nn

import k28_geometry
from k32_operator import CLIP, N8, RMS_CAP


SO3 = k28_geometry.build(torch)
HORIZON = 20


def interpolate_pose_landmarks(grid, positions, rotations):
    if not torch.isfinite(grid).all() or (grid.diff(dim=1) <= 0).any():
        raise ValueError("The pose landmarks are not ordered")
    times = torch.arange(1, HORIZON + 1, device=positions.device, dtype=positions.dtype)
    times = times[None].expand(len(positions), -1).contiguous()
    right = torch.searchsorted(grid.contiguous(), times).clamp(1, grid.shape[1] - 1)
    left = right - 1
    rows = torch.arange(len(positions), device=positions.device)[:, None]
    left_time, right_time = grid[rows, left], grid[rows, right]
    alpha = ((times - left_time) / (right_time - left_time)).clamp(0, 1)
    return SO3["interp"](positions[rows, left], rotations[rows, left],
                         positions[rows, right], rotations[rows, right], alpha)


def limited_prefix(shift):
    """Batched K-32 limit in normalized pre-tanh units, one scale per example."""
    prefix = shift[:, :N8].float()
    if prefix.shape[1:] != (N8, 6) or not torch.isfinite(prefix).all():
        raise ValueError("Expected finite [B,8,6] edits")
    clipped = prefix.clamp(-CLIP, CLIP)
    rms = clipped.square().mean(dim=(1, 2), keepdim=True).sqrt()
    return clipped * (RMS_CAP / rms.clamp_min(RMS_CAP))


class ParentDelta(nn.Module):
    def __init__(self, widths):
        super().__init__()
        self.root = nn.Sequential(nn.Linear(widths[0], 128), nn.GELU(), nn.Linear(128, 6))
        self.child_heads = nn.ModuleList(nn.Sequential(nn.Linear(width + parent + 9, 128), nn.GELU(), nn.Linear(128, 6))
                                        for width, parent in zip(widths[1:], widths[:-1], strict=True))
        self.gates = nn.ModuleList(nn.Linear(width, 1) for width in widths[1:])

    def forward(self, batch, edit=None, *, inherit=True):
        """Return pre-tanh leaf predictions for every time and the edited mixture."""
        nodes = [batch[f"h{d}"] for d in (8, 16, 24)]
        B = nodes[0].shape[0]
        z = self.root(nodes[0])[:, None].expand(-1, HORIZON, -1, -1)
        t = (torch.arange(HORIZON, device=z.device, dtype=z.dtype) + .5) / HORIZON
        for level in range(3):
            if level:
                h, parent_h = nodes[level], nodes[level - 1].repeat_interleave(2, dim=1)
                z = z.repeat_interleave(2, dim=2)
                n = h.shape[1]
                time = t[None, :, None, None].expand(B, -1, n, -1)
                iv = batch[f"iv{(8,16,24)[level]}"][:, None].expand(-1, HORIZON, -1, -1) / HORIZON
                command = z.tanh() if inherit else torch.zeros_like(z)
                inputs = torch.cat((h[:, None].expand(-1, HORIZON, -1, -1),
                                    parent_h[:, None].expand(-1, HORIZON, -1, -1), time, iv, command), dim=-1)
                z = z + self.gates[level - 1](h).sigmoid()[:, None] * self.child_heads[level - 1](inputs)
            if edit and level == edit[0]:
                _, index, vector = edit
                mask = torch.nn.functional.one_hot(index, num_classes=z.shape[2]).to(z.dtype)
                z = z + mask[:, None, :, None] * vector[:, None, None, :]
        mixture = (z * batch["w24"][..., None]).sum(dim=2)
        return mixture, z

    def interventions(self, batch, level, index, vector, *, inherit=True):
        """Compare the same single-arm edit with refreshed or fixed child predictions."""
        base, _ = self(batch, inherit=inherit)
        changed, _ = self(batch, (level, index, vector), inherit=inherit)
        weights = batch["w24"].unflatten(-1, (4 << level, 4 >> level)).sum(-1)
        w = weights.gather(-1, index[:, None, None].expand(-1, HORIZON, 1))
        propagation = w * vector[:, None]
        recalculate = changed - base
        return recalculate, propagation

    def edited_actions(self, batch, level, index, vector, *, inherit=True):
        """Apply one conditional edit to the frozen Square preactivation and preserve the grip logit."""
        preactivation = batch["dense_y"]
        records = []
        for shift in self.interventions(batch, level, index, vector, inherit=inherit):
            # Raw interventions stay available for T/P diagnostics. Only deliver
            # the bounded first eight actions. Keep the unexecuted tail intact.
            delta = limited_prefix(shift)
            clipped = batch["dense_arm"].clone()
            clipped[:, :N8] = torch.where(delta == 0, clipped[:, :N8],
                                          (preactivation[:, :N8, :6] + delta).tanh())
            records.append(torch.cat((clipped, preactivation[..., 6:]), dim=-1))
        return tuple(records)


class PoseProbe(nn.Module):
    """Seventeen shared landmarks followed by interpolation at physical state times."""
    def __init__(self, widths):
        super().__init__()
        self.heads = nn.ModuleList(nn.Sequential(nn.Linear(width + 13, 128), nn.GELU(), nn.Linear(128, 6))
                                  for width in widths)

    def forward(self, batch, *, nested):
        p0, r0 = batch["position"][:, 0], batch["rotation"][:, 0]
        times, positions, rotations = {0: p0.new_zeros(len(p0))}, {0: p0}, {0: r0}
        for level, depth in enumerate((8, 16, 24)):
            h, iv = batch[f"h{depth}"], batch[f"iv{depth}"]
            if level:
                h = (h[:, ::2] + h[:, 1::2]) * .5
                iv = iv[:, ::2]
            proposed = iv[..., 1]
            context = torch.cat((p0, r0.flatten(1)), dim=-1)[:, None].expand(-1, h.shape[1], -1)
            residual = self.heads[level](torch.cat((h, context, proposed[..., None] / HORIZON), dim=-1))
            for j in range(h.shape[1]):
                if level == 0:
                    index, stride = 4 * (j + 1), 0
                else:
                    stride = 4 >> level
                    index = stride * (2 * j + 1)
                times[index] = proposed[:, j]
                if nested and stride:
                    lo, hi = index - stride, index + stride
                    fraction = ((times[index] - times[lo]) / (times[hi] - times[lo]).clamp_min(1e-6)).clamp(0, 1)
                    p, r = SO3["interp"](positions[lo], rotations[lo], positions[hi], rotations[hi], fraction)
                else:
                    p, r = p0, r0
                positions[index] = p + residual[:, j, :3] * .1
                rotations[index] = r @ SO3["exp_so3"](residual[:, j, 3:])
        ordered = range(17)
        grid = torch.stack([times[i] for i in ordered], dim=1).contiguous()
        p = torch.stack([positions[i] for i in ordered], dim=1)
        r = torch.stack([rotations[i] for i in ordered], dim=1)
        return interpolate_pose_landmarks(grid, p, r)


def pose_errors(prediction, batch):
    position, rotation = prediction
    distance = (position - batch["position"][:, 1:]).norm(dim=-1)
    angle = SO3["rot_err"](rotation, batch["rotation"][:, 1:]).norm(dim=-1)
    return distance, angle


def sample_batch(data, idx, device):
    return {k: torch.as_tensor(v[idx], device=device) for k, v in data.items() if k not in ("demo", "start")}


def probe_error_arrays(model, data, device, *, nested=None):
    losses = []
    with torch.no_grad():
        for start in range(0, len(data["demo"]), 64):
            batch = sample_batch(data, slice(start, start + 64), device)
            if nested is None:
                z, _ = model(batch)
                losses.append((z.tanh() - batch["actions"][..., :6]).abs().mean(-1).cpu().numpy())
            else:
                values = pose_errors(model(batch, nested=nested), batch)
                losses.append(torch.stack((1000 * values[0], torch.rad2deg(values[1])), dim=-1).cpu().numpy())
    return np.concatenate(losses)


def probe_scores(model, data, device, *, nested=None):
    errors = probe_error_arrays(model, data, device, nested=nested)
    return {name: dict(median=np.median(values, axis=(0, 1)).tolist(), p95=np.percentile(values, 95, axis=(0, 1)).tolist())
            for name, values in (("first8", errors[:, :8]), ("full", errors))}


def paired_pose_errors(nested, direct, demos, *, draws=2000):
    if nested.shape != direct.shape or len(demos) != len(nested) or nested.shape[1:] != (20, 2):
        raise ValueError("Pose probes must share the same state times and demonstrations")
    demos = np.asarray(demos)
    groups = [np.flatnonzero(demos == demo) for demo in np.unique(demos)]
    if len(groups) < 2:
        raise ValueError("Pose bootstrap needs independent held-out demonstrations")
    samples = np.random.default_rng(28).integers(len(groups), size=(draws, len(groups)))
    results = {}
    for label, horizon in (("first8", 8), ("full", 20)):
        a, b = nested[:, :horizon], direct[:, :horizon]
        delta = np.median(a, axis=(0, 1)) - np.median(b, axis=(0, 1))
        boot = []
        for sample in samples:
            idx = np.concatenate([groups[i] for i in sample])
            boot.append(np.median(a[idx], axis=(0, 1)) - np.median(b[idx], axis=(0, 1)))
        results[label] = dict(median_delta=delta.tolist(), ci95=np.percentile(boot, (2.5, 97.5), axis=0).tolist())
    return dict(contrast="nested-minus-direct", units=["mm", "degrees"], demonstrations=len(groups), draws=draws,
                grouped_unit="demonstration", results=results)


def fit_probe(train, valid, *, steps, device, seed, nested=None, pose_model=PoseProbe):
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    widths = [train[f"h{d}"].shape[-1] for d in (8, 16, 24)]
    model = (ParentDelta(widths) if nested is None else pose_model(widths)).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=3e-4)
    initial = probe_scores(model, valid, device, nested=nested)
    history = {"0": initial}
    for step in range(1, steps + 1):
        batch = sample_batch(train, rng.integers(len(train["demo"]), size=64), device)
        if nested is None:
            z, _ = model(batch)
            mask = batch["valid"].float()
            loss = ((z.tanh() - batch["actions"][..., :6]).abs().mean(-1) * mask).sum() / mask.sum()
        else:
            distance, angle = pose_errors(model(batch, nested=nested), batch)
            loss = (distance * 10 + angle).mean()
        if not torch.isfinite(loss):
            raise ValueError("Nonfinite offline probe loss")
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1., error_if_nonfinite=True)
        opt.step()
        if step in (500, steps):
            history[str(step)] = probe_scores(model, valid, device, nested=nested)
    return model, history
