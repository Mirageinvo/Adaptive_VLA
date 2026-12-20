"""Penalties on the fraction of a parent's duration assigned to its left child."""
import torch


def ratios(output):
    return tuple((output[cut].float() - output[level][..., 0].float()) /
                 (output[level][..., 1].float() - output[level][..., 0].float())
                 for level, cut in (("root", "split1"), ("mid", "split2")))


def penalty_level(ratio, mode, margin, std_min):
    ratio = ratio.float()
    if mode == "asymmetry":
        distance = (ratio - .5).abs() / margin
    elif mode == "adaptive":
        if ratio.shape[0] < 2:
            raise ValueError("Adaptive split regularization requires multiple observations")
        centered = ratio - ratio.mean(0, keepdim=True)
        distance = (centered.square().mean(0) + 1e-8).sqrt() / std_min
    else:
        raise ValueError(mode)
    return (1 - distance).relu().square().mean(), (distance < 1).float().mean()


def penalty(levels, mode, margin=.05, std_min=.02):
    values = [penalty_level(r, mode, margin, std_min) for r in levels]
    return torch.stack([value for value, _ in values]).mean(), torch.stack([active for _, active in values])


def detached_gradient(levels, mode, margin=.05, std_min=.02):
    variables = tuple(level.detach().requires_grad_(True) for level in levels)
    value, active = penalty(variables, mode, margin, std_min)
    return value.detach(), active.detach(), torch.autograd.grad(value, variables)


def vjp(levels, gradients):
    return sum(((r - r.detach()) * g).sum() for r, g in zip(levels, gradients, strict=True))


def describe(levels):
    return [dict(mean=r.mean(0).tolist(), std=r.std(0, unbiased=False).tolist(),
                 mean_abs_from_half=(r - .5).abs().mean(0).tolist(),
                 near_half=((r - .5).abs() < .05).float().mean(0).tolist(),
                 near_limit=((r <= .26) | (r >= .74)).float().mean(0).tolist())
            for r in levels]
