"""PiPER inputs and outputs for the existing K-26/K-34 Action Trees."""

import numpy as np
from PIL import Image
import torch

from .data import HORIZON, MODEL_CAMERAS, MODEL_CONTRACT, PROPRIO_DIM


def images_for_model(rgb, cameras):
    if tuple(cameras) != MODEL_CAMERAS or rgb.shape != (2, 480, 640, 3) or rgb.dtype != np.uint8:
        raise ValueError(f"Expected RGB8 in the order {MODEL_CAMERAS}")
    # Preserve the complete frame and aspect ratio at the BAR image size.
    pictures = []
    for pixels in rgb:
        picture = Image.new("RGB", (224, 224))
        picture.paste(Image.fromarray(pixels).resize((224, 168), Image.Resampling.BILINEAR), (0, 28))
        pictures.append(picture)
    return pictures


def prepare_bar_observation(window, state_center, state_scale):
    state = np.asarray(window["state"], dtype=np.float32)
    center, scale = checked_affine(state_center, state_scale, PROPRIO_DIM)
    if state.shape != (PROPRIO_DIM,) or not np.isfinite(state).all():
        raise ValueError("Expected six right-arm joint positions and one measured gripper width")
    instruction = window["instruction"]
    images = images_for_model(window["images"], window["cameras"])
    normalized = [round(x, 3) for x in ((state - center) / scale).tolist()]
    prompt = [
        {"role": "system", "content": [{"type": "text", "text": "Predict robot actions."}]},
        {"role": "user", "content": [
            *({"type": "image"} for _ in images),
            {"type": "text", "text": f"State: {normalized}. Task: {instruction}."},
        ]},
    ]
    return prompt, images


def checked_affine(center, scale, width):
    center, scale = (np.asarray(x, dtype=np.float32) for x in (center, scale))
    if (center.shape != (width,) or scale.shape != (width,)
            or not np.isfinite(center).all() or not np.isfinite(scale).all() or np.any(scale <= 0)):
        raise ValueError(f"Expected {width} finite affine centers and positive scales")
    return center, scale


def check_model_contract(manifest):
    if any(manifest.get(key) != value for key, value in MODEL_CONTRACT.items()):
        raise ValueError("Checkpoint is not a right-arm 7D model")
    checked_affine(manifest["state_center"], manifest["state_scale"], PROPRIO_DIM)


def migrate_state_projection(weight, bias, old_center, old_scale, state_center, state_scale):
    """Transfer the old normalized right-hand affine map to the new coordinates."""
    source_indices = MODEL_CONTRACT["state_source_indices"]
    old_center, old_scale = checked_affine(old_center, old_scale, PROPRIO_DIM * 2)
    center, scale = checked_affine(state_center, state_scale, PROPRIO_DIM)
    if (weight.ndim != 2 or weight.shape[1] != 2 * PROPRIO_DIM or bias.shape != weight.shape[:1]
            or not weight.is_floating_point() or not bias.is_floating_point()
            or not torch.isfinite(weight).all() or not torch.isfinite(bias).all()):
        raise ValueError("Malformed legacy state projection")
    right_weight = weight[:, source_indices].double()
    old_center = torch.as_tensor(old_center[source_indices], device=weight.device, dtype=torch.float64)
    old_scale = torch.as_tensor(old_scale[source_indices], device=weight.device, dtype=torch.float64)
    center = torch.as_tensor(center, device=weight.device, dtype=torch.float64)
    scale = torch.as_tensor(scale, device=weight.device, dtype=torch.float64)
    # The dropped columns contributed zero at the archived normalization
    # center. This is an initialization convention, with no left input.
    mapped_weight = right_weight * (scale / old_scale)
    mapped_bias = bias.double() + right_weight @ ((center - old_center) / old_scale)
    return mapped_weight.to(weight.dtype), mapped_bias.to(bias.dtype)


def make_tree(bar, state_center, state_scale, *, seed, joint=False, train_text_lora=True, checkpoint=True,
              parent_state=None):
    """Use a new state projection while retaining the trained decoder's original backbone."""
    import k26_model
    import k34_model

    center, scale = checked_affine(state_center, state_scale, PROPRIO_DIM)
    builder = k34_model.build(torch) if joint else k26_model.build(torch)
    one = np.ones(6, dtype=np.float32)
    model = builder["make"]("parents_attn24", bar, -one, one, seed=seed,
                            lora=train_text_lora, checkpoint=checkpoint)
    model.state_indices = MODEL_CONTRACT["state_indices"].copy()
    model.state_mean = torch.as_tensor(center, device=model.state_mean.device)
    model.state_std = torch.as_tensor(scale, device=model.state_std.device)
    old = model.state_proj
    model.state_proj = torch.nn.Linear(PROPRIO_DIM, old.out_features, device=old.weight.device,
                                       dtype=old.weight.dtype)
    rng = torch.Generator().manual_seed(seed * 100003 + 21)
    with torch.no_grad():
        model.state_proj.weight.copy_(torch.randn(old.out_features, PROPRIO_DIM, generator=rng) * 0.02)
        model.state_proj.bias.zero_()
    if parent_state is not None:
        model.load_state_dict(parent_state, strict=True)
    if joint:
        model.attach_exits()
    return model


def tree_loss(output, measured_target, valid, grip_intent, joint_center, joint_scale):
    """Supervise intent only from explicit labels: +1 open, -1 close, 0 unknown."""
    import k21_model

    if (measured_target.ndim != 3 or measured_target.shape[1:] != (HORIZON, 7)
            or valid.shape != measured_target.shape[:2] or valid.dtype != torch.bool
            or not valid.any(dim=1).all() or grip_intent.shape != valid.shape
            or not ((grip_intent == -1) | (grip_intent == 0) | (grip_intent == 1)).all()):
        raise ValueError("Expected masked H20 targets and independent {-1,0,1} gripper labels")
    center, scale = checked_affine(joint_center, joint_scale, 6)
    center = torch.as_tensor(center, device=measured_target.device)
    scale = torch.as_tensor(scale, device=measured_target.device)
    target = torch.cat(((measured_target[..., :6] - center) / scale, grip_intent[..., None]), -1)
    return k21_model.loss_fn(torch, output, target, valid=valid)


def decode_tree(output, joint_center, joint_scale):
    """Return absolute right-arm radians and open probabilities for offline evaluation."""
    center, scale = checked_affine(joint_center, joint_scale, 6)
    arm, grip = output["arm"], output["grip_logit"]
    if (arm.ndim != 3 or arm.shape[1:] != (HORIZON, 6)
            or grip.shape != arm.shape[:2] or not torch.isfinite(arm).all()
            or not torch.isfinite(grip).all()):
        raise ValueError("Expected a finite H20 right-arm plan")
    return dict(joints_rad=arm.float() * torch.as_tensor(scale, device=arm.device)
                + torch.as_tensor(center, device=arm.device), gripper_open_probability=grip.float().sigmoid())
