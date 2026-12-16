"""The native LeRobot input/output path and deterministic chunk execution."""
from collections import deque

import numpy as np
import torch

from smolvla_prepare import H, R, SUITE, digest

IMAGES = ("observation.images.image", "observation.images.image2")
CAMERAS = ("observation.images.camera1", "observation.images.camera2")


def prepare_observation(raw, instruction):
    from lerobot.envs.utils import preprocess_observation
    from lerobot.processor.env_processor import LiberoProcessorStep

    def batched(x):
        if isinstance(x, dict):
            return {k: batched(v) for k, v in x.items()}
        return np.asarray(x)[None]

    obs = LiberoProcessorStep().observation(preprocess_observation(batched(raw)))
    obs["task"] = [instruction]
    return obs


def load(root, device, steps=10):
    from lerobot.configs.policies import PreTrainedConfig
    from lerobot.policies.smolvla.modeling_smolvla import SmolVLAPolicy
    from lerobot.policies.smolvla import processor_smolvla  # noqa: F401 (register processor)
    from lerobot.policies.factory import make_pre_post_processors
    path = str((root / "policy").resolve())
    vlm = str((root / "vlm").resolve())
    cfg = PreTrainedConfig.from_pretrained(path, local_files_only=True)
    if ((cfg.chunk_size, cfg.n_action_steps, cfg.num_steps, cfg.max_action_dim) != (H, R, 10, 32)
            or tuple(cfg.image_features) != CAMERAS or tuple(cfg.action_feature.shape) != (7,)
            or tuple(cfg.input_features["observation.state"].shape) != (8,)
            or tuple(cfg.resize_imgs_with_padding) != (512, 512) or cfg.adapt_to_pi_aloha
            or not cfg.use_cache or cfg.rtc_config is not None or steps not in (1, 2, 5, 10)):
        raise ValueError("Unexpected SmolVLA checkpoint contract")
    cfg.device, cfg.pretrained_path, cfg.vlm_model_name, cfg.num_steps = device, path, vlm, steps
    policy = SmolVLAPolicy.from_pretrained(path, config=cfg, strict=True, local_files_only=True)
    policy.float().eval()
    core = policy.model.vlm_with_expert
    if (len(core.lm_expert.layers) != 16 or len(core.get_vlm_model().text_model.layers) != 16
            or core.attention_mode != "cross_attn" or core.self_attn_every_n_layers != 2):
        raise ValueError("Expected 16 alternating expert layers")
    pre, post = make_pre_post_processors(
        cfg, pretrained_path=path,
        preprocessor_overrides={"device_processor": {"device": device},
                                "tokenizer_processor": {"tokenizer_name": vlm}})
    return policy, pre, post


def noise_seed(start, index, seed=101):
    return int(digest([SUITE, start["task_id"], start["init_id"], seed, index])[:15], 16)


class Policy:
    def __init__(self, native, pre, post, direct=None, depth=16):
        self.native, self.pre, self.post = native, pre, post
        self.direct, self.depth = direct, depth
        self.device = next(native.parameters()).device
        self.reset({})

    def reset(self, start):
        self.native.reset()
        self.queue = deque()
        self.start = start
        self.calls = 0
        self.last = None

    def noise(self, index):
        key = noise_seed(self.start, index)
        return torch.randn((1, H, 32), device=self.device,
                           generator=torch.Generator(device=self.device).manual_seed(key))

    @torch.inference_mode()
    def plan(self, raw):
        batch = self.pre(prepare_observation(raw, self.start["language"]))
        if self.direct is None:
            chunk = self.native.predict_action_chunk(batch, noise=self.noise(self.calls))
            actions = self.post(chunk)[0]
        else:
            output = self.direct(batch, exit_depth=self.depth)
            grip = torch.where(output[..., 6:] > 0, 1., -1.)
            actions = torch.cat((output[..., :6], grip), -1)[0].cpu()
        if actions.shape != (H, 7) or not torch.isfinite(actions).all():
            raise ValueError("Invalid plan")
        self.calls += 1
        self.last = actions.float().clamp(-1, 1).numpy()
        return self.last

    def act(self, raw):
        if not self.queue:
            self.queue.extend(self.plan(raw)[:R])
        return self.queue.popleft().copy()


@torch.inference_mode()
def parity(policy, raw, start):
    policy.reset(start)
    observed = prepare_observation(raw, start["language"])
    batch = policy.pre(observed)
    images, masks = policy.native.prepare_images(batch)
    if len(images) != 2 or any(x.shape != (1, 3, 512, 512) for x in images) or not all(m.all() for m in masks):
        raise ValueError("Unexpected camera contract")
    for i, camera in enumerate(CAMERAS):
        expected = torch.from_numpy(raw["pixels"][("image", "image2")[i]]).permute(2, 0, 1).flip(1, 2)
        torch.testing.assert_close(batch[camera][0].cpu(), expected.float() / 255)
    state = observed["observation.state"]
    if state.shape != (1, 8) or not torch.isfinite(state).all():
        raise ValueError("Unexpected proprioception")
    signs = torch.zeros(1, 2, 7)
    signs[..., 6] = torch.tensor([-1., 1.])
    normalized = policy.pre({**observed, "action": signs})["action"]
    torch.testing.assert_close(policy.post(normalized), signs)
    native = policy.native
    oracle = []
    for i in range(R + 1):
        action = native.select_action(dict(batch), noise=policy.noise(i // R))
        oracle.append(policy.post(action)[0].clamp(-1, 1).cpu())
    policy.reset(start)
    commands = np.stack([policy.act(raw) for _ in oracle])
    np.testing.assert_allclose(commands, torch.stack(oracle).numpy(), rtol=1e-5, atol=1e-6)
    if policy.calls != 2 or len(policy.queue) != R - 1:
        raise RuntimeError("Wrong replanning cadence")
    policy.reset(start)
    if policy.queue or policy.calls:
        raise RuntimeError("Queue survived reset")
    from lerobot.utils.constants import OBS_LANGUAGE_TOKENS, OBS_LANGUAGE_ATTENTION_MASK
    return dict(actions=commands.tolist(), plans=2, state=state.tolist(), normalized=batch["observation.state"].tolist(),
                tokens=batch[OBS_LANGUAGE_TOKENS].tolist(),
                attention_mask=batch[OBS_LANGUAGE_ATTENTION_MASK].tolist())
