#!/usr/bin/env python3
"""Robomimic BAR: episode splits, offline labels and real-batch CUDA fitcheck."""

import argparse
import hashlib
import json
from pathlib import Path
import sys

import numpy as np

from robomimic_actions import (
    CONTRACT, DEFAULT_ACTION_SPEC, DIM, EXECUTE, HORIZON, codec_actions, padded_action_windows, simulator_actions,
)
from robomimic_can_replay import (
    PROPRIO, REPLAY_REPORT, read_masks, require_passed_replay, sha256, write_json,
)


from robomimic_tasks import TASKS, camera_keys, proprio_keys


CODEC = Path(__file__).resolve().parents[1] / "third_party/actioncodec"
INSTRUCTIONS = {name: spec.instruction for name, spec in TASKS.items()}
TOKENS, VOCAB, BLOCKS = DEFAULT_ACTION_SPEC.tokens, DEFAULT_ACTION_SPEC.vocab, DEFAULT_ACTION_SPEC.blocks
POSITION_OFFSET = 0
DEFAULT_ORIENTATION_ENCODING = "scipy_rotvec"
ORIENTATION_ENCODINGS = (DEFAULT_ORIENTATION_ENCODING, "robosuite_axisangle")
DEFAULT_STATE_PROMPT_FORMAT = "legacy_float32"
STATE_PROMPT_FORMATS = (DEFAULT_STATE_PROMPT_FORMAT, "decimal3")
REPORTS = Path("reports/robomimic/can_ph_v15/bar_fitcheck")


class Windows:
    """Split whole episodes before constructing windows. Read images on demand."""

    def __init__(self, sources, seed, *, orientation_encoding=DEFAULT_ORIENTATION_ENCODING,
                 state_prompt_format=DEFAULT_STATE_PROMPT_FORMAT, spec=DEFAULT_ACTION_SPEC, window_horizon=None,
                 include_tail_windows=False):
        import h5py

        if any(TASKS[task].action_dim != spec.action_dim for task in sources):
            raise ValueError("BAR window sources must match the action codec width")
        self.sources = sources
        self.orientation_encoding = orientation_encoding
        self.state_prompt_format = state_prompt_format
        self.spec = spec
        self.window_horizon = spec.horizon if window_horizon is None else window_horizon
        if self.window_horizon not in (spec.horizon, HORIZON) or self.window_horizon < spec.horizon:
            raise ValueError("Invalid observation window horizon")
        self.splits = {name: [] for name in ("train", "valid")}
        self.digests, self.episode_splits = {}, {}
        train_states = []
        for task, path in sources.items():
            observation_keys = (*proprio_keys(task), *camera_keys(task))
            self.digests[task] = sha256(path)
            with h5py.File(path, "r") as f:
                demos = sorted(f["data"], key=lambda name: int(name.rsplit("_", maxsplit=1)[1]))
                split, origin = read_masks(f, demos, seed)
                self.episode_splits[task] = dict(origin=origin, **split)
                for name, episodes in split.items():
                    for demo in episodes:
                        ep = f["data"][demo]
                        n = len(ep["actions"])
                        for key in observation_keys:
                            if len(ep[f"obs/{key}"]) != n:
                                raise ValueError(f"{task}/{demo}: observations and actions are unaligned")
                        count = n if include_tail_windows and name == "train" else max(0, n - self.window_horizon + 1)
                        self.splits[name].extend((task, demo, t) for t in range(count))
                        if name == "train":
                            train_states.append(observation_state(task, ep["obs"], self.orientation_encoding,
                                                                  index=slice(None)))
        if len(set(self.digests.values())) != len(self.digests) or not all(self.splits.values()):
            raise ValueError("BAR needs distinct datasets with complete train and validation windows")
        low, high = np.percentile(np.concatenate(train_states), (1, 99), axis=0)
        self.center = ((low + high) / 2).astype(np.float32)
        self.scale = np.maximum((high - low) / 2, 1e-5).astype(np.float32)

    def batch(self, keys, *, include_state=False, include_valid=False):
        import h5py
        from PIL import Image

        actions, prompts, images, states = [], [], [], []
        valid = []
        for task, demo, t in keys:
            with h5py.File(self.sources[task], "r") as f:
                ep = f["data"][demo]
                state = observation_state(task, ep["obs"], self.orientation_encoding, index=t)
                prompts.append(bar_prompt(task, state, self.center, self.scale,
                                          state_prompt_format=self.state_prompt_format))
                if include_state:
                    states.append(state)
                images.append([Image.fromarray(ep[f"obs/{key}"][t]) for key in camera_keys(task)])
                window, mask = bar_action_window(ep["actions"], t, self.spec.horizon, dimension=self.spec.action_dim)
                actions.append(window)
                if include_valid:
                    valid.append(mask)
        batch = np.stack(actions), prompts, images
        if include_state:
            batch += (np.stack(states),)
        if include_valid:
            batch += (np.stack(valid),)
        return batch


def bar_action_window(actions, start, horizon, *, dimension=DIM):
    values = actions[start:start + horizon]
    if len(values) == horizon:
        return codec_actions(values, dimension=dimension), np.ones(horizon, dtype=bool)
    windows, valid = padded_action_windows(values, horizon, stride=horizon, dimension=dimension)
    return windows[0], valid[0]


def proprioception(pos, quat, fingers, *, orientation_encoding=DEFAULT_ORIENTATION_ENCODING):
    pos, quat, fingers = map(np.asarray, (pos, quat, fingers))
    if pos.shape[-1:] != (3,) or quat.shape[-1:] != (4,) or fingers.shape[-1:] != (2,):
        raise ValueError("Expected xyz, xyzw quaternion and two gripper positions")
    if orientation_encoding == DEFAULT_ORIENTATION_ENCODING:
        from scipy.spatial.transform import Rotation

        rotvec = Rotation.from_quat(quat.reshape(-1, 4)).as_rotvec()
    elif orientation_encoding == "robosuite_axisangle":
        from robosuite.utils.transform_utils import quat2axisangle

        # quat2axisangle may clamp w in place. Preserve the recorded quaternion.
        rotvec = np.stack([quat2axisangle(q) for q in quat.reshape(-1, 4).copy()])
    else:
        raise ValueError(f"Unknown orientation encoding: {orientation_encoding}")
    return np.concatenate((pos, rotvec.reshape(pos.shape), fingers), axis=-1).astype(np.float32)


def observation_state(task, obs, orientation_encoding, *, index=None):
    keys = proprio_keys(task)
    values = [obs[key] if index is None else obs[key][index] for key in keys]
    arms = [proprioception(*values[i:i + len(PROPRIO)], orientation_encoding=orientation_encoding)
            for i in range(0, len(values), len(PROPRIO))]
    return arms[0] if len(arms) == 1 else np.concatenate(arms, axis=-1)


def bar_prompt(task, state, center, scale, *, state_prompt_format=DEFAULT_STATE_PROMPT_FORMAT):
    state = np.round(np.clip((state - center) / scale, -1, 1), 3).tolist()
    if state_prompt_format == "decimal3":
        # Converting float32 to Python float exposes the binary rounding tail.
        state = [round(value, 3) for value in state]
    elif state_prompt_format != DEFAULT_STATE_PROMPT_FORMAT:
        raise ValueError(f"Unknown state prompt format: {state_prompt_format}")
    return [
        {"role": "system", "content": [{"type": "text", "text": "Predict robot actions."}]},
        {"role": "user", "content": [*({"type": "image"} for _ in TASKS[task].cameras),
                                     {"type": "text", "text": f"State: {state}. Task: {INSTRUCTIONS[task]}."}]},
    ]


def bar_inputs(processor, prompts, images, device, dtype):
    texts = processor.apply_chat_template(prompts, add_generation_prompt=True, tokenize=False)
    batch = processor(text=texts, images=images, return_tensors="pt", padding=True, padding_side="left")
    return {key: value.to(device=device, dtype=dtype if value.is_floating_point() else value.dtype)
            for key, value in batch.items() if key in ("input_ids", "attention_mask", "pixel_values", "pixel_attention_mask")}


def bar_processor(path):
    from transformers import AutoProcessor

    processor = AutoProcessor.from_pretrained(str(path))
    processor.image_processor.do_image_splitting = False
    processor.image_processor.do_resize = False
    return processor


def bar_model(path, device, dtype, backend, *, action_hidden_size=None, train_vision_projector=False,
              spec=DEFAULT_ACTION_SPEC):
    import torch
    from peft import LoraConfig, get_peft_model
    from smolvla.bar import SmolVLABlockwiseAR

    model = SmolVLABlockwiseAR.from_pretrained(str(path), torch_dtype=dtype, _attn_implementation=backend,
                                               token_budget=spec.tokens, num_blocks=spec.blocks, action_vocab_size=spec.vocab,
                                               action_hidden_size=action_hidden_size)
    model.vlm.requires_grad_(False)
    model.vlm.text_model = get_peft_model(model.vlm.text_model, LoraConfig(
        r=16, lora_alpha=32, target_modules=["q_proj", "k_proj", "v_proj", "o_proj"]))
    if train_vision_projector:
        model.vlm.connector.requires_grad_(True)
    model.action_expert.requires_grad_(True)
    model.action_token_embedding.requires_grad_(True)
    model.action_lm_head.requires_grad_(True)
    model.bos_embedding.requires_grad_(True)
    model.to(device).train()
    for p in model.parameters():
        if p.requires_grad and p.dtype != torch.float32:
            p.data = p.data.float()
    model.vlm.vision_model.eval()
    return model


def task_dataset(value):
    task, sep, filename = value.partition("=")
    if not sep or task not in INSTRUCTIONS or not filename:
        raise argparse.ArgumentTypeError("Use TASK=/path/to/observations.hdf5")
    return task, Path(filename)


def snapshot(name, revision):
    from huggingface_hub import snapshot_download

    local = Path(name)
    path = local.resolve() if local.is_dir() else Path(snapshot_download(name, revision=revision))
    return path, dict(source=name, snapshot=str(path), config_sha256=sha256(path / "config.json"))


def snapshot_file_hashes(path):
    """Bind the model, processor and tokenizer files loaded from a local snapshot."""
    return {file.relative_to(path).as_posix(): sha256(file)
            for file in sorted(path.rglob("*")) if file.is_file()}


def checked_tokens(values, batch_size, spec=DEFAULT_ACTION_SPEC):
    labels = np.asarray(values)
    if (labels.shape != (batch_size, spec.tokens) or labels.dtype.kind not in "iu"
            or np.any((labels < 0) | (labels >= spec.vocab))):
        raise ValueError(f"Expected {batch_size} rows of {spec.tokens} action tokens in [0,{spec.vocab})")
    return labels.astype(np.int64, copy=False)


def label_cache(path, actions, labels, keys, contract):
    meta = dict(contract, windows=keys,
                actions_sha256=hashlib.sha256(np.ascontiguousarray(actions).tobytes()).hexdigest())
    meta = json.dumps(meta, sort_keys=True)
    if not path.exists():
        path.parent.mkdir(parents=True, exist_ok=True)
        tmp = path.with_suffix(".npz.tmp")
        with tmp.open("wb") as f:
            np.savez_compressed(f, metadata=np.array(meta), labels=labels)
        tmp.replace(path)
    with np.load(path, allow_pickle=False) as z:
        cached = checked_tokens(z["labels"], len(actions))
        if str(z["metadata"]) != meta or not np.array_equal(cached, labels):
            raise ValueError(f"{path}: cached labels do not match online encoding of the same windows")
    return cached


def decode_unclipped_actions(codec, labels, embodiment, spec=DEFAULT_ACTION_SPEC):
    actions, mask = codec.decode(labels.tolist(), embodiment_ids=embodiment)
    actions, mask = np.asarray(actions), np.asarray(mask)
    if (actions.ndim != 3 or actions.shape[0] != len(labels)
            or actions.shape[1] < spec.horizon or actions.shape[2] < spec.action_dim
            or mask.ndim != 2 or mask.shape[0] != len(labels) or mask.shape[1] < spec.horizon
            or not np.all(mask[:, :spec.horizon])):
        raise ValueError(f"Codec returned invalid actions {actions.shape} or mask {mask.shape}")
    return actions[:, :spec.horizon, :spec.action_dim]


def decoded_actions(codec, labels, embodiment, spec=DEFAULT_ACTION_SPEC):
    return simulator_actions(decode_unclipped_actions(codec, labels, embodiment, spec), dimension=spec.action_dim)


def runtime(args, torch):
    if not torch.cuda.is_available():
        raise SystemExit(f"{sys.executable}: CUDA unavailable (torch {torch.__version__}, "
                         f"wheel CUDA {torch.version.cuda})")
    device = torch.device(args.device)
    torch.cuda.set_device(device)
    cap = torch.cuda.get_device_capability(device)
    profile = args.profile if args.profile != "auto" else ("a100" if cap[0] >= 8 else "v100")
    if profile == "a100" and (cap[0] < 8 or not torch.cuda.is_bf16_supported()):
        raise SystemExit("BF16 / FlashAttention-2 requires a supported GPU. Use --profile v100")
    dtype = torch.bfloat16 if profile == "a100" else torch.float16
    backend = "flash_attention_2" if profile == "a100" else "eager"
    return device, dtype, backend


def fitcheck(args):
    sources = dict(args.dataset)
    if len(sources) != len(args.dataset):
        raise SystemExit("Each task must be supplied once")
    can_replay = require_passed_replay(args.can_replay_report, sources["can"]) if "can" in sources else None

    import torch
    import torch.nn.functional as F
    from transformers.utils import is_flash_attn_2_available

    sys.path.insert(0, str(CODEC))
    from actioncodec import ActionCodec

    device, dtype, backend = runtime(args, torch)
    if backend == "flash_attention_2" and not is_flash_attn_2_available():
        raise SystemExit("Install FlashAttention-2 using setup_robomimic_bar.sh --flash before this profile")
    torch.manual_seed(args.seed)
    windows = Windows(sources, args.seed)
    if can_replay is not None and windows.digests["can"] != can_replay["mini_sha256"]:
        raise SystemExit("The Can dataset changed while preparing the fitcheck")
    if len(windows.splits["train"]) < args.batch_size:
        raise SystemExit("Not enough train windows for the requested batch")
    rng = np.random.default_rng(args.seed)
    keys = [windows.splits["train"][i] for i in rng.choice(len(windows.splits["train"]), args.batch_size,
                                                          replace=False)]
    actions, prompts, images = windows.batch(keys)
    codec_path, codec_info = snapshot(args.codec, args.codec_revision)
    codec = ActionCodec.from_pretrained(str(codec_path)).to(device=device, dtype=torch.float32).eval()
    online = checked_tokens(codec.encode(actions, embodiment_ids=args.embodiment), len(keys))
    contract = dict(action_contract=CONTRACT, horizon=HORIZON, execute=EXECUTE,
                    data=windows.digests, codec=codec_info, embodiment=args.embodiment)
    cached = label_cache(args.out / "labels.npz", actions, online, keys, contract)
    labels = torch.as_tensor(cached if args.labels == "offline" else online, device=device)
    error = decoded_actions(codec, online, args.embodiment) - actions
    print(f"Online/offline labels match exactly for {len(keys)} windows", flush=True)

    vlm_path, vlm_info = snapshot(args.vlm, args.vlm_revision)
    processor = bar_processor(vlm_path)
    inputs = bar_inputs(processor, prompts, images, device, dtype)
    model = bar_model(vlm_path, device, dtype, backend)
    params = [p for p in model.parameters() if p.requires_grad]
    optimizer = torch.optim.AdamW(params, lr=args.lr)
    scaler = torch.amp.GradScaler("cuda", init_scale=256, enabled=(dtype == torch.float16))
    losses = []
    torch.cuda.reset_peak_memory_stats(device)
    for step in range(args.steps):
        optimizer.zero_grad(set_to_none=True)
        with torch.autocast("cuda", dtype=dtype):
            out = model(**inputs, labels=labels, return_dict=True, random_position_offset=False)
        if out.logits.shape != (len(keys), TOKENS, VOCAB) or not torch.isfinite(out.loss):
            raise RuntimeError("BAR logits have an unexpected shape or nonfinite loss")
        scaler.scale(out.loss).backward()
        scaler.unscale_(optimizer)
        norm = torch.nn.utils.clip_grad_norm_(params, 1.0, error_if_nonfinite=True)
        if not norm:
            raise RuntimeError("BAR fitcheck received zero trainable gradients")
        scaler.step(optimizer)
        scaler.update()
        with torch.no_grad():
            token_loss = F.cross_entropy(out.logits.float().flatten(0, 1), labels.flatten(),
                                         reduction="none").view(len(keys), BLOCKS, -1)
        losses.append(dict(step=step + 1, loss=float(out.loss.detach()), grad_norm=float(norm),
                           block_ce=token_loss.mean(dim=(0, 2)).tolist()))
        print(f"fit {step + 1}/{args.steps}: CE={losses[-1]['loss']:.5f}, grad={float(norm):.5f}", flush=True)
    model.eval()
    with torch.no_grad(), torch.autocast("cuda", dtype=dtype):
        generated = model.generate(**inputs, position_offset=POSITION_OFFSET, do_sample=False, check_finite_logits=True)
    generated = checked_tokens(generated.cpu().numpy(), len(keys))
    predicted = decoded_actions(codec, generated, args.embodiment)
    report = dict(passed=True, **contract, can_replay=can_replay, vlm=vlm_info, gpu=torch.cuda.get_device_name(device),
                  gpu_capability=list(torch.cuda.get_device_capability(device)), torch=torch.__version__,
                  precision=str(dtype), requested_backend=backend,
                  position_offset=POSITION_OFFSET,
                  vision_backend=model.vlm.vision_model.config._attn_implementation,
                  action_expert_backend=model.action_expert.config._attn_implementation,
                  joint_attention="explicit_matmul_softmax_with_block_mask",
                  peak_allocated_gib=torch.cuda.max_memory_allocated(device) / 2**30,
                  windows=keys, episode_splits=windows.episode_splits,
                  split_window_counts={k: len(v) for k, v in windows.splits.items()},
                  state_center=windows.center.tolist(), state_scale=windows.scale.tolist(),
                  label_mode=args.labels, online_offline_labels_equal=True, steps=losses,
                  reconstruction_rmse_8=float(np.sqrt(np.square(error[:, :EXECUTE]).mean())),
                  reconstruction_rmse_20=float(np.sqrt(np.square(error).mean())),
                  generated_tokens=generated.tolist(), generated_action_shape=list(predicted.shape))
    write_json(args.out / "fitcheck.json", report)
    print(f"{args.out / 'fitcheck.json'}: {TOKENS} generated tokens per window")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", type=task_dataset, action="append", required=True)
    parser.add_argument("--can-replay-report", type=Path, default=REPLAY_REPORT)
    parser.add_argument("--out", type=Path, default=REPORTS)
    parser.add_argument("--vlm", default="HuggingFaceTB/SmolVLM2-2.2B-Instruct")
    parser.add_argument("--vlm-revision")
    parser.add_argument("--codec", default="ZibinDong/ActionCodec-Base-RVQft")
    parser.add_argument("--codec-revision")
    parser.add_argument("--embodiment", type=int, default=0)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--profile", choices=("auto", "a100", "v100"), default="auto")
    parser.add_argument("--batch-size", type=int, default=1)
    parser.add_argument("--steps", type=int, default=4)
    parser.add_argument("--lr", type=float, default=1e-4)
    parser.add_argument("--labels", choices=("online", "offline"), default="offline")
    parser.add_argument("--seed", type=int, default=101)
    args = parser.parse_args()
    if not args.device.startswith("cuda:") or args.steps < 1 or args.batch_size < 1 or args.lr <= 0:
        parser.error("A CUDA device, positive step count, batch size and learning rate are required")
    fitcheck(args)


if __name__ == "__main__":
    main()
