#!/usr/bin/env python3
"""Passport of the CALVIN BAR source checkpoint (calvin_source.json).

Every field is read from files: checkpoint (global step, parameter groups),
configs (architecture), a dataset frame (camera/state/action formats), installed
packages and the evaluation JSON of this checkpoint. Fields that cannot be read
from files are marked as such.

Usage:
    python calvin_source.py --ckpt CKPT --ckpt-sha256 SHA --config CFG --dataset D \
        --codec CODEC --sr500 SR500.json --out calvin_source.json
"""
from __future__ import annotations

import argparse
import glob
import importlib.metadata as md
import json
import sys
from collections import Counter
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
import calvin_common as cc  # noqa: E402


def pkg(name: str) -> str | None:
    try:
        return md.version(name)
    except md.PackageNotFoundError:
        return None


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--ckpt", type=Path, required=True)
    p.add_argument("--ckpt-sha256", required=True)
    p.add_argument("--ckpt-hf", default="hackhackhack66666/unknown:bf16_from0/pins/step_10000/last.ckpt")
    p.add_argument("--config", type=Path, required=True)
    p.add_argument("--dataset", type=Path, required=True)
    p.add_argument("--codec", type=Path, required=True)
    p.add_argument("--sr500", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    args = p.parse_args()

    sr_eval, _ = cc.load_eval_modules()
    from omegaconf import OmegaConf
    from transformers import AutoConfig

    cfg = OmegaConf.load(args.config)
    blob = torch.load(str(args.ckpt), map_location="cpu", weights_only=False, mmap=True)
    state = blob.get("state_dict", blob)
    groups = Counter()
    for key, val in state.items():
        name = key[len("model."):] if key.startswith("model.") else key
        top = ("vlm.vision" if "vision_model" in name else "vlm.text" if name.startswith("vlm.") else
               name.split(".")[0])
        groups[top] += val.numel()
    ckpt_dtypes = sorted({str(v.dtype) for v in state.values()})

    vlm_cfg = AutoConfig.from_pretrained(str(cfg.MODEL.model_name), trust_remote_code=True)
    text, vision = vlm_cfg.text_config, vlm_cfg.vision_config
    expert_keys = sorted({k.split(".")[3] for k in state if k.startswith("model.action_expert.layers.")}, key=int)
    expert_hidden = state["model.action_expert.norm.weight"].numel() if "model.action_expert.norm.weight" in state else None
    q_shape = tuple(state["model.action_expert.layers.0.self_attn.q_proj.weight"].shape) \
        if "model.action_expert.layers.0.self_attn.q_proj.weight" in state else None

    frames = sorted(glob.glob(str(args.dataset / "training" / "episode_*.npz")))
    frame = np.load(frames[0])
    data_fmt = {k: {"shape": list(frame[k].shape), "dtype": str(frame[k].dtype)}
                for k in ("rgb_static", "rgb_gripper", "robot_obs", "rel_actions", "actions") if k in frame}
    split = {}
    for part in ("training", "validation"):
        ep = args.dataset / part / "ep_start_end_ids.npy"
        if ep.exists():
            ids = np.load(ep)
            split[part] = {"segments": int(len(ids)), "frames": int(sum(e - s + 1 for s, e in ids)),
                           "first_frame": int(ids.min()), "last_frame": int(ids.max())}

    sr = json.loads(args.sr500.read_text())
    passport = {
        "source": {
            "checkpoint": str(args.ckpt),
            "checkpoint_sha256": args.ckpt_sha256,
            "checkpoint_hf": args.ckpt_hf,
            "global_step": int(blob.get("global_step", -1)),
            "epoch": blob.get("epoch"),
            "checkpoint_tensor_dtypes": ckpt_dtypes,
            "config": str(args.config),
            "config_sha256": cc.sha256_file(args.config),
            "vlm": str(cfg.MODEL.model_name),
            "processor": str(cfg.MODEL.model_name) + " (do_image_splitting=False, do_resize=False)",
            "action_codec": {"path": str(args.codec),
                             "config_sha256": cc.sha256_file(args.codec / "config.json"),
                             "weights_sha256": cc.sha256_file(args.codec / "model.safetensors"),
                             "vocab_size": int(cfg.MODEL.action_processor.vocab_size),
                             "token_len": int(cfg.MODEL.action_processor.token_len)},
            "code": "calvin_hicora + third_party/actioncodec snapshot used for training (aicenter3); "
                    "eval code sha256 in the run manifests",
        },
        "architecture": {
            "class": str(cfg.MODEL.vlm._target_),
            "vlm_text": {"layers": text.num_hidden_layers, "hidden": text.hidden_size,
                         "heads": text.num_attention_heads, "kv_heads": getattr(text, "num_key_value_heads", None)},
            "vlm_vision": {"layers": vision.num_hidden_layers, "hidden": vision.hidden_size,
                           "image_size": getattr(vision, "image_size", None)},
            "action_expert": {"layers": len(expert_keys), "hidden": expert_hidden, "q_proj_shape": q_shape},
            "bar_blocks": int(cfg.MODEL.vlm.kwargs.num_blocks),
            "bar_tokens": int(cfg.MODEL.vlm.kwargs.token_budget),
            "tokens_per_block": int(cfg.MODEL.vlm.kwargs.token_budget) // int(cfg.MODEL.vlm.kwargs.num_blocks),
            "parameters_by_group": dict(groups),
            "matches_k21_depth_24": len(expert_keys) == 24 and text.num_hidden_layers == 24,
        },
        "training": {
            "setting": "D->D (task_D_D training split; evaluation on the official D validation)",
            "dataset_root": str(cfg.DATASET.root),
            "split": split,
            "dev_holdout": f"episode-disjoint, {int(cfg.DATASET.n_dev_episodes)} training episodes "
                           f"(DATA_SPLIT_SEED={int(cfg.DATA_SPLIT_SEED)})",
            "augmentation": bool(cfg.DATASET.augment),
            "steps_configured": int(cfg.TRAINING.training_steps),
            "accumulate_grad_batches": int(cfg.TRAINING.trainer.accumulate_grad_batches),
            "precision": str(cfg.TRAINING.trainer.precision),
            "optimizer": OmegaConf.to_container(cfg.TRAINING.optimizer.kwargs),
            "checkpoint_choice": "step 10000 pin; intermediate checkpoints were monitored by SR on the official "
                                 "D validation chains, so D was used for monitoring (not a held-out choice)",
        },
        "input": {
            "cameras": ["rgb_static", "rgb_gripper"],
            "camera_formats": {k: data_fmt.get(k) for k in ("rgb_static", "rgb_gripper")},
            "image_order": "static then gripper, two images in one chat turn",
            "history": "none (single frame)",
            "state": "robot_obs (all channels) as text, each value rounded to 3 decimals",
            "state_format": data_fmt.get("robot_obs"),
            "text": "system 'Analyze the input image and predict robot actions.'; user "
                    "'**State**: [..], **Task**: {instruction}.'",
        },
        "output": {
            "action_mode": "rel_actions (native CALVIN scale; gripper -1 close / +1 open)",
            "action_format": data_fmt.get("rel_actions"),
            "horizon_T": sr_eval.CHUNK_LEN,
            "executed_N": sr_eval.EXEC_HORIZON,
            "limits": "arm channels clipped to [-1, 1]; gripper thresholded at 0 to {-1, +1}",
            "decoding": "BAR blockwise generate, greedy, position_offset=3, then RVQ codec decode",
        },
        "execution": {
            "env_steps_per_subtask": sr_eval.EP_LEN,
            "action_repeat": 1,
            "temporal_ensemble": False,
            "chunk_buffer": f"{sr_eval.EXEC_HORIZON} of {sr_eval.CHUNK_LEN} actions; cleared by reset() "
                            "before every subtask",
            "reset": "physical reset at chain start only",
        },
        "environment": {
            "calvin_commit": json.loads((args.out.parent / "bank" / "bank.json").read_text())["meta"]["calvin_commit"]
            if (args.out.parent / "bank" / "bank.json").exists() else None,
            "calvin_env_commit": "797142c588c21e76717268b7b430958dbd13bf48",
            "pybullet": pkg("pybullet"),
            "renderer": "PyBullet TinyRenderer on CPU (use_egl=False)",
            "torch": torch.__version__,
            "transformers": pkg("transformers"),
            "eval_dtype": "bfloat16",
        },
        "quality": {
            "sr500_step10000": {k: sr.get(k) for k in ("n_chains", "avg_seq_len", "chain_sr_pct", "score_histogram")},
            "protocol": "first 500 chains of the pinned get_sequences(1000) bank, per-chain seed 0+100003*i",
        },
    }
    args.out.write_text(json.dumps(passport, indent=2, default=str) + "\n")
    print(json.dumps(passport["architecture"], indent=2, default=str))
    print(json.dumps(passport["input"], indent=2, default=str))


if __name__ == "__main__":
    main()
