#!/usr/bin/env python3
"""Probe s0@17k before a fresh fit.

32 training windows, generator seed 0. Teacher-forced token accuracy, plus
clipped generate MAE on the same windows as hulc_reduced_sr_eval (clip to
[-1, 1], gripper to ±1). Zero-predictor MAE is mean(|gt|) on these windows.

Exit 0: step 0 may start.
Exit 2: token accuracy below 0.5. This checkpoint logged ~0.99, so the probe
        itself is broken.
Exit 3: token accuracy at least 0.9 and clipped MAE is not better than zero.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import torch


def _paths() -> tuple[Path, Path]:
    hicora = Path(__file__).resolve().parents[1]
    actioncodec = hicora.parent / "third_party" / "actioncodec"
    return hicora, actioncodec


def main() -> int:
    import argparse

    parser = argparse.ArgumentParser()
    parser.add_argument("--ckpt", required=True)
    parser.add_argument(
        "--config",
        default="config/train/bar_calvin_production_s0_h100_1gpu.yaml",
    )
    parser.add_argument(
        "--dataset",
        default="/datasets/labuser/calvin_full/task_D_D",
    )
    parser.add_argument("--n-windows", type=int, default=32)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--dtype", default="float16", choices=("float16", "bfloat16", "float32"))
    parser.add_argument("--out", required=True)
    args = parser.parse_args()

    hicora, actioncodec = _paths()
    sys.path.insert(0, str(actioncodec))
    sys.path.insert(0, str(hicora / "scripts"))

    from hulc_reduced_sr_eval import _discretize_gripper, _load_bar_from_lightning
    from utils import CalvinDToDDataset, VLDataCollator

    dtype = {"float16": torch.float16, "bfloat16": torch.bfloat16, "float32": torch.float32}[
        args.dtype
    ]
    device = torch.device(args.device)
    cfg_path = Path(args.config)
    if not cfg_path.is_file():
        cfg_path = actioncodec / args.config

    dataset = CalvinDToDDataset(
        args.dataset,
        action_vocab_size=2048,
        action_token_len=48,
        chunk_length=30,
        augment=False,
    )
    rng = np.random.default_rng(int(args.seed))
    picked = np.sort(rng.choice(len(dataset), size=int(args.n_windows), replace=False))
    window_ids = [int(i) for i in picked]
    frame_ids = [int(dataset.samples[i][0]) for i in window_ids]

    model, processor, ckpt_step = _load_bar_from_lightning(
        cfg_path=cfg_path,
        ckpt_path=Path(args.ckpt),
        device=device,
        dtype=dtype,
        vla_processor_cls=__import__(
            "utils.vla_tokenizer", fromlist=["VisionLanguageActionProcessor"]
        ).VisionLanguageActionProcessor,
    )
    collator = VLDataCollator(processor)
    accs: list[float] = []
    pred_err: list[float] = []
    zero_err: list[float] = []

    for wid in window_ids:
        feature = dataset.get_window(wid, augment=False)
        batch = collator([feature])
        action = torch.stack(batch.pop("action")).to(device=device, dtype=torch.float32)
        processed = {
            k: v.to(device) if torch.is_tensor(v) else v for k, v in batch.items()
        }
        for key, value in list(processed.items()):
            if torch.is_tensor(value) and value.is_floating_point():
                processed[key] = value.to(dtype=dtype)
        processor.action_processor.to(device, torch.float32)
        action_tokens = torch.tensor(
            processor.action_processor.encode(action),
            device=device,
            dtype=torch.long,
        )
        with torch.inference_mode():
            outputs = model(
                **processed,
                return_dict=True,
                labels=action_tokens,
                random_position_offset=False,
            )
            tokens = model.generate(**processed, return_dict=True, position_offset=3)
        accs.append(float((outputs.logits.argmax(dim=-1) == action_tokens).float().mean()))
        decoded = processor.action_processor.decode(tokens.tolist())[0]
        chunk = np.asarray(decoded, dtype=np.float32)
        if chunk.ndim == 3 and chunk.shape[0] == 1:
            chunk = chunk[0]
        if chunk.ndim != 2 or chunk.shape[-1] != 7:
            raise RuntimeError(f"decoded action shape {chunk.shape}, expected (T, 7)")
        chunk = _discretize_gripper(chunk[: action.shape[1]])
        gt = action[0, : chunk.shape[0]].detach().float().cpu().numpy()
        pred_err.append(float(np.abs(chunk - gt).mean()))
        zero_err.append(float(np.abs(gt).mean()))

    token_acc = float(np.mean(accs))
    clipped_mae = float(np.mean(pred_err))
    zero_mae = float(np.mean(zero_err))
    if token_acc < 0.5:
        verdict = "block_probe_broken"
        code = 2
    elif token_acc >= 0.9 and clipped_mae >= zero_mae:
        verdict = "block_generate_not_better_than_zero"
        code = 3
    else:
        verdict = "pass"
        code = 0
    report = {
        "ckpt": str(args.ckpt),
        "ckpt_step": ckpt_step,
        "n_windows": len(window_ids),
        "seed": int(args.seed),
        "window_ids": window_ids,
        "frame_ids": frame_ids,
        "teacher_forced_token_acc": token_acc,
        "clipped_generate_mae": clipped_mae,
        "zero_predictor_mae": zero_mae,
        "verdict": verdict,
    }
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(report, indent=2))
    print(json.dumps(report, indent=2), flush=True)
    return code


if __name__ == "__main__":
    raise SystemExit(main())
