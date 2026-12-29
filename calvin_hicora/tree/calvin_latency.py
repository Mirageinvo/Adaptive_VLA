#!/usr/bin/env python3
"""Latency of the BAR-native CALVIN policy on one idle GPU (task section 11).

One queue of real inputs (train frames of the teacher cache), B = 1, the
deployment preprocessing, 50 warm-up and 300 measured calls. Reported:
  full   - preprocessing + model + ActionCodec decode + chunk on CPU, p50/p95;
  model  - generate only (CUDA-synchronized), p50/p95;
  per executed env.step - full / N;
  env    - simulator env.step including rendering of both cameras, p50/p95.

Usage:
    python calvin_latency.py --teacher TEACHER_DIR --out latency.json ...
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
import calvin_common as cc  # noqa: E402
import calvin_teacher as ct  # noqa: E402


def pct(values: list[float]) -> dict[str, float]:
    v = np.asarray(values) * 1e3
    return {"p50_ms": float(np.percentile(v, 50)), "p95_ms": float(np.percentile(v, 95)),
            "mean_ms": float(v.mean()), "n": int(len(v))}


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--teacher", type=Path, required=True, help="directory with teacher_*.npz (row queue)")
    p.add_argument("--ckpt", type=Path, required=True)
    p.add_argument("--config", type=Path, required=True)
    p.add_argument("--dataset-root", type=Path, required=True)
    p.add_argument("--eval-dataset", type=Path, required=True, help="task_D_D dataset dir for the simulator")
    p.add_argument("--codec", default="")
    p.add_argument("--dtype", default="bfloat16")
    p.add_argument("--warmup", type=int, default=50)
    p.add_argument("--reps", type=int, default=300)
    p.add_argument("--env-steps", type=int, default=600)
    p.add_argument("--out", type=Path, required=True)
    args = p.parse_args()

    sr_eval, _ = cc.load_eval_modules()
    from utils import prompt_template
    from utils.vla_tokenizer import VisionLanguageActionProcessor

    import scripts.utils as su

    dtype = {"float16": torch.float16, "bfloat16": torch.bfloat16, "float32": torch.float32}[args.dtype]
    device = torch.device("cuda:0")
    cfg = sr_eval.OmegaConf.load(args.config)
    codec_manifest = sr_eval.resolve_train_codec(cfg, args.codec)
    model, processor, step = sr_eval._load_bar_from_lightning(
        cfg_path=args.config, ckpt_path=args.ckpt, device=device, dtype=dtype,
        vla_processor_cls=VisionLanguageActionProcessor, codec_manifest=codec_manifest)
    policy = sr_eval.BarCalvinPolicy(model, processor, device, dtype, prompt_template)
    dataset = su.CalvinDToDDataset(args.dataset_root, action_vocab_size=2048, action_token_len=48,
                                   chunk_length=sr_eval.CHUNK_LEN, augment=False)
    rows = ct.annotated_windows(dataset)
    queue = []
    for f in sorted(args.teacher.glob("teacher_*.npz")):
        queue += np.load(f)["row"].tolist()
    queue = queue[: args.warmup + args.reps]
    frames = [(dataset._load_frame(rows[i]["frame"]), rows[i]["text"]) for i in queue]

    full, model_only = [], []
    codec = processor.action_processor
    codec.to(device, torch.float32)
    for k, (frame, text) in enumerate(frames):
        torch.cuda.synchronize()
        t0 = time.perf_counter()
        batch = ct.to_device(ct.deployment_batch(policy, frame, text), device, dtype)
        torch.cuda.synchronize()
        t1 = time.perf_counter()
        with torch.inference_mode():
            tokens = model.generate(**batch, return_dict=True, position_offset=sr_eval.POSITION_OFFSET,
                                    do_sample=False)
        torch.cuda.synchronize()
        t2 = time.perf_counter()
        chunk = np.asarray(codec.decode(tokens.tolist())[0], dtype=np.float32)
        chunk = sr_eval._discretize_gripper(chunk.reshape(-1, 7)[: sr_eval.CHUNK_LEN])
        t3 = time.perf_counter()
        if k >= args.warmup:
            full.append(t3 - t0)
            model_only.append(t2 - t1)

    env = sr_eval._build_env(cc.HICORA, args.eval_dataset)
    env.reset()
    zero = np.zeros(7)
    zero[6] = 1.0
    env_times = []
    for k in range(args.env_steps):
        t0 = time.perf_counter()
        env.step(zero)
        if k >= 50:
            env_times.append(time.perf_counter() - t0)

    full_s = pct(full)
    result = {
        "model": "BAR-native", "global_step": step, "dtype": args.dtype, "gpu": torch.cuda.get_device_name(0),
        "batch": 1, "chunk_T": sr_eval.CHUNK_LEN, "executed_N": sr_eval.EXEC_HORIZON,
        "full_policy_call": full_s, "model_only": pct(model_only),
        "per_executed_env_step_ms": full_s["mean_ms"] / sr_eval.EXEC_HORIZON,
        "env_step_with_render": pct(env_times),
        "inputs": f"{len(full)} train frames of the teacher queue after {args.warmup} warm-up calls",
    }
    args.out.write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps(result, indent=2))
    import os
    os._exit(0)


if __name__ == "__main__":
    main()
