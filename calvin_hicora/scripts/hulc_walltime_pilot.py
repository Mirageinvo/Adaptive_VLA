#!/usr/bin/env python3
"""Wall-time pilot for VLA closed-loop after 10k (final_gate protocol).

Runs N=50..100 EP_LEN=360 rollouts with BAR + receding horizon on PlayTable,
measures wall time, extrapolates to 1000 chains. Success oracle / SR1–SR5 are
NOT claimed here — this is the protocol time-budget pilot only.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np
import torch
from omegaconf import OmegaConf
from PIL import Image

EP_LEN = 360
CALVIN_DT = 1.0 / 30.0


def _repo_paths() -> tuple[Path, Path]:
    hicora = Path(__file__).resolve().parents[1]
    actioncodec = hicora.parent / "third_party" / "actioncodec"
    return hicora, actioncodec


def _load_frame(val_dir: Path, idx: int) -> dict:
    path = val_dir / f"episode_{idx:07d}.npz"
    with np.load(path, allow_pickle=True) as data:
        return {k: data[k] for k in data.files}


def _discretize_gripper(chunk: np.ndarray) -> np.ndarray:
    out = np.asarray(chunk, dtype=np.float32).copy()
    out = np.clip(out, -1.0, 1.0)
    out[:, 6] = np.where(out[:, 6] >= 0.0, 1.0, -1.0)
    return out


def _build_env(hicora: Path, dataset: Path):
    env_pkg = hicora / "env" / "calvin_env"
    if str(env_pkg) not in sys.path:
        sys.path.insert(0, str(env_pkg))
    import hydra
    from hydra import initialize_config_dir
    from omegaconf import OmegaConf as OC

    merged = dataset / "validation" / ".hydra" / "merged_config.yaml"
    render_conf = OC.load(merged)
    render_conf.env.show_gui = False
    render_conf.env.use_egl = False
    render_conf.env.use_vr = False
    if "use_vr" in render_conf:
        render_conf.use_vr = False
    if "tactile" in render_conf.cameras:
        del render_conf.cameras["tactile"]
    conf_dir = str((env_pkg / "conf").resolve())
    with initialize_config_dir(config_dir=conf_dir, version_base="1.1"):
        env = hydra.utils.instantiate(
            render_conf.env, show_gui=False, use_vr=False, use_scene_info=True, use_egl=False
        )
    return env


def _load_bar_from_lightning(
    *,
    cfg_path: Path,
    ckpt_path: Path,
    device: torch.device,
    dtype: torch.dtype,
    vla_processor_cls,
):
    from transformers import AutoModel, AutoProcessor

    import actioncodec  # noqa: F401 - register action_codec with AutoModel
    from smolvla.bar import SmolVLABlockwiseAR

    cfg = OmegaConf.load(cfg_path)
    # Resolve ${} loosely for paths we need
    codec_path = cfg.MODEL.action_processor.kwargs.pretrained_model_name_or_path
    model_name = cfg.MODEL.model_name

    print(f"[pilot] loading BAR backbone={model_name}", flush=True)
    model = (
        SmolVLABlockwiseAR.from_pretrained(
            pretrained_model_name_or_path=model_name,
            trust_remote_code=True,
            torch_dtype=torch.float32,
            token_budget=int(cfg.MODEL.action_processor.token_len),
            num_blocks=3,
            action_vocab_size=int(cfg.MODEL.action_processor.vocab_size),
            _attn_implementation="sdpa",
        )
        .to(device)
        .eval()
    )

    print(f"[pilot] loading lightning ckpt={ckpt_path}", flush=True)
    blob = torch.load(str(ckpt_path), map_location="cpu", weights_only=False)
    state = blob.get("state_dict", blob)
    filtered = {}
    for key, val in state.items():
        if key.startswith("model."):
            filtered[key[len("model.") :]] = val
    missing, unexpected = model.load_state_dict(filtered, strict=False)
    print(
        f"[pilot] load_state_dict missing={len(missing)} unexpected={len(unexpected)} "
        f"global_step={blob.get('global_step')}",
        flush=True,
    )
    model = model.to(device=device, dtype=dtype).eval()

    action_processor = AutoModel.from_pretrained(codec_path, trust_remote_code=True)
    action_processor = action_processor.to(device).eval()
    vl_processor = AutoProcessor.from_pretrained(model_name, trust_remote_code=True)
    vl_processor.image_processor.do_image_splitting = False
    vl_processor.image_processor.do_resize = False
    processor = vla_processor_cls(
        action_processor, vl_processor, **OmegaConf.to_container(cfg.MODEL.vla_processor.kwargs)
    )
    return model, processor, int(blob.get("global_step") or -1)


class TimedBarPolicy:
    def __init__(self, model, processor, device, dtype, task: str, prompt_template):
        self.model = model
        self.processor = processor
        self.device = device
        self.dtype = dtype
        self.task = task
        self.prompt_template = prompt_template
        self.infer_seconds = 0.0
        self.infer_calls = 0

    def predict_action_chunk(self, observation: Any) -> np.ndarray:
        if not isinstance(observation, dict):
            raise TypeError(f"expected dict obs, got {type(observation)}")
        rgb_s = observation["rgb_static"]
        rgb_g = observation["rgb_gripper"]
        state = np.asarray(observation["robot_obs"], dtype=np.float32)
        images = [
            Image.fromarray(np.asarray(rgb_s).astype(np.uint8, copy=False)),
            Image.fromarray(np.asarray(rgb_g).astype(np.uint8, copy=False)),
        ]
        messages = self.prompt_template(
            state,
            None,
            self.task,
            mode="discrete",
            action_vocab_size=2048,
            action_token_len=48,
        )
        # BAR training collator drops assistant turn
        texts = self.processor.apply_chat_template([messages], add_generation_prompt=True)
        batch = self.processor(
            text=texts,
            images=[images],
            return_tensors="pt",
            padding=True,
            padding_side="left",
        )
        batch = {k: v.to(self.device) if torch.is_tensor(v) else v for k, v in batch.items()}
        # match train dtype for floating tensors
        for k, v in list(batch.items()):
            if torch.is_tensor(v) and v.is_floating_point():
                batch[k] = v.to(dtype=self.dtype)

        t0 = time.perf_counter()
        with torch.inference_mode():
            tokens = self.model.generate(**batch, return_dict=True, position_offset=3)
        if self.device.type == "cuda":
            torch.cuda.synchronize()
        self.infer_seconds += time.perf_counter() - t0
        self.infer_calls += 1

        self.processor.action_processor.to(self.device, torch.float32)
        decoded = self.processor.action_processor.decode(tokens.tolist())[0]
        chunk = np.asarray(decoded, dtype=np.float32)
        if chunk.ndim != 2 or chunk.shape[-1] != 7:
            raise RuntimeError(f"decoded action shape {chunk.shape}, expected (T,7)")
        # BAR token_budget=48 → 48/7 is not int; codec returns (chunk_length, 7)=(30,7)
        if chunk.shape[0] != 30:
            # pad/truncate to 30 for receding-horizon contract
            if chunk.shape[0] > 30:
                chunk = chunk[:30]
            else:
                pad = np.zeros((30 - chunk.shape[0], 7), dtype=np.float32)
                pad[:, 6] = -1.0
                chunk = np.concatenate([chunk, pad], axis=0)
        return _discretize_gripper(chunk)


class _EnvAdapter:
    """Gym step wrapper for receding_horizon."""

    def __init__(self, env):
        self.env = env
        self.step_seconds = 0.0
        self.step_count = 0

    def step(self, action: np.ndarray):
        t0 = time.perf_counter()
        out = self.env.step(np.asarray(action, dtype=np.float64))
        self.step_seconds += time.perf_counter() - t0
        self.step_count += 1
        return out


def _pick_chains(val_dir: Path, n: int) -> list[tuple[int, str]]:
    ann_path = val_dir / "lang_annotations" / "auto_lang_ann.npy"
    ann = np.load(ann_path, allow_pickle=True).item()
    indx = ann["info"]["indx"]
    texts = ann["language"]["ann"]
    chains = []
    for i, (start, _end) in enumerate(indx):
        task = texts[i] if i < len(texts) else ""
        if isinstance(task, (list, tuple)):
            task = task[0] if task else ""
        chains.append((int(start), str(task)))
        if len(chains) >= n:
            break
    if len(chains) < n:
        raise RuntimeError(f"only {len(chains)} lang episodes, need {n}")
    return chains


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--ckpt",
        default="/datasets/labuser/checkpoints/vla/production_s0/latest/last.ckpt",
    )
    parser.add_argument(
        "--config",
        default="config/train/bar_calvin_production_s0_h100_1gpu.yaml",
    )
    parser.add_argument(
        "--dataset",
        default="/datasets/labuser/calvin_full/task_D_D/task_D_D",
    )
    parser.add_argument("--n-chains", type=int, default=100)
    parser.add_argument("--ep-len", type=int, default=EP_LEN)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--dtype", default="float16", choices=("float16", "bfloat16", "float32"))
    parser.add_argument("--out", default="")
    args = parser.parse_args()

    hicora, actioncodec = _repo_paths()
    # Only actioncodec on sys.path. calvin_hicora/scripts/__init__.py would steal
    # the `scripts` name and break utils/__init__.py → scripts.utils.
    sys.path.insert(0, str(actioncodec))
    from utils import prompt_template
    from utils.vla_tokenizer import VisionLanguageActionProcessor

    import importlib.util

    rh_path = hicora / "evaluator" / "receding_horizon.py"
    rh_spec = importlib.util.spec_from_file_location("calvin_receding_horizon", rh_path)
    if rh_spec is None or rh_spec.loader is None:
        raise ImportError(f"cannot load {rh_path}")
    rh_mod = importlib.util.module_from_spec(rh_spec)
    sys.modules[rh_spec.name] = rh_mod
    rh_spec.loader.exec_module(rh_mod)
    execute_receding_horizon = rh_mod.execute_receding_horizon

    dtype_map = {"float16": torch.float16, "bfloat16": torch.bfloat16, "float32": torch.float32}
    dtype = dtype_map[args.dtype]
    device = torch.device(args.device)

    cfg_path = Path(args.config)
    if not cfg_path.is_file():
        cfg_path = actioncodec / args.config
    ckpt_path = Path(args.ckpt)
    dataset = Path(args.dataset)
    val_dir = dataset / "validation"

    model, processor, ckpt_step = _load_bar_from_lightning(
        cfg_path=cfg_path,
        ckpt_path=ckpt_path,
        device=device,
        dtype=dtype,
        vla_processor_cls=VisionLanguageActionProcessor,
    )
    chains = _pick_chains(val_dir, int(args.n_chains))
    print(f"[pilot] n_chains={len(chains)} ep_len={args.ep_len} ckpt_step={ckpt_step}", flush=True)

    env = _build_env(hicora, dataset)
    adapter = _EnvAdapter(env)

    per_chain = []
    wall0 = time.perf_counter()
    for ci, (start, task) in enumerate(chains):
        frame = _load_frame(val_dir, start)
        if "scene_obs" not in frame:
            raise KeyError(f"frame {start} missing scene_obs")
        obs = env.reset(robot_obs=frame["robot_obs"], scene_obs=frame["scene_obs"])
        policy = TimedBarPolicy(
            model, processor, device, dtype, task=task, prompt_template=prompt_template
        )
        t_chain = time.perf_counter()
        trace = execute_receding_horizon(
            policy,
            adapter,
            obs,
            env_dt_seconds=CALVIN_DT,
            max_env_steps=int(args.ep_len),
        )
        chain_s = time.perf_counter() - t_chain
        per_chain.append(
            {
                "chain_id": ci,
                "start_frame": start,
                "task": task,
                "wall_seconds": round(chain_s, 3),
                "env_steps": int(trace.actions.shape[0]),
                "plan_count": int(trace.plan_count),
                "infer_seconds": round(policy.infer_seconds, 3),
                "infer_calls": int(policy.infer_calls),
            }
        )
        print(
            f"[pilot] chain {ci + 1}/{len(chains)} start={start} "
            f"wall={chain_s:.1f}s plans={trace.plan_count} steps={trace.actions.shape[0]} "
            f"infer={policy.infer_seconds:.1f}s",
            flush=True,
        )

    wall_total = time.perf_counter() - wall0
    try:
        env.close()
    except Exception as exc:  # noqa: BLE001
        print(f"[pilot] close note: {exc}", flush=True)

    n = len(per_chain)
    mean_chain = wall_total / n if n else float("nan")
    env_steps = sum(c["env_steps"] for c in per_chain)
    infer_s = sum(c["infer_seconds"] for c in per_chain)
    infer_calls = sum(c["infer_calls"] for c in per_chain)
    extrap_1000 = mean_chain * 1000.0

    report = {
        "protocol_ref": "calvin_hicora/protocols/final_gate_protocol.json#hicora_closed_loop.checkpoint_eval_schedule.after_10k_wall_time_pilot",
        "purpose": "wall_time_pilot_only_not_scientific_sr",
        "ckpt": str(ckpt_path),
        "ckpt_global_step": ckpt_step,
        "config": str(cfg_path),
        "dataset": str(dataset),
        "n_chains": n,
        "ep_len": int(args.ep_len),
        "device": str(device),
        "dtype": args.dtype,
        "cuda_visible_devices": os.environ.get("CUDA_VISIBLE_DEVICES", ""),
        "wall_seconds_total": round(wall_total, 3),
        "wall_seconds_per_chain_mean": round(mean_chain, 3),
        "env_steps_total": int(env_steps),
        "env_steps_per_second": round(env_steps / wall_total, 3) if wall_total > 0 else None,
        "policy_infer_seconds_total": round(infer_s, 3),
        "policy_infer_calls": int(infer_calls),
        "policy_infer_seconds_per_call_mean": round(infer_s / infer_calls, 4) if infer_calls else None,
        "policy_infer_seconds_per_env_step": round(infer_s / env_steps, 4) if env_steps else None,
        "extrapolate_to_n_chains": 1000,
        "extrapolated_wall_seconds_1000": round(extrap_1000, 1),
        "extrapolated_wall_hours_1000": round(extrap_1000 / 3600.0, 2),
        "decision_rule_hours_band": [5.0, 7.0],
        "recommend_full_1000_at_intermediates": bool(extrap_1000 / 3600.0 <= 7.0),
        "per_chain": per_chain,
        "finished_at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
    }

    out = Path(args.out) if args.out else (
        hicora / "results" / "hulc" / f"walltime_pilot_s0_{time.strftime('%Y%m%d_%H%M%S', time.gmtime())}.json"
    )
    out.parent.mkdir(parents=True, exist_ok=True)
    # keep report smaller on disk option: still write full per_chain for audit
    out.write_text(json.dumps(report, indent=2) + "\n")
    summary = {k: v for k, v in report.items() if k != "per_chain"}
    print(json.dumps(summary, indent=2), flush=True)
    print(f"[pilot] wrote {out}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
