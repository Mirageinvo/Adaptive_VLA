#!/usr/bin/env python3
"""Official-protocol CALVIN evaluation on the pinned bank, sharded and resumable.

Semantics follow calvin_agent/evaluation/evaluate_policy.py and the verified
scripts/hulc_reduced_sr_eval.py: physical reset at chain start only, model.reset()
before every subtask, 360 env.step per subtask, the chain ends at the first
failure, success decided by the official task oracle. The policy adapter returns
one action per env.step and keeps the chunk buffer internally.

Each finished chain appends one JSON line to chains.jsonl. On restart, chains
already present are skipped after the run manifest (bank, model, code) is
checked; a mismatch, a duplicate or a rollout exception is a hard failure.

Usage:
    python calvin_eval.py --bank BANK_DIR/bank.json --policy bar_native --ckpt CKPT \
        --config CFG --dataset D --codec CODEC --start 0 --end 1000 --out RUN_DIR
"""
from __future__ import annotations

import argparse
import faulthandler
import json
import os
import signal
import socket
import sys
import time
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
import calvin_common as cc  # noqa: E402


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser()
    p.add_argument("--bank", type=Path, required=True)
    p.add_argument("--policy", choices=("bar_native", "k_sft"), default="bar_native")
    p.add_argument("--k-mode", default="", help="k_sft: flat24 | parents24 | parents_cond24 | parents_attn24")
    p.add_argument("--k-weights", type=Path, default=None, help="k_sft: best.pt of calvin_k21_train")
    p.add_argument("--k-prep", type=Path, default=None, help="k_sft: SFT prep directory (bounds, state stats)")
    p.add_argument("--ckpt", type=Path, required=True)
    p.add_argument("--ckpt-sha256", default="", help="recorded in the manifest (computed once by calvin_source.py)")
    p.add_argument("--config", type=Path, required=True)
    p.add_argument("--dataset", type=Path, required=True)
    p.add_argument("--codec", default="")
    p.add_argument("--dtype", default="bfloat16", choices=("float16", "bfloat16", "float32"))
    p.add_argument("--device", default="cuda:0")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--ep-len", type=int, default=360)
    p.add_argument("--start", type=int, default=0)
    p.add_argument("--end", type=int, default=1000)
    p.add_argument("--out", type=Path, required=True)
    return p.parse_args()


def rollout_subtask(env, policy, task_oracle, subtask: str, lang: str, ep_len: int) -> tuple[bool, int]:
    """Same loop as hulc_reduced_sr_eval._rollout_subtask, also returning the steps used."""
    obs = env.get_obs()
    policy.reset()
    start_info = env.get_info()
    for step in range(1, ep_len + 1):
        action = policy.step(obs, lang)
        out = env.step(np.asarray(action, dtype=np.float64))
        obs, current_info = (out[0], out[3]) if len(out) == 4 else (out[0], out[4])
        if task_oracle.get_task_info_for_set(start_info, current_info, {subtask}):
            return True, step
    return False, ep_len


def main() -> None:
    args = parse_args()
    faulthandler.register(signal.SIGUSR1, all_threads=True)
    sr_eval, helpers = cc.load_eval_modules()
    from utils import prompt_template
    from utils.vla_tokenizer import VisionLanguageActionProcessor

    bank = json.loads(args.bank.read_text())
    chains = {c["seq_id"]: c for c in bank["chains"]}
    bank_sha = bank["meta"]["chains_sha256"]
    if cc.sha256_bytes(cc.canonical_json({"n": bank["n"], "chains": bank["chains"]})) != bank_sha:
        raise SystemExit("bank content does not match its recorded SHA")

    dtype = {"float16": torch.float16, "bfloat16": torch.bfloat16, "float32": torch.float32}[args.dtype]
    device = torch.device(args.device)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True

    manifest = {
        "bank_sha256": bank_sha,
        "policy": args.policy,
        "ckpt": str(args.ckpt),
        "ckpt_sha256": args.ckpt_sha256,
        "config_sha256": cc.sha256_file(args.config),
        "eval_code_sha256": {
            "calvin_eval.py": cc.sha256_file(Path(__file__)),
            "hulc_reduced_sr_eval.py": cc.sha256_file(cc.HICORA / "scripts" / "hulc_reduced_sr_eval.py"),
        },
        "dtype": args.dtype,
        "seed": args.seed,
        "ep_len": args.ep_len,
        "chunk_len": sr_eval.CHUNK_LEN,
        "exec_horizon": sr_eval.EXEC_HORIZON,
    }
    if args.policy == "k_sft":
        if not (args.k_mode and args.k_weights and args.k_prep):
            raise SystemExit("k_sft needs --k-mode, --k-weights and --k-prep")
        manifest["k_sft"] = {"mode": args.k_mode, "weights": str(args.k_weights),
                             "weights_sha256": cc.sha256_file(args.k_weights),
                             "prep": json.loads((args.k_prep / "prep.json").read_text())["prep_id"],
                             "calvin_k_policy.py": cc.sha256_file(Path(__file__).with_name("calvin_k_policy.py"))}
    args.out.mkdir(parents=True, exist_ok=True)
    manifest_path = args.out / "manifest.json"
    if manifest_path.exists():
        old = json.loads(manifest_path.read_text())
        if old != manifest:
            diff = {k: (old.get(k), manifest.get(k)) for k in set(old) | set(manifest) if old.get(k) != manifest.get(k)}
            raise SystemExit(f"run directory belongs to another configuration: {diff}")
    else:
        manifest_path.write_text(json.dumps(manifest, indent=2) + "\n")

    out_path = args.out / f"chains_{args.start:04d}_{args.end:04d}.jsonl"
    done = set()
    if out_path.exists():
        for line in out_path.read_text().splitlines():
            row = json.loads(line)
            if row["seq_id"] in done:
                raise SystemExit(f"duplicate seq_id {row['seq_id']} in {out_path}")
            done.add(row["seq_id"])

    cfg = sr_eval.OmegaConf.load(args.config)
    codec_manifest = sr_eval.resolve_train_codec(cfg, args.codec)
    model, processor, ckpt_step = sr_eval._load_bar_from_lightning(
        cfg_path=args.config, ckpt_path=args.ckpt, device=device, dtype=dtype,
        vla_processor_cls=VisionLanguageActionProcessor, codec_manifest=codec_manifest)
    if args.policy == "k_sft":
        import calvin_k_policy
        policy = calvin_k_policy.build_policy(sr_eval, model, processor, device, dtype, prompt_template,
                                              args.k_mode, args.k_weights, args.k_prep)
        print(f"[calvin_eval] k_sft {policy.k_meta}", flush=True)
    else:
        policy = sr_eval.BarCalvinPolicy(model, processor, device, dtype, prompt_template)
    task_oracle = sr_eval._build_task_oracle(cc.HICORA)
    env = sr_eval._build_env(cc.HICORA, args.dataset)
    print(f"[calvin_eval] step={ckpt_step} range=[{args.start},{args.end}) done={len(done)}", flush=True)

    for seq_id in range(args.start, args.end):
        if seq_id in done:
            continue
        chain = chains[seq_id]
        seed = cc.chain_seed(args.seed, seq_id)
        np.random.seed(seed)
        torch.manual_seed(seed)
        if device.type == "cuda":
            torch.cuda.manual_seed_all(seed)
        policy.chain_id = seq_id
        calls0, infer0, steps0 = policy.infer_calls, policy.infer_seconds, policy.env_steps
        initial_state = {k: chain["initial_state"][k] for k in chain["initial_state_keys"]}
        robot_obs, scene_obs = helpers.get_env_state_for_initial_condition(initial_state)
        if cc.physical_state_hash(robot_obs, scene_obs) != chain["state_hash"]:
            raise SystemExit(f"seq_id {seq_id}: initial state differs from the bank")
        t0 = time.perf_counter()
        env.reset(robot_obs=robot_obs, scene_obs=scene_obs)
        completed, steps, failed = [], [], None
        for subtask, lang in zip(chain["tasks"], chain["instructions"]):
            ok, used = rollout_subtask(env, policy, task_oracle, subtask, lang, args.ep_len)
            steps.append(used)
            if not ok:
                failed = subtask
                break
            completed.append(subtask)
        row = {
            "seq_id": seq_id,
            "bank_sha256": bank_sha,
            "ckpt_sha256": args.ckpt_sha256,
            "ckpt_step": ckpt_step,
            "state_hash": chain["state_hash"],
            "tasks": chain["tasks"],
            "instructions": chain["instructions"],
            "L": len(completed),
            "completed": completed,
            "failed": failed,
            "steps_per_subtask": steps,
            "env_steps": policy.env_steps - steps0,
            "policy_calls": policy.infer_calls - calls0,
            "infer_seconds": policy.infer_seconds - infer0,
            "wall_seconds": time.perf_counter() - t0,
            "chain_seed": seed,
            "host": socket.gethostname(),
        }
        with out_path.open("a") as handle:
            handle.write(json.dumps(row) + "\n")
        print(f"[calvin_eval] seq_id={seq_id} L={row['L']} steps={row['env_steps']} "
              f"wall={row['wall_seconds']:.1f}s", flush=True)
    os._exit(0)  # calvin_env destructors raise after the work is done


if __name__ == "__main__":
    main()
