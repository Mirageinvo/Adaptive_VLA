#!/usr/bin/env python3
"""Loader/deployment alignment and the BAR teacher cache on CALVIN train rows.

Rows are 30-frame windows of the BAR loader (CalvinDToDDataset) inside one
language annotation and one recording episode. The split is the BAR source's
own episode-disjoint split (calvin_episode_disjoint_indices, 2 dev episodes,
seed 0), so SFT validation rows were never seen by the source.

Modes:
  align  - for N fixed train rows, build the model input twice: through the
           training path (get_window + VLDataCollator) and through the deployment
           adapter path (BarCalvinPolicy preprocessing from the raw frame);
           compare input_ids, attention masks and pixel_values bitwise and run two
           identical generate calls (token equality, max |delta| per action channel).
  cache  - pick N train rows balanced over task labels and recording episodes
           (no repeats) and store the BAR prediction for each: raw decoded chunk
           [30, 7] and the executed form (clip, gripper sign), with row indices,
           source SHA and the preprocessing contract.

Usage:
    python calvin_teacher.py align --n 256 --out OUT ...
    python calvin_teacher.py cache --n 8192 --out OUT ...
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from collections import defaultdict
from pathlib import Path

import numpy as np
import torch
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parent))
import calvin_common as cc  # noqa: E402

SPLIT_SEED, N_DEV_EPISODES = 0, 2  # the BAR source config (DATA_SPLIT_SEED, DATASET.n_dev_episodes)


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser()
    p.add_argument("mode", choices=("align", "cache"))
    p.add_argument("--n", type=int, required=True)
    p.add_argument("--ckpt", type=Path, required=True)
    p.add_argument("--ckpt-sha256", required=True)
    p.add_argument("--config", type=Path, required=True)
    p.add_argument("--dataset-root", type=Path, required=True, help="task_D_D root used by the BAR loader")
    p.add_argument("--codec", default="")
    p.add_argument("--dtype", default="bfloat16", choices=("float16", "bfloat16", "float32"))
    p.add_argument("--device", default="cuda:0")
    p.add_argument("--seed", type=int, default=20261103)
    p.add_argument("--shard", default="0/1", help="i/k: process every k-th selected row starting at i")
    p.add_argument("--out", type=Path, required=True)
    return p.parse_args()


def annotated_windows(dataset) -> list[dict]:
    """Recreate dataset.samples with task label and annotation index, in the same order."""
    ann = np.load(dataset._find_language_annotations(dataset.training_root), allow_pickle=True).item()
    texts, tasks = list(ann["language"]["ann"]), list(ann["language"]["task"])
    bounds = np.asarray(ann["info"]["indx"], dtype=np.int64)
    available = set(dataset._available_frame_ids(dataset.training_root))
    rows = []
    for a, (text, task, (start, end)) in enumerate(zip(texts, tasks, bounds)):
        for frame_id in range(int(start), int(end) - dataset.chunk_length + 2):
            if all(f in available for f in range(frame_id, frame_id + dataset.chunk_length)):
                rows.append({"frame": frame_id, "text": str(text), "task": str(task), "annotation": a})
    if [(r["frame"], r["text"]) for r in rows] != [(int(s), str(t)) for s, t in dataset.samples]:
        raise SystemExit("annotation replay does not reproduce the loader's sample list")
    return rows


def balanced_pick(rows: list[dict], ids: list[int], episode_of, n: int, seed: int) -> list[int]:
    """Round-robin over task labels, inside a task over episodes; uniform window inside (task, episode)."""
    rng = np.random.default_rng(seed)
    pools: dict[str, dict[int, list[int]]] = defaultdict(lambda: defaultdict(list))
    for i in ids:
        pools[rows[i]["task"]][episode_of(rows[i]["frame"])].append(i)
    for task in pools:
        for ep in pools[task]:
            rng.shuffle(pools[task][ep])
    ep_cycle = {t: sorted(pools[t]) for t in pools}
    ep_pos = {t: 0 for t in pools}
    picked: list[int] = []
    tasks = sorted(pools)
    while len(picked) < n and any(any(pools[t][e] for e in pools[t]) for t in tasks):
        for t in rng.permutation(tasks):
            if len(picked) >= n:
                break
            eps = ep_cycle[t]
            for _ in range(len(eps)):
                e = eps[ep_pos[t] % len(eps)]
                ep_pos[t] += 1
                if pools[t][e]:
                    picked.append(pools[t][e].pop())
                    break
    return picked


def deployment_batch(policy, frame: dict, text: str) -> dict:
    """The exact preprocessing of BarCalvinPolicy._predict_chunk, from one dataset frame."""
    from utils import prompt_template

    images = [Image.fromarray(np.asarray(frame["rgb_static"]).astype(np.uint8, copy=False)),
              Image.fromarray(np.asarray(frame["rgb_gripper"]).astype(np.uint8, copy=False))]
    state = np.asarray(frame["robot_obs"], dtype=np.float32)
    messages = prompt_template(state, None, text, mode="discrete", action_vocab_size=2048, action_token_len=48)
    texts = policy.processor.apply_chat_template([messages], add_generation_prompt=True)
    return policy.processor(text=texts, images=[images], return_tensors="pt", padding=True, padding_side="left")


def to_device(batch: dict, device, dtype) -> dict:
    out = {}
    for k, v in batch.items():
        if torch.is_tensor(v):
            v = v.to(device)
            out[k] = v.to(dtype) if v.is_floating_point() else v
    return out


def predict(policy, sr_eval, batch: dict) -> tuple[np.ndarray, np.ndarray]:
    """BAR generate + codec decode; returns (tokens, raw decoded chunk [T, 7])."""
    with torch.inference_mode():
        tokens = policy.model.generate(**batch, return_dict=True, position_offset=sr_eval.POSITION_OFFSET,
                                       do_sample=False)
    codec = policy.processor.action_processor
    codec.to(policy.device, torch.float32)
    chunk = np.asarray(codec.decode(tokens.tolist())[0], dtype=np.float32)
    if chunk.ndim == 3:
        chunk = chunk[0]
    return tokens.cpu().numpy(), chunk


def main() -> None:
    args = parse_args()
    sr_eval, _ = cc.load_eval_modules()
    from utils import prompt_template  # imports scripts.utils itself; must come first
    from utils.vla_tokenizer import VisionLanguageActionProcessor

    import scripts.utils as su  # BAR training data code

    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True
    dtype = {"float16": torch.float16, "bfloat16": torch.bfloat16, "float32": torch.float32}[args.dtype]
    device = torch.device(args.device)
    cfg = sr_eval.OmegaConf.load(args.config)
    codec_manifest = sr_eval.resolve_train_codec(cfg, args.codec)

    dataset = su.CalvinDToDDataset(args.dataset_root, action_vocab_size=int(cfg.MODEL.action_processor.vocab_size),
                                   action_token_len=int(cfg.MODEL.action_processor.token_len),
                                   chunk_length=sr_eval.CHUNK_LEN, augment=False)
    train_ids, dev_ids, split = su.calvin_episode_disjoint_indices(dataset, n_dev_episodes=N_DEV_EPISODES,
                                                                  split_seed=SPLIT_SEED)
    rows = annotated_windows(dataset)
    bounds = np.load(dataset.training_root / "ep_start_end_ids.npy").astype(np.int64)
    bounds = bounds[np.argsort(bounds[:, 0])]  # same ordering as calvin_episode_disjoint_indices

    def episode_of(frame: int) -> int:
        return int(su._episode_of_frame(bounds, frame))

    model, processor, ckpt_step = sr_eval._load_bar_from_lightning(
        cfg_path=args.config, ckpt_path=args.ckpt, device=device, dtype=dtype,
        vla_processor_cls=VisionLanguageActionProcessor, codec_manifest=codec_manifest)
    policy = sr_eval.BarCalvinPolicy(model, processor, device, dtype, prompt_template)
    collator = su.VLDataCollator(processor)

    picked = balanced_pick(rows, train_ids, episode_of, args.n, args.seed)
    shard_i, shard_k = (int(x) for x in args.shard.split("/"))
    mine = picked[shard_i::shard_k]
    args.out.mkdir(parents=True, exist_ok=True)
    contract = {
        "source_ckpt_sha256": args.ckpt_sha256, "global_step": ckpt_step, "dtype": args.dtype,
        "codec": codec_manifest["files"], "split": split, "selection_seed": args.seed,
        "selection": "round-robin over task labels; inside a task over recording episodes; uniform window",
        "preprocessing": "BarCalvinPolicy: rgb_static, rgb_gripper (native size), robot_obs as text rounded to "
                         "3 decimals, prompt_template discrete, chat template with generation prompt, left padding",
        "n_requested": args.n, "n_selected": len(picked), "shard": args.shard,
    }

    if args.mode == "align":
        report = []
        for i in mine:
            row = rows[i]
            window = dataset.get_window(i, augment=False)
            train_batch = collator([window])
            frame = dataset._load_frame(row["frame"])
            deploy_batch = deployment_batch(policy, frame, row["text"])
            same = {k: bool(torch.equal(train_batch[k], deploy_batch[k]))
                    for k in ("input_ids", "attention_mask", "pixel_values", "pixel_attention_mask")
                    if k in train_batch and k in deploy_batch}
            b = to_device(deploy_batch, device, dtype)
            t1, c1 = predict(policy, sr_eval, b)
            t2, c2 = predict(policy, sr_eval, b)
            report.append({"row": i, "frame": row["frame"], "task": row["task"], "inputs_equal": same,
                           "tokens_equal": bool(np.array_equal(t1, t2)),
                           "max_abs_delta_per_channel": np.abs(c1 - c2).max(0).round(8).tolist()})
        summary = {
            "rows": len(report),
            "all_inputs_bitwise_equal": all(all(r["inputs_equal"].values()) for r in report),
            "inputs_compared": sorted(report[0]["inputs_equal"]) if report else [],
            "all_tokens_equal": all(r["tokens_equal"] for r in report),
            "max_abs_delta_per_channel": np.max([r["max_abs_delta_per_channel"] for r in report], 0).tolist(),
            "threshold": 1e-4,
            "contract": contract,
        }
        summary["within_threshold"] = bool(max(summary["max_abs_delta_per_channel"]) <= 1e-4)
        (args.out / f"align_{shard_i}.json").write_text(json.dumps({"summary": summary, "rows": report}, indent=1))
        print(json.dumps({k: v for k, v in summary.items() if k != "contract"}, indent=1))
        return

    raw, frames, tasks, episodes, row_ids, t0 = [], [], [], [], [], time.perf_counter()
    for n_done, i in enumerate(mine, 1):
        row = rows[i]
        frame = dataset._load_frame(row["frame"])
        _, chunk = predict(policy, sr_eval, to_device(deployment_batch(policy, frame, row["text"]), device, dtype))
        raw.append(chunk[: sr_eval.CHUNK_LEN])
        frames.append(row["frame"])
        tasks.append(row["task"])
        episodes.append(episode_of(row["frame"]))
        row_ids.append(i)
        if n_done % 256 == 0:
            print(f"[teacher] {n_done}/{len(mine)} rows, {(time.perf_counter() - t0) / n_done:.3f}s/row", flush=True)
    raw = np.stack(raw).astype(np.float32)
    executed = sr_eval._discretize_gripper(raw.reshape(-1, 7)).reshape(raw.shape)
    np.savez_compressed(args.out / f"teacher_{shard_i}.npz", row=np.asarray(row_ids), frame=np.asarray(frames),
                        task=np.asarray(tasks), episode=np.asarray(episodes), raw=raw, executed=executed)
    contract["n_rows_this_shard"] = len(row_ids)
    contract["tasks_covered"] = len(set(tasks))
    contract["episodes_covered"] = len(set(episodes))
    (args.out / f"teacher_{shard_i}.json").write_text(json.dumps(contract, indent=1, default=str))
    print(f"[teacher] wrote {len(row_ids)} rows, {len(set(tasks))} tasks, {len(set(episodes))} episodes", flush=True)


if __name__ == "__main__":
    main()
