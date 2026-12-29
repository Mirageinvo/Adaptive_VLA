#!/usr/bin/env python3
"""CALVIN data layer of the K-series SFT (replaces k21_data / k20_data on CALVIN).

Rows are the BAR loader windows (CalvinDToDDataset: 30 frames inside one language
annotation and one recording episode; row index = dataset.samples index). The split
is the BAR source split (calvin_episode_disjoint_indices, 2 dev episodes, seed 0).

prepare (once, CPU): per row - first frame, task, instruction, recording episode,
  expert target act[30, 7] = rel_actions of the 30 frames (the BAR training target),
  robot_obs of the first frame and its state18; state18 mean/std over train rows;
  val_rows = 1024 dev rows balanced over tasks and episodes; teacher rows/targets =
  the BAR teacher cache (executed form). Arm bounds L = -1, U = +1; po = 3; every
  position valid (full windows only).
make_batch: the deployment preprocessing (BarCalvinPolicy) of the first frame:
  rgb_static, rgb_gripper at native size, robot_obs text, instruction, left padding.

Usage:
    python calvin_k21_data.py prepare --dataset-root ROOT --teacher DIR --ckpt CKPT \
        --ckpt-sha256 SHA --config CFG --codec CODEC --out DIR
"""
from __future__ import annotations

import argparse
import glob
import hashlib
import json
import os
import sys
from concurrent.futures import ThreadPoolExecutor
from multiprocessing import Pool

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
if HERE not in sys.path:
    sys.path.insert(0, HERE)

import calvin_k21_model as km  # noqa: E402

T = 30
PO = 3
SPLIT_SEED, N_DEV_EPISODES = 0, 2
VAL_N, VAL_SEED = 1024, 20261104
VOCAB, TOKEN_LEN = 2048, 48
_POOL = ThreadPoolExecutor(8)


def sha256(path, chunk=1 << 24):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        while True:
            b = f.read(chunk)
            if not b:
                break
            h.update(b)
    return h.hexdigest()


def _read_low(path):
    with np.load(path, allow_pickle=False) as z:
        return z["rel_actions"].astype(np.float32), z["robot_obs"].astype(np.float32)


def _dataset(root):
    import calvin_common as cc
    sr_eval, _ = cc.load_eval_modules()
    from utils import prompt_template  # noqa: F401  (imports scripts.utils itself; must come first)
    import scripts.utils as su
    ds = su.CalvinDToDDataset(root, action_vocab_size=VOCAB, action_token_len=TOKEN_LEN,
                              chunk_length=T, augment=False)
    return su, ds


def main_prepare(a):
    import calvin_teacher as ct
    su, ds = _dataset(a.dataset_root)
    train_ids, dev_ids, split = su.calvin_episode_disjoint_indices(
        ds, n_dev_episodes=N_DEV_EPISODES, split_seed=SPLIT_SEED)
    rows = ct.annotated_windows(ds)
    bounds = np.load(ds.training_root / "ep_start_end_ids.npy").astype(np.int64)
    bounds = bounds[np.argsort(bounds[:, 0])]

    def episode_of(f):
        return int(su._episode_of_frame(bounds, f))

    first = np.asarray([r["frame"] for r in rows], np.int64)
    frames = np.unique((first[:, None] + np.arange(T)[None]).reshape(-1))
    paths = [str(ds.training_root / f"episode_{f:07d}.npz") for f in frames]
    print(f"[prepare] rows {len(rows)} (train {len(train_ids)}, dev {len(dev_ids)}); "
          f"frames to read {len(frames)}", flush=True)
    with Pool(a.workers) as p:
        low = p.map(_read_low, paths, chunksize=256)
    rel = np.stack([x[0] for x in low])
    obs = np.stack([x[1] for x in low])
    pos = np.searchsorted(frames, first[:, None] + np.arange(T)[None])
    act = rel[pos]
    obs0 = obs[pos[:, 0]]
    arm, grip = act[..., :6], act[..., 6]
    if np.abs(arm).max() > 1 + 1e-6 or not np.isin(grip, (-1.0, 1.0)).all():
        raise SystemExit(f"rel_actions outside the codec range: arm max {np.abs(arm).max()}, "
                         f"gripper values {np.unique(grip)[:6]}")
    s18 = km.state18(obs0)
    tr = np.asarray(sorted(train_ids), np.int64)
    dv = np.asarray(sorted(dev_ids), np.int64)
    mean = s18[tr][:, km.NORM_IDX].astype(np.float64).mean(0)
    std = s18[tr][:, km.NORM_IDX].astype(np.float64).std(0) + 1e-6
    episode = np.asarray([episode_of(f) for f in first], np.int64)
    task = np.asarray([r["task"] for r in rows])
    text = np.asarray([r["text"] for r in rows])
    val = np.sort(np.asarray(ct.balanced_pick(rows, list(dv), episode_of, VAL_N, VAL_SEED), np.int64))

    shards = sorted(glob.glob(os.path.join(a.teacher, "teacher_*.npz")))
    tz = [dict(np.load(p)) for p in shards]
    t_rows = np.concatenate([z["row"] for z in tz]).astype(np.int64)
    t_tgt = np.concatenate([z["executed"] for z in tz]).astype(np.float32)
    if not np.isin(t_rows, tr).all() or len(np.unique(t_rows)) != len(t_rows):
        raise SystemExit("teacher rows are not unique train rows")
    if not (np.array_equal(np.concatenate([z["frame"] for z in tz]), first[t_rows])):
        raise SystemExit("teacher frames != row frames")
    tmeta = [json.load(open(p.replace(".npz", ".json"))) for p in shards]
    if {m["source_ckpt_sha256"] for m in tmeta} != {a.ckpt_sha256}:
        raise SystemExit("teacher cache comes from another source checkpoint")

    os.makedirs(a.out, exist_ok=True)
    out = os.path.join(a.out, "prep.npz")
    np.savez(out, frame=first, task=task, text=text, episode=episode, act=act, obs0=obs0,
             state18=s18, train_rows=tr, dev_rows=dv, val_rows=val, state_mean=mean.astype(np.float32),
             state_std=std.astype(np.float32), L=-np.ones(6, np.float32), U=np.ones(6, np.float32),
             pos_offset=np.full(len(rows), PO, np.int64), valid=np.ones((len(rows), T), np.float32),
             teacher_rows=t_rows, teacher_target=t_tgt)
    rep = dict(kind="calvin_k21_prepare", T=T, pos_offset=PO, out=dict(path=out, sha256=sha256(out)),
               dataset_root=os.path.abspath(a.dataset_root), frame_root=str(ds.training_root),
               split=split, n_rows=len(rows),
               n_train=len(tr), n_dev=len(dv), n_val=len(val), val_seed=VAL_SEED,
               val_tasks=len(set(task[val])), val_episodes=sorted(set(episode[val].tolist())),
               state18_norm_idx=km.NORM_IDX, state_mean=mean.tolist(), state_std=std.tolist(),
               teacher=dict(dir=os.path.abspath(a.teacher), shards=[os.path.basename(p) for p in shards],
                            sha256={os.path.basename(p): sha256(p) for p in shards}, n=len(t_rows),
                            target="executed (clip, gripper sign)"),
               bar=dict(ckpt=os.path.abspath(a.ckpt), ckpt_sha256=a.ckpt_sha256,
                        config=os.path.abspath(a.config), codec=os.path.abspath(a.codec)),
               targets="expert: rel_actions of the 30 window frames (BAR training target); "
                       "teacher: BAR executed chunk")
    rep["prep_id"] = hashlib.sha1(json.dumps(dict(out=rep["out"]["sha256"], teacher=rep["teacher"]["sha256"],
                                                  bar=rep["bar"]), sort_keys=True).encode()).hexdigest()
    json.dump(rep, open(os.path.join(a.out, "prep.json"), "w"), indent=1)
    print(f"[prepare] wrote {out}: val {len(val)} rows over {rep['val_tasks']} tasks, teacher {len(t_rows)}; "
          f"prep_id {rep['prep_id']}", flush=True)
    return 0


def load_prepared(prep_dir, require_teacher=True):
    rep = json.load(open(os.path.join(prep_dir, "prep.json")))
    path = rep["out"]["path"]
    if sha256(path) != rep["out"]["sha256"]:
        raise SystemExit("prep.npz changed after prepare")
    D = dict(np.load(path, allow_pickle=False))
    D["prep_report"] = rep
    D["frame_root"] = rep["frame_root"]
    if require_teacher:
        for name, want in rep["teacher"]["sha256"].items():
            if sha256(os.path.join(rep["teacher"]["dir"], name)) != want:
                raise SystemExit(f"teacher shard {name} changed after prepare")
    return D


def load_bar(device, D, dtype="bfloat16"):
    """The pinned BAR source (Lightning checkpoint, step 10000) and its processor, frozen."""
    import torch
    import calvin_common as cc
    sr_eval, _ = cc.load_eval_modules()
    from utils import prompt_template
    from utils.vla_tokenizer import VisionLanguageActionProcessor
    b = D["prep_report"]["bar"]
    cfg = sr_eval.OmegaConf.load(b["config"])
    codec_manifest = sr_eval.resolve_train_codec(cfg, b["codec"])
    dt = getattr(torch, dtype)
    model, proc, step = sr_eval._load_bar_from_lightning(
        cfg_path=b["config"], ckpt_path=b["ckpt"], device=device, dtype=dt,
        vla_processor_cls=VisionLanguageActionProcessor, codec_manifest=codec_manifest)
    model.eval()
    for p in model.parameters():
        p.requires_grad_(False)
    return dict(model=model, proc=proc, step=step, prompt_template=prompt_template, dtype=dt)


def _frame_images(root, frame):
    with np.load(os.path.join(root, f"episode_{int(frame):07d}.npz"), allow_pickle=False) as z:
        return np.asarray(z["rgb_static"]), np.asarray(z["rgb_gripper"])


def prompt_batch(bar, frames_root, rows, D):
    from PIL import Image
    proc, pt = bar["proc"], bar["prompt_template"]
    imgs = list(_POOL.map(lambda f: _frame_images(frames_root, f), D["frame"][rows]))
    texts, images = [], []
    for (s, g), r in zip(imgs, rows):
        msg = pt(np.asarray(D["obs0"][r], np.float32), None, str(D["text"][r]), mode="discrete",
                 action_vocab_size=VOCAB, action_token_len=TOKEN_LEN)
        texts.append(proc.apply_chat_template([msg], add_generation_prompt=True)[0])
        images.append([Image.fromarray(s.astype(np.uint8, copy=False)),
                       Image.fromarray(g.astype(np.uint8, copy=False))])
    return proc(text=texts, images=images, return_tensors="pt", padding=True, padding_side="left")


def make_batch(D, rows, bar, dev, teacher_idx=None):
    """rows - dataset rows; teacher_idx - indices into the teacher set (then rows must equal its
    rows; targets are the teacher's, all 30 positions valid)."""
    import torch
    rows = np.asarray(rows)
    if teacher_idx is not None and not np.array_equal(D["teacher_rows"][np.asarray(teacher_idx)], rows):
        raise SystemExit("batch rows != teacher rows")
    b = prompt_batch(bar, D["frame_root"], rows, D)
    batch = {}
    for k, v in b.items():
        if torch.is_tensor(v):
            v = v.to(dev)
            batch[k] = v.to(bar["dtype"]) if v.is_floating_point() else v
    po = torch.as_tensor(D["pos_offset"][rows], device=dev)
    st = torch.as_tensor(D["state18"][rows], device=dev)
    if teacher_idx is None:
        tgt = torch.as_tensor(D["act"][rows], device=dev)
        val = torch.as_tensor(D["valid"][rows], device=dev)
    else:
        tgt = torch.as_tensor(D["teacher_target"][np.asarray(teacher_idx)], device=dev)
        val = torch.ones(tgt.shape[:2], device=dev)
    return batch, po, st, tgt, val


def main():
    p = argparse.ArgumentParser()
    p.add_argument("mode", choices=("prepare",))
    p.add_argument("--dataset-root", required=True)
    p.add_argument("--teacher", required=True)
    p.add_argument("--ckpt", required=True)
    p.add_argument("--ckpt-sha256", required=True)
    p.add_argument("--config", required=True)
    p.add_argument("--codec", required=True)
    p.add_argument("--workers", type=int, default=16)
    p.add_argument("--out", required=True)
    return main_prepare(p.parse_args())


if __name__ == "__main__":
    sys.exit(main())
