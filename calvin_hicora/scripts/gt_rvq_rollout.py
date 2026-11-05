#!/usr/bin/env python3
"""Ground-truth action replay vs RVQ encode/decode on CALVIN validation chains.

Replaces the VLA with the recorded relative-action chunk. Each replan takes
30 dataset actions at the demonstration frame, optionally round-trips them
through the frozen RVQ, and executes the first H steps. The simulator is not
reset between those steps. A gap between two language segments is replayed
the same way so the next subtask starts from the continued state.

Chains are non-overlapping language segments from official validation/, not
the 512 radar windows. Radar windows are not 5-task chains.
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
from hulc_reduced_sr_eval import (  # noqa: E402
    EP_LEN,
    _build_env,
    _build_task_oracle,
    _discretize_gripper,
    _repo_paths,
    resolve_train_codec,
)

CHUNK = 30


def _episode_of(bounds: np.ndarray, frame: int) -> int:
    episode = int(np.searchsorted(bounds[:, 0], frame, side="right") - 1)
    if episode < 0 or episode >= len(bounds):
        return -1
    if int(bounds[episode, 0]) <= int(frame) <= int(bounds[episode, 1]):
        return episode
    return -1


def _load_segments(split_root: Path) -> tuple[np.ndarray, list[dict]]:
    bounds = np.load(split_root / "ep_start_end_ids.npy").astype(np.int64)
    bounds = bounds[np.argsort(bounds[:, 0])]
    ann = np.load(split_root / "lang_annotations" / "auto_lang_ann.npy", allow_pickle=True).item()
    indx = np.asarray(ann["info"]["indx"], dtype=np.int64)
    tasks = list(ann["language"]["task"])
    texts = list(ann["language"]["ann"])
    order = np.argsort(indx[:, 0], kind="stable")
    segments = []
    for i in order.tolist():
        start, end = int(indx[i, 0]), int(indx[i, 1])
        segments.append(
            {
                "start": start,
                "end": end,
                "task": str(tasks[i]),
                "text": str(texts[i]),
                "episode": _episode_of(bounds, start),
            }
        )
    return bounds, segments


def _build_chains(segments: list[dict], *, max_gap: int) -> list[list[dict]]:
    chains: list[list[dict]] = []
    current: list[dict] = []
    for seg in segments:
        if seg["episode"] < 0 or seg["end"] <= seg["start"]:
            if len(current) >= 2:
                chains.append(current)
            current = []
            continue
        if not current:
            current = [seg]
            continue
        prev = current[-1]
        gap = seg["start"] - prev["end"]
        if prev["episode"] == seg["episode"] and 0 <= gap <= max_gap:
            current.append(seg)
            if len(current) == 5:
                chains.append(current)
                current = []
        else:
            if len(current) >= 2:
                chains.append(current)
            current = [seg]
    if len(current) >= 2:
        chains.append(current)
    return chains


class _ActionCache:
    def __init__(self, root: Path):
        self.root = root
        self._cache: dict[int, np.ndarray | None] = {}

    def get(self, frame: int) -> np.ndarray | None:
        if frame not in self._cache:
            path = self.root / f"episode_{frame:07d}.npz"
            if not path.is_file():
                self._cache[frame] = None
            else:
                with np.load(path) as blob:
                    self._cache[frame] = np.asarray(blob["rel_actions"], dtype=np.float32)
        return self._cache[frame]

    def chunk(self, start: int) -> np.ndarray:
        rows = []
        for frame in range(start, start + CHUNK):
            action = self.get(frame)
            if action is None:
                pad = np.zeros(7, dtype=np.float32)
                pad[6] = -1.0
                rows.append(pad)
            else:
                rows.append(action)
        return np.stack(rows, axis=0)

    def state(self, frame: int) -> tuple[np.ndarray, np.ndarray]:
        path = self.root / f"episode_{frame:07d}.npz"
        with np.load(path) as blob:
            return (
                np.asarray(blob["robot_obs"], dtype=np.float64),
                np.asarray(blob["scene_obs"], dtype=np.float64),
            )


def _roundtrip(codec, chunk: np.ndarray) -> np.ndarray:
    tokens = codec.encode(chunk[None].astype(np.float32))
    decoded = codec.decode(tokens)[0]
    arr = np.asarray(decoded, dtype=np.float32)
    if arr.ndim == 3:
        arr = arr[0]
    if arr.shape[0] < CHUNK or arr.shape[-1] < 7:
        raise RuntimeError(f"decoded action shape {arr.shape}")
    return _discretize_gripper(arr[:CHUNK, :7])


def _step_env(env, action: np.ndarray):
    step_out = env.step(np.asarray(action, dtype=np.float64))
    if len(step_out) == 4:
        _obs, _r, _done, info = step_out
    else:
        _obs, _r, _term, _trunc, info = step_out
    return info


def _play_until(env, actions: np.ndarray, *, oracle, start_info, task: str | None, steps_left: int) -> tuple[bool, int]:
    """Execute the whole horizon. Oracle success does not end the chunk early."""
    used = 0
    hit = False
    for action in actions:
        if used >= steps_left:
            break
        info = _step_env(env, action)
        used += 1
        if task is not None and not hit:
            found = oracle.get_task_info_for_set(start_info, info, {task})
            hit = len(found) > 0
    return hit, used


def _rollout_chain(env, oracle, cache, codec, chain: list[dict], mode: str, horizon: int, mae: dict) -> int:
    robot_obs, scene_obs = cache.state(chain[0]["start"])
    env.reset(robot_obs=robot_obs, scene_obs=scene_obs)
    score = 0
    cursor = chain[0]["start"]
    for seg_i, seg in enumerate(chain):
        if seg["start"] > cursor:
            gap_left = seg["start"] - cursor
            while gap_left > 0:
                raw = cache.chunk(cursor)
                executed = raw if mode == "raw" else _roundtrip(codec, raw)
                n = min(horizon, gap_left)
                _accumulate_mae(mae, raw[:n], executed[:n])
                _play_until(env, executed[:n], oracle=oracle, start_info=None, task=None, steps_left=n)
                cursor += n
                gap_left -= n
        start_info = env.get_info()
        remaining = seg["end"] - cursor
        steps_budget = EP_LEN
        succeeded = False
        while remaining > 0 and steps_budget > 0:
            raw = cache.chunk(cursor)
            executed = raw if mode == "raw" else _roundtrip(codec, raw)
            n = min(horizon, remaining, steps_budget)
            _accumulate_mae(mae, raw[:n], executed[:n])
            _hit, used = _play_until(
                env,
                executed[:n],
                oracle=oracle,
                start_info=start_info,
                task=None if succeeded else seg["task"],
                steps_left=n,
            )
            succeeded = succeeded or _hit
            cursor += used
            remaining -= used
            steps_budget -= used
            if used < n:
                break
        if not succeeded:
            return score
        score += 1
        if seg_i + 1 < len(chain) and cursor > chain[seg_i + 1]["start"]:
            return score
    return score


def _accumulate_mae(mae: dict, raw: np.ndarray, executed: np.ndarray) -> None:
    err = np.abs(executed.astype(np.float64) - raw.astype(np.float64))
    mae["sum"] += err.sum(axis=0)
    mae["n"] += err.shape[0]


def _rates(scores: list[int]) -> dict:
    n = max(len(scores), 1)
    return {f"SR{k}": float(np.mean([s >= k for s in scores])) for k in range(1, 6)} | {
        "avg_len": float(np.mean(scores)) if scores else 0.0,
        "n": len(scores),
    }


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset", type=Path, required=True)
    parser.add_argument("--codec", default="")
    parser.add_argument("--n-chains", type=int, default=20)
    parser.add_argument("--horizon", type=int, default=12)
    parser.add_argument("--max-gap", type=int, default=30)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--split", choices=("validation",), default="validation")
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--device", default="cuda:0")
    args = parser.parse_args()

    hicora, actioncodec = _repo_paths()
    if str(actioncodec) not in sys.path:
        sys.path.insert(0, str(actioncodec))
    import actioncodec as _actioncodec  # noqa: F401
    from transformers import AutoModel

    split_root = args.dataset / args.split
    bounds, segments = _load_segments(split_root)
    chains = _build_chains(segments, max_gap=args.max_gap)
    if len(chains) < args.n_chains:
        raise SystemExit(f"only {len(chains)} chains with max_gap={args.max_gap}")
    pick = np.random.default_rng(args.seed).choice(len(chains), size=args.n_chains, replace=False)
    pick.sort()
    chosen = [chains[int(i)] for i in pick]
    print(
        f"[gt] split={split_root} episodes={len(bounds)} segments={len(segments)} "
        f"chains={len(chains)} using={args.n_chains} horizon={args.horizon} seed={args.seed}",
        flush=True,
    )

    codec_manifest = resolve_train_codec(_load_cfg(actioncodec), args.codec)
    device = torch.device(args.device if torch.cuda.is_available() else "cpu")
    print(f"[gt] codec_before_load path={codec_manifest['resolved_dir']} device={device}", flush=True)
    codec = AutoModel.from_pretrained(codec_manifest["resolved_dir"], trust_remote_code=True)
    codec = codec.to(device).eval()

    env = _build_env(hicora, args.dataset)
    oracle = _build_task_oracle(hicora)
    cache = _ActionCache(split_root)
    report = {
        "split": str(split_root),
        "n_chains": args.n_chains,
        "horizon": args.horizon,
        "chunk": CHUNK,
        "max_gap": args.max_gap,
        "seed": args.seed,
        "ep_len": EP_LEN,
        "codec": codec_manifest,
        "note": (
            "Official validation language segments with a non-negative gap of at most "
            "max_gap frames. Not the radar dev windows."
        ),
        "modes": {},
    }
    t0 = time.perf_counter()
    for mode in ("raw", "rvq"):
        scores = []
        mae = {"sum": np.zeros(7, dtype=np.float64), "n": 0}
        mode_t = time.perf_counter()
        details = []
        for i, chain in enumerate(chosen):
            score = _rollout_chain(env, oracle, cache, codec, chain, mode, args.horizon, mae)
            scores.append(score)
            details.append(
                {
                    "chain_index": int(pick[i]),
                    "tasks": [seg["task"] for seg in chain],
                    "spans": [[seg["start"], seg["end"]] for seg in chain],
                    "score": score,
                }
            )
            rates = _rates(scores)
            print(
                f"[gt:{mode}] {i + 1}/{args.n_chains} score={score}/{len(chain)} "
                f"SR1={100 * rates['SR1']:.1f}% SR2={100 * rates['SR2']:.1f}% "
                f"avg={rates['avg_len']:.2f}",
                flush=True,
            )
        per_dim = (mae["sum"] / max(mae["n"], 1)).tolist()
        report["modes"][mode] = {
            **_rates(scores),
            "scores": scores,
            "chains": details,
            "mae_per_dim": per_dim,
            "mae_steps": int(mae["n"]),
            "wall_sec": time.perf_counter() - mode_t,
        }
        print(
            f"[gt:{mode}] done SR1={report['modes'][mode]['SR1']:.3f} "
            f"SR2={report['modes'][mode]['SR2']:.3f} "
            f"avg={report['modes'][mode]['avg_len']:.3f} "
            f"mae={['%.4f' % v for v in per_dim]}",
            flush=True,
        )
    report["wall_sec"] = time.perf_counter() - t0
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(report, indent=2))
    print(f"[gt] wrote {args.out}", flush=True)
    env.close()
    return 0


def _load_cfg(actioncodec: Path):
    from omegaconf import OmegaConf

    return OmegaConf.load(actioncodec / "config" / "train" / "bar_calvin_restart_s0_h100_1gpu.yaml")


if __name__ == "__main__":
    raise SystemExit(main())
