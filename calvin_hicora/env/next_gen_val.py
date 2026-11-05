"""Stage-5 validation skeleton for CALVIN BAR-VLA training (NOT wired into train_vla.py yet).

Fixes the three defects found in the Stage-3 production runs (2026-09-30 audit):

1. **Leaky val split.** `create_dataloaders` random-splits 30-frame *windows*; every val
   window has a train neighbour sharing 29/30 actions. Here the unit of splitting is the
   CALVIN recording episode (`ep_start_end_ids.npy`: contiguous Franka manipulation
   sessions), windows never cross episode boundaries, and disjointness is asserted.
2. **Uninformative metric.** `val/l1_dist` = raw L1 of decoded vs GT over 30x7 with no
   clipping; a zero predictor scores 0.27 while the model logs 2.8-3.1. Here: teacher-forced
   token CE / acc@1 (comparable to train) + decoded MAE per component after clipping to the
   env action range, + gripper sign accuracy.
3. **Val cadence.** `val_check_interval=1000` counts *micro*-batches; with
   accumulate_grad_batches=128 validation fired every ~8 optimizer steps. Here validation is
   triggered strictly every `every_n_optimizer_steps` (default 1000) optimizer steps.

Refs: CALVIN benchmark (arXiv:2112.03227), step-matched analysis protocol (arXiv:2602.15397).
"""
from __future__ import annotations

import json
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Dict, Iterable, List, Optional, Sequence, Tuple

import numpy as np
import torch

# --------------------------------------------------------------------------------------
# 1. Episode-disjoint dev split
# --------------------------------------------------------------------------------------

# CALVIN rel_actions: xyz in [-1,1], euler-rot in [-1,1], gripper in {-1, 1}.
ACTION_LOW = np.array([-1.0] * 7, dtype=np.float32)
ACTION_HIGH = np.array([1.0] * 7, dtype=np.float32)
COMPONENTS = {"pos": slice(0, 3), "rot": slice(3, 6), "grip": slice(6, 7)}


@dataclass
class SplitManifest:
    training_root: str
    split_seed: int
    dev_fraction: float
    chunk_length: int
    n_episodes: int
    dev_episodes: List[int]
    train_episodes: List[int]
    n_train_windows: int
    n_dev_windows: int
    format_version: int = 3
    note: str = "episode-disjoint; windows never cross ep_start_end_ids boundaries"

    def dump(self, path: Path) -> None:
        path.write_text(json.dumps(asdict(self), indent=2))


def load_episode_bounds(training_root: Path) -> np.ndarray:
    """[E,2] inclusive (start,end) frame ids of CALVIN recording episodes."""
    p = training_root / "ep_start_end_ids.npy"
    bounds = np.load(p).astype(np.int64)
    assert bounds.ndim == 2 and bounds.shape[1] == 2, bounds.shape
    order = np.argsort(bounds[:, 0])
    bounds = bounds[order]
    assert (bounds[1:, 0] > bounds[:-1, 1]).all(), "episodes must not overlap"
    return bounds


def language_windows(training_root: Path, chunk_length: int) -> List[Tuple[int, int, str]]:
    """(start_frame, annotation_idx, text) for every chunk window inside a language segment,
    identical enumeration to CalvinDToDDataset so train-side sampling stays unchanged."""
    ann = np.load(training_root / "lang_annotations" / "auto_lang_ann.npy", allow_pickle=True).item()
    texts = list(ann["language"]["ann"])
    idx = np.asarray(ann["info"]["indx"], dtype=np.int64)
    out = []
    for a, (s, e) in enumerate(idx):
        for f in range(int(s), int(e) - chunk_length + 2):
            out.append((f, a, texts[a]))
    return out


def episode_of_frame(bounds: np.ndarray, frame: int) -> int:
    e = int(np.searchsorted(bounds[:, 0], frame, side="right") - 1)
    assert 0 <= e < len(bounds) and bounds[e, 0] <= frame <= bounds[e, 1], (frame, e)
    return e


def build_episode_disjoint_split(
    training_root: Path,
    *,
    chunk_length: int = 30,
    dev_fraction: float = 0.05,
    split_seed: int = 0,
    min_dev_windows: int = 512,
) -> Tuple[List[int], List[int], SplitManifest]:
    """Return (train_window_ids, dev_window_ids, manifest) over `language_windows` order.

    Whole recording episodes go to dev (scene-stratification TODO once scene ids are
    exposed); windows that would cross an episode boundary are dropped from both sides.
    """
    bounds = load_episode_bounds(training_root)
    windows = language_windows(training_root, chunk_length)
    rng = np.random.default_rng(split_seed)
    n_ep = len(bounds)
    n_dev = max(1, int(round(dev_fraction * n_ep)))
    dev_eps = set(rng.choice(n_ep, size=n_dev, replace=False).tolist())

    train_ids, dev_ids = [], []
    for wid, (start, _a, _t) in enumerate(windows):
        e0 = episode_of_frame(bounds, start)
        e1 = episode_of_frame(bounds, start + chunk_length - 1)
        if e0 != e1:
            continue                                   # crosses a session boundary
        (dev_ids if e0 in dev_eps else train_ids).append(wid)

    assert_disjoint(windows, train_ids, dev_ids, chunk_length)
    if len(dev_ids) < min_dev_windows:
        raise RuntimeError(f"dev too small: {len(dev_ids)} < {min_dev_windows}; raise dev_fraction")
    manifest = SplitManifest(
        training_root=str(training_root), split_seed=split_seed, dev_fraction=dev_fraction,
        chunk_length=chunk_length, n_episodes=n_ep, dev_episodes=sorted(dev_eps),
        train_episodes=sorted(set(range(n_ep)) - dev_eps),
        n_train_windows=len(train_ids), n_dev_windows=len(dev_ids),
    )
    return train_ids, dev_ids, manifest


def assert_disjoint(windows, train_ids: Sequence[int], dev_ids: Sequence[int], chunk_length: int) -> None:
    """No frame may be covered by both a train window and a dev window."""
    train_frames = np.zeros(0, dtype=np.int64)
    starts = np.array([windows[i][0] for i in train_ids], dtype=np.int64)
    dev_starts = np.array([windows[i][0] for i in dev_ids], dtype=np.int64)
    if len(starts) == 0 or len(dev_starts) == 0:
        return
    starts.sort()
    for s in dev_starts:                       # any train start within (s-L, s+L) overlaps
        lo = np.searchsorted(starts, s - chunk_length + 1)
        hi = np.searchsorted(starts, s + chunk_length - 1, side="right")
        if hi > lo:
            raise AssertionError(f"dev window @{s} overlaps train window @{starts[lo]}")


# --------------------------------------------------------------------------------------
# 2. Metrics: clipped decoded MAE per component + token-level CE/acc
# --------------------------------------------------------------------------------------

@dataclass
class DecodedActionMetrics:
    mae_pos: float
    mae_rot: float
    mae_grip: float
    mae_all: float
    grip_sign_acc: float
    zero_predictor_mae_all: float          # trivial baseline on the same batch
    frac_clipped: float                    # how often the decoder left the env range

    def as_log_dict(self, prefix: str = "dev") -> Dict[str, float]:
        return {f"{prefix}/{k}": float(v) for k, v in asdict(self).items()}


def clipped_decoded_mae(pred: torch.Tensor, target: torch.Tensor) -> DecodedActionMetrics:
    """pred/target [B,T,7] in env units. Clips pred to the env action box first."""
    low = torch.as_tensor(ACTION_LOW, device=pred.device)
    high = torch.as_tensor(ACTION_HIGH, device=pred.device)
    clipped = pred.clamp(low, high)
    frac_clipped = (clipped != pred).float().mean().item()
    err = (clipped - target).abs()
    grip_sign = ((clipped[..., 6] >= 0) == (target[..., 6] >= 0)).float().mean().item()
    return DecodedActionMetrics(
        mae_pos=err[..., COMPONENTS["pos"]].mean().item(),
        mae_rot=err[..., COMPONENTS["rot"]].mean().item(),
        mae_grip=err[..., COMPONENTS["grip"]].mean().item(),
        mae_all=err.mean().item(),
        grip_sign_acc=grip_sign,
        zero_predictor_mae_all=target.abs().mean().item(),
        frac_clipped=frac_clipped,
    )


@torch.no_grad()
def token_metrics(logits: torch.Tensor, action_tokens: torch.Tensor) -> Dict[str, float]:
    """Teacher-forced CE / acc@1 on the dev set: directly comparable to train/loss, acc/acc@1.
    logits [B,K,V], action_tokens [B,K]."""
    ce = torch.nn.functional.cross_entropy(logits.flatten(0, 1).float(), action_tokens.flatten())
    acc = (logits.argmax(-1) == action_tokens).float().mean()
    seq_exact = (logits.argmax(-1) == action_tokens).all(-1).float().mean()
    return {"dev/token_ce": ce.item(), "dev/token_acc1": acc.item(), "dev/seq_exact": seq_exact.item()}


# --------------------------------------------------------------------------------------
# 3. Validation strictly every N *optimizer* steps
# --------------------------------------------------------------------------------------

try:
    import lightning as L
    from lightning.pytorch.callbacks import Callback
except Exception:  # pragma: no cover - skeleton must import without Lightning
    L = None
    Callback = object  # type: ignore[misc,assignment]


class OptimizerStepValidation(Callback):
    """Run the dev pass exactly when `trainer.global_step` crosses a multiple of
    `every_n_optimizer_steps` (global_step counts optimizer steps, not micro-batches).

    Wiring (Stage-5): construct the Trainer with `val_check_interval=None`,
    `check_val_every_n_epoch=None` and `limit_val_batches=0` so Lightning's own cadence is
    disabled, and let this callback own validation. The LightningModule must implement
    `dev_step(batch) -> (logits, action_tokens, pred_actions, gt_actions)`.
    """

    def __init__(self, dev_loader, every_n_optimizer_steps: int = 1000, max_batches: Optional[int] = None):
        super().__init__()
        assert every_n_optimizer_steps >= 1
        self.dev_loader = dev_loader
        self.every = int(every_n_optimizer_steps)
        self.max_batches = max_batches
        self._last_done = -1

    def on_train_batch_end(self, trainer, pl_module, outputs, batch, batch_idx) -> None:  # noqa: D401
        gs = int(trainer.global_step)
        if gs == 0 or gs % self.every or gs == self._last_done:
            return
        self._last_done = gs
        self._run_dev(trainer, pl_module, gs)

    @torch.no_grad()
    def _run_dev(self, trainer, pl_module, gs: int) -> None:
        was_training = pl_module.training
        pl_module.eval()
        preds, gts, tok = [], [], []
        for i, batch in enumerate(self.dev_loader):
            if self.max_batches is not None and i >= self.max_batches:
                break
            logits, action_tokens, pred_actions, gt_actions = pl_module.dev_step(batch)
            tok.append(token_metrics(logits, action_tokens))
            preds.append(pred_actions.float().cpu())
            gts.append(gt_actions.float().cpu())
        dec = clipped_decoded_mae(torch.cat(preds), torch.cat(gts))
        log = {k: float(np.mean([t[k] for t in tok])) for k in tok[0]}
        log.update(dec.as_log_dict("dev"))
        log["dev/optimizer_step"] = float(gs)
        pl_module.log_dict(log, on_step=True, on_epoch=False, sync_dist=True, rank_zero_only=True)
        if trainer.is_global_zero:
            print(f"[dev @ step {gs}] " + " ".join(f"{k.split('/')[1]}={v:.4f}" for k, v in log.items()), flush=True)
        if was_training:
            pl_module.train()


# --------------------------------------------------------------------------------------
# CLI: build + inspect the split without training
# --------------------------------------------------------------------------------------

if __name__ == "__main__":
    import argparse

    ap = argparse.ArgumentParser()
    ap.add_argument("--training-root", required=True)
    ap.add_argument("--chunk-length", type=int, default=30)
    ap.add_argument("--dev-fraction", type=float, default=0.05)
    ap.add_argument("--split-seed", type=int, default=0)
    ap.add_argument("--out", default="")
    a = ap.parse_args()
    tr, dv, m = build_episode_disjoint_split(
        Path(a.training_root), chunk_length=a.chunk_length,
        dev_fraction=a.dev_fraction, split_seed=a.split_seed)
    print(json.dumps({k: v for k, v in asdict(m).items() if "episodes" not in k}, indent=2))
    if a.out:
        m.dump(Path(a.out))
