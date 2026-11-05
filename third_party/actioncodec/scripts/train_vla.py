"""
Unified VLA Training Script

Supports four training strategies:
- ar: Auto-Regressive (Identity) - uses AutoModelForImageTextToText
- bar: Blockwise Auto-Regressive - uses SmolVLABlockwiseAR
- pd: Parallel Decoding - uses SmolVLAParallelDecoding
- ki: Knowledge Isolation - uses SmolVLAKnowledgeIsolation

Usage:
    python train_vla.py --config config/train/ar.yaml
    python train_vla.py --config config/train/bar.yaml
    python train_vla.py --config config/train/pd.yaml
    python train_vla.py --config config/train/ki.yaml
"""

import gc
import json
import os
import sys
from typing import Any

# Add project root to path for imports
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.append("/home/dzb/github/libero")

import lightning as L
import numpy as np
import torch
import torch.distributed as dist
from lightning.pytorch.callbacks import Callback, LearningRateMonitor
from omegaconf import OmegaConf
from peft import LoraConfig, get_peft_model
from torch.distributed.fsdp import FullyShardedDataParallel as FSDP
from torch.distributed.fsdp import StateDictType
from torch.distributed.fsdp.api import (
    FullOptimStateDictConfig,
    FullStateDictConfig,
    ShardedOptimStateDictConfig,
    ShardedStateDictConfig,
)
from torch.distributed.fsdp.sharded_grad_scaler import ShardedGradScaler
from torch.utils.data import DataLoader, IterableDataset
import shutil
from pathlib import Path

import actioncodec  # noqa: F401 - ensure actioncodec is registered
from utils import (
    VLADataCollator,  # noqa: F401
    VLDataCollator,  # noqa: F401
    create_dataloaders,
    dict_apply,
    get_cfg,
    get_obj_from_str,
    seed_everything,
)
from utils.vla_tokenizer import VisionLanguageActionProcessor


DEBUG_OVERFIT_STEPS = int(os.environ.get("DEBUG_OVERFIT_STEPS", "80"))
DEBUG_GRAD_MIN_NORM = 1e-5
DEBUG_FINAL_LOSS_RATIO = 0.20
DEBUG_FINAL_LOSS_MAX = 0.15
# Short VRAM-profile runs (e.g. 5–10 steps) only need Grad/FSDP gates.
DEBUG_OVERFIT_SKIP_PLATEAU = os.environ.get("DEBUG_OVERFIT_SKIP_PLATEAU", "").lower() in {
    "1",
    "true",
    "yes",
} or DEBUG_OVERFIT_STEPS < 20


def _log_scalar(module: L.LightningModule, name: str, value: Any, **kwargs) -> None:
    """Log a Python float only — never retain autograd graph references."""
    if torch.is_tensor(value):
        value = float(value.detach().float().cpu().item())
    else:
        value = float(value)
    module.log(name, value, **kwargs)


class CudaMemoryHygiene(Callback):
    """Periodic CUDA cache flush + dense allocated/reserved probe.

    aicenter4 HAMI/vGPU root cause (repeated production OOMs):
    - Steady train plateau is only ~39.5 GiB *allocated*, but the caching
      allocator *reserves* 50→76 GiB across a long 2.2B fit.
    - HAMI then rejects a tiny malloc at the device cap
      (``Device 0 OOM … / 85520809984``) while PyTorch still reports tens of
      GiB "free" inside its cache — classic reserved/fragmentation OOM, not
      "model does not fit".
    - AdamW ``foreach=True`` (PyTorch default) needs a large contiguous slab
      on every opt step / ckpt restore and is the spike that dies first.

    Mitigations live here + launch env (HAMI soft-cap 72 GiB, Adam
    ``foreach=False``, ``set_per_process_memory_fraction``): flush reserved
    cache aggressively so nvidia-smi never rides the HAMI wall.
    """

    def __init__(
        self,
        every_n_steps: int = 25,
        *,
        reserved_flush_gib: float = 44.0,
        slack_flush_gib: float = 4.0,
        always_flush_before_optim: bool = True,
    ) -> None:
        super().__init__()
        self.every_n_steps = max(1, int(every_n_steps))
        self.reserved_flush_gib = float(reserved_flush_gib)
        self.slack_flush_gib = float(slack_flush_gib)
        self.always_flush_before_optim = bool(always_flush_before_optim)

    @staticmethod
    def _probe(tag: str, step: int) -> tuple[float, float]:
        if not torch.cuda.is_available():
            return 0.0, 0.0
        allocated = torch.cuda.memory_allocated() / (1024**3)
        reserved = torch.cuda.memory_reserved() / (1024**3)
        print(
            f"[VRAM] {tag} step={step} allocated={allocated:.2f}GiB "
            f"reserved={reserved:.2f}GiB slack={reserved - allocated:.2f}GiB",
            flush=True,
        )
        return allocated, reserved

    @staticmethod
    def _flush(tag: str, step: int) -> None:
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.synchronize()
            torch.cuda.empty_cache()
        CudaMemoryHygiene._probe(tag, step)

    def on_train_batch_end(
        self,
        trainer: L.Trainer,
        pl_module: L.LightningModule,
        outputs: Any,
        batch: Any,
        batch_idx: int,
    ) -> None:
        step = int(trainer.global_step)
        if step <= 0:
            return
        # Probe only on optimizer boundaries (global_step advances), not every
        # accumulate microbatch — otherwise step=1 spam floods the log.
        accum = int(getattr(trainer, "accumulate_grad_batches", 1) or 1)
        if ((batch_idx + 1) % accum) != 0:
            return
        allocated, reserved = (0.0, 0.0)
        if step <= 8 or step % self.every_n_steps == 0:
            allocated, reserved = self._probe("train", step)
        elif torch.cuda.is_available():
            allocated = torch.cuda.memory_allocated() / (1024**3)
            reserved = torch.cuda.memory_reserved() / (1024**3)
        need_flush = step % self.every_n_steps == 0 or (
            reserved >= self.reserved_flush_gib
            or (reserved - allocated) >= self.slack_flush_gib
        )
        if need_flush:
            self._flush("empty_cache", step)

    def on_validation_end(self, trainer: L.Trainer, pl_module: L.LightningModule) -> None:
        step = int(trainer.global_step)
        self._flush("val_end", step)

    def on_before_optimizer_step(self, trainer: L.Trainer, pl_module: L.LightningModule, optimizer) -> None:
        step = int(trainer.global_step)
        if not torch.cuda.is_available():
            return
        allocated = torch.cuda.memory_allocated() / (1024**3)
        reserved = torch.cuda.memory_reserved() / (1024**3)
        # Always reclaim before Adam: foreach/fused kernels + GradScaler
        # unscale are the alloc spikes that hit HAMI with "N GiB free" lies.
        if self.always_flush_before_optim or step <= 3 or (
            reserved >= self.reserved_flush_gib
            or (reserved - allocated) >= self.slack_flush_gib
        ):
            if step <= 3:
                self._probe("pre_optim", step)
            self._flush("pre_optim_flush", step)

    def on_fit_start(self, trainer: L.Trainer, pl_module: L.LightningModule) -> None:
        # Resume restores Adam state right after this; drop any load-time
        # fragmentation before the first opt step.
        self._flush("fit_start", int(trainer.global_step))


class RollingDiskCheckpoint(Callback):
    """Disk-bounded checkpoints: only ``latest/`` + ``best/`` (transient backup).

    Forbidden: unbounded ``epoch-step`` trees. Every periodic save atomically
    rotates ``latest`` → ``latest_backup``, writes a fresh ``latest``, then
    deletes the backup so on-disk footprint stays at most one rolling snapshot
    plus one best (backup exists only during the write window).

    Save contract:
    - world_size > 1 + FSDP: ``SHARDED_STATE_DICT`` + ``dist_cp.FileSystemWriter``.
    - world_size == 1 (native / no FSDP): plain Lightning ``save_checkpoint`` /
      CPU-side ``torch.save`` — no ``dist.barrier()``, no collective gather.
    """

    LATEST = "latest"
    BACKUP = "latest_backup"
    BEST = "best"
    STAGING = ".latest_staging"
    BEST_STAGING = ".best_staging"
    CKPT_NAME = "last.ckpt"
    SHARD_DIRNAME = "sharded"

    def __init__(
        self,
        root: str | Path,
        *,
        every_n_train_steps: int = 1000,
        monitor: str | None = "val/l1_dist",
        mode: str = "min",
        best_score: float | None = None,
    ) -> None:
        super().__init__()
        if every_n_train_steps < 1:
            raise ValueError("every_n_train_steps must be >= 1")
        if mode not in {"min", "max"}:
            raise ValueError(f"mode must be min|max, got {mode!r}")
        self.root = Path(root).expanduser().resolve()
        self.every_n_train_steps = int(every_n_train_steps)
        self.monitor = monitor
        self.mode = mode
        self.best_score: float | None = best_score
        self._last_rolled_step = -1
        self._last_best_step = -1

    def setup(self, trainer: L.Trainer, pl_module: L.LightningModule, stage: str) -> None:
        if trainer.is_global_zero:
            self.root.mkdir(parents=True, exist_ok=True)

    @staticmethod
    def _world_size() -> int:
        if dist.is_available() and dist.is_initialized():
            return int(dist.get_world_size())
        return 1

    @staticmethod
    def _sync() -> None:
        """Collective barrier only when a real multi-rank group exists."""
        if dist.is_available() and dist.is_initialized() and dist.get_world_size() > 1:
            dist.barrier()

    @staticmethod
    def _fsdp_root(trainer: L.Trainer) -> torch.nn.Module | None:
        candidates = [trainer.model, getattr(trainer.strategy, "model", None)]
        for mod in candidates:
            if mod is None:
                continue
            if isinstance(mod, FSDP):
                return mod
            for child in mod.modules():
                if isinstance(child, FSDP):
                    return child
        return None

    @staticmethod
    def _release_cuda() -> None:
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.synchronize()
            torch.cuda.empty_cache()

    def _save_native_cpu(self, trainer: L.Trainer, dest_dir: Path) -> None:
        """Single-GPU atomic checkpoint: state_dict → CPU RAM → torch.save."""
        ckpt_path = dest_dir / self.CKPT_NAME
        # Lightning packs model + optimizer + loops; keep that contract so
        # ``trainer.fit(ckpt_path=...)`` resumes cleanly. Force a CPU copy of
        # tensors inside the dump by letting Lightning serialize after empty_cache.
        self._release_cuda()
        trainer.save_checkpoint(str(ckpt_path))
        # Mirror a compact native payload alongside for ops/debug (same file is
        # the Lightning blob; log confirms native single-rank path).
        print(
            f"[RollingCheckpoint] native single-GPU save → {ckpt_path} "
            f"(world_size={self._world_size()}, no dist.barrier)",
            flush=True,
        )

    def _save_checkpoint(self, trainer: L.Trainer, dest_dir: Path) -> None:
        self._release_cuda()
        if trainer.is_global_zero:
            if dest_dir.exists():
                shutil.rmtree(dest_dir)
            dest_dir.mkdir(parents=True, exist_ok=True)
        self._sync()

        ws = self._world_size()
        fsdp_mod = self._fsdp_root(trainer)
        if fsdp_mod is not None and ws > 1:
            self._save_sharded_dist_cp(trainer, fsdp_mod, dest_dir)
        else:
            self._save_native_cpu(trainer, dest_dir)

        self._sync()
        self._release_cuda()

    def _save_sharded_dist_cp(
        self, trainer: L.Trainer, fsdp_mod: FSDP, dest_dir: Path
    ) -> None:
        import torch.distributed.checkpoint as dist_cp

        shard_dir = dest_dir / self.SHARD_DIRNAME
        if trainer.is_global_zero:
            shard_dir.mkdir(parents=True, exist_ok=True)
        self._sync()

        sharded_cfg = ShardedStateDictConfig(offload_to_cpu=True)
        sharded_optim_cfg = ShardedOptimStateDictConfig(offload_to_cpu=True)
        with FSDP.state_dict_type(
            fsdp_mod, StateDictType.SHARDED_STATE_DICT, sharded_cfg, sharded_optim_cfg
        ):
            state_dict = {
                "model": fsdp_mod.state_dict(),
                "global_step": int(trainer.global_step),
            }
            dist_cp.save(
                state_dict=state_dict,
                storage_writer=dist_cp.FileSystemWriter(str(shard_dir)),
            )
        if trainer.is_global_zero:
            torch.save(
                {
                    "format": "fsdp_sharded_dist_cp",
                    "global_step": int(trainer.global_step),
                    "shard_dirname": self.SHARD_DIRNAME,
                },
                dest_dir / self.CKPT_NAME,
            )
        print(
            f"[RollingCheckpoint] SHARDED_STATE_DICT + FileSystemWriter → {shard_dir} "
            f"(world_size={self._world_size()})",
            flush=True,
        )

    def on_train_batch_end(
        self,
        trainer: L.Trainer,
        pl_module: L.LightningModule,
        outputs: Any,
        batch: Any,
        batch_idx: int,
    ) -> None:
        step = int(trainer.global_step)
        if step <= 0 or step % self.every_n_train_steps != 0:
            return
        if step == self._last_rolled_step:
            return
        if step == self._last_best_step:
            self._last_rolled_step = step
            print(
                f"[RollingCheckpoint] skip latest roll at step={step} "
                f"(best already saved this step)",
                flush=True,
            )
            return
        self._last_rolled_step = step
        self._atomic_roll(trainer, tag=f"step={step}")

    def on_validation_end(self, trainer: L.Trainer, pl_module: L.LightningModule) -> None:
        if self.monitor is None or trainer.sanity_checking:
            return
        metrics = trainer.callback_metrics
        if self.monitor not in metrics:
            return
        score = float(metrics[self.monitor].detach().cpu())
        improved = (
            self.best_score is None
            or (self.mode == "min" and score < self.best_score)
            or (self.mode == "max" and score > self.best_score)
        )
        if not improved:
            return
        self.best_score = score
        self._last_best_step = int(trainer.global_step)
        self._save_best(trainer, score=score)

    def _atomic_roll(self, trainer: L.Trainer, *, tag: str) -> None:
        staging_dir = self.root / self.STAGING
        latest_dir = self.root / self.LATEST
        backup_dir = self.root / self.BACKUP

        self._save_checkpoint(trainer, staging_dir)

        if not trainer.is_global_zero:
            return

        if latest_dir.exists():
            if backup_dir.exists():
                shutil.rmtree(backup_dir)
            latest_dir.rename(backup_dir)
        staging_dir.rename(latest_dir)
        # Match codec rolling contract: backup is only a write-window safety net.
        # Keeping it permanently doubles disk (~+30 GiB/seed) on aicenter4.
        if backup_dir.exists():
            shutil.rmtree(backup_dir)
        print(
            f"[RollingCheckpoint] rotated {tag} → {latest_dir} "
            f"(backup_cleared=True)",
            flush=True,
        )

    def _save_best(self, trainer: L.Trainer, *, score: float) -> None:
        best_dir = self.root / self.BEST
        staging = self.root / self.BEST_STAGING

        self._save_checkpoint(trainer, staging)

        if not trainer.is_global_zero:
            return

        if best_dir.exists():
            shutil.rmtree(best_dir)
        staging.rename(best_dir)
        print(
            f"[RollingCheckpoint] best/ monitor={self.monitor} score={score:.6g} "
            f"(cpu_offload/sharded)",
            flush=True,
        )


class TeacherForcedRadar(Callback):
    """Token CE and accuracy on fixed train and dev windows.

    Runs every N optimizer steps. Does not call generate(), does not write
    best/, and does not stop the run. Dev windows are episode-held-out.
    """

    def __init__(
        self,
        train_loader,
        dev_loader,
        *,
        every_n_optimizer_steps: int,
        log_path: str | Path,
    ) -> None:
        super().__init__()
        if every_n_optimizer_steps < 1:
            raise ValueError("every_n_optimizer_steps must be >= 1")
        self.train_loader = train_loader
        self.dev_loader = dev_loader
        self.every = int(every_n_optimizer_steps)
        self.log_path = Path(log_path)
        self._last_done = -1
        self._last_seen = -1

    def on_train_batch_end(
        self,
        trainer: L.Trainer,
        pl_module: L.LightningModule,
        outputs: Any,
        batch: Any,
        batch_idx: int,
    ) -> None:
        step = int(trainer.global_step)
        if step <= 0 or step == self._last_seen:
            return
        self._last_seen = step
        if trainer.is_global_zero:
            print(f"[calvin] optimizer_step={step}", flush=True)
        if step % self.every != 0 or step == self._last_done:
            return
        self._last_done = step
        if not trainer.is_global_zero:
            return
        self._run(pl_module, step)

    @torch.no_grad()
    def _run(self, pl_module: L.LightningModule, step: int) -> None:
        was_training = pl_module.training
        pl_module.eval()
        try:
            train_ce, train_acc, train_pos, train_finite_logits = self._mean(
                pl_module, self.train_loader
            )
            dev_ce, dev_acc, dev_pos, dev_finite_logits = self._mean(
                pl_module, self.dev_loader
            )
        finally:
            if was_training:
                pl_module.train()
        finite_logits = bool(train_finite_logits and dev_finite_logits)
        finite_parameters, n_parameters = _finite_parameter_count(pl_module)
        finite_grad_norm = _finite_grads(pl_module)
        row = {
            "optimizer_step": step,
            "train/token_ce": train_ce,
            "train/token_acc1": train_acc,
            "dev/token_ce": dev_ce,
            "dev/token_acc1": dev_acc,
            "train/acc_by_position": train_pos,
            "dev/acc_by_position": dev_pos,
            "finite_loss": bool(np.isfinite(train_ce) and np.isfinite(dev_ce)),
            "finite_logits": bool(finite_logits),
            "finite_parameters": finite_parameters,
            "n_parameters_scanned": n_parameters,
            "skipped_optimizer_steps": int(getattr(pl_module, "_skipped_optimizer_steps", 0)),
            "scaler_scale": getattr(pl_module, "_last_scaler_scale", None),
            "finite_grad_norm": finite_grad_norm,
        }
        self.log_path.parent.mkdir(parents=True, exist_ok=True)
        with self.log_path.open("a") as handle:
            handle.write(json.dumps(row) + "\n")
        print(
            f"[radar @ step {step}] train_ce={train_ce:.4f} train_acc={train_acc:.4f} "
            f"dev_ce={dev_ce:.4f} dev_acc={dev_acc:.4f}",
            flush=True,
        )

    def _mean(self, pl_module: L.LightningModule, loader) -> tuple[float, float, list[float], bool]:
        ces: list[float] = []
        accs: list[float] = []
        pos_sum: torch.Tensor | None = None
        pos_count = 0
        finite_logits = True
        for batch in loader:
            ce, acc, acc_by_pos, logits_ok = pl_module.bar_teacher_forced(batch)
            ces.append(float(ce))
            accs.append(float(acc))
            finite_logits = finite_logits and bool(logits_ok)
            if pos_sum is None:
                pos_sum = acc_by_pos.detach().float().cpu().clone()
            else:
                pos_sum = pos_sum + acc_by_pos.detach().float().cpu()
            pos_count += 1
        if not ces or pos_sum is None:
            raise RuntimeError("teacher-forced radar loader is empty")
        pos = (pos_sum / pos_count).tolist()
        return float(np.mean(ces)), float(np.mean(accs)), [float(x) for x in pos], finite_logits


def _finite_grads(pl_module: L.LightningModule) -> bool | None:
    """None when the optimizer has already cleared grads, which is the usual radar point."""
    seen = False
    for param in pl_module.parameters():
        if param.grad is None:
            continue
        seen = True
        if not torch.isfinite(param.grad.detach()).all():
            return False
    return True if seen else None


def _finite_parameter_count(pl_module: L.LightningModule) -> tuple[bool, int]:
    ok = True
    seen = 0
    for param in pl_module.parameters():
        seen += 1
        if not torch.isfinite(param.detach()).all():
            ok = False
            break
    return ok, seen


def _floating_nonfinite_keys(tree: dict) -> list[str]:
    bad = []
    for key, value in tree.items():
        if torch.is_tensor(value) and value.is_floating_point() and not torch.isfinite(value).all():
            bad.append(str(key))
    return bad


def _finite_span(value: torch.Tensor) -> dict[str, float | int | bool]:
    flat = value.detach().float().reshape(-1)
    finite = torch.isfinite(flat)
    n_bad = int((~finite).sum().item()) if flat.numel() else 0
    out: dict[str, float | int | bool] = {
        "numel": int(flat.numel()),
        "n_nonfinite": n_bad,
        "finite": n_bad == 0,
    }
    if int(finite.sum().item()) > 0:
        kept = flat[finite]
        out["min"] = float(kept.min().item())
        out["max"] = float(kept.max().item())
    return out


def _clone_batch(value: Any) -> Any:
    """Clone a collated CPU batch so training_step may mutate it safely."""
    if torch.is_tensor(value):
        return value.clone()
    if isinstance(value, dict):
        return {key: _clone_batch(item) for key, item in value.items()}
    if isinstance(value, list):
        return [_clone_batch(item) for item in value]
    if isinstance(value, tuple):
        return tuple(_clone_batch(item) for item in value)
    return value


class _RepeatedBatchDataset(IterableDataset):
    """Yield byte-identical clones of one already-collated real batch."""

    def __init__(self, batch: dict[str, Any], repeats: int) -> None:
        super().__init__()
        self.batch = _clone_batch(batch)
        self.repeats = int(repeats)

    def __iter__(self):
        for _ in range(self.repeats):
            yield _clone_batch(self.batch)

    def __len__(self) -> int:
        return self.repeats


def make_debug_overfit_loader(
    source: DataLoader,
    *,
    optimizer_steps: int,
    accumulate_grad_batches: int,
) -> DataLoader:
    """Materialize one *real collated* batch and repeat it exactly.

    Caching happens after dataset I/O, image augmentation, tokenization, and
    collation. Consequently input_ids, pixel_values, and actions are identical
    on every micro-step, rather than merely referring to the same sample index.
    """
    if not bool(getattr(source, "_calvin_real_rgb_cache", False)):
        raise RuntimeError(
            "--debug-overfit is a production gate and refuses synthetic/Libero "
            "data. Set CALVIN_DATA_ROOT (or DATASET.root) to the completed "
            "clean task_D_D RGB cache."
        )
    try:
        real_batch = next(iter(source))
    except StopIteration as exc:
        raise RuntimeError("debug-overfit source dataloader is empty") from exc
    required = {"input_ids", "pixel_values", "action"}
    missing = required.difference(real_batch)
    if missing:
        raise RuntimeError(
            f"debug-overfit requires a real VLA batch with {sorted(required)}; "
            f"missing={sorted(missing)}"
        )
    print(
        "[Debug Overfit][Data] cached one real collated batch from "
        f"{getattr(source, '_calvin_dataset_root', '<unknown>')}",
        flush=True,
    )
    repeats = int(optimizer_steps) * max(1, int(accumulate_grad_batches))
    return DataLoader(
        _RepeatedBatchDataset(real_batch, repeats),
        batch_size=None,
        num_workers=0,
        pin_memory=False,
    )


def _shape_tree(value: Any) -> Any:
    if torch.is_tensor(value):
        return {"shape": list(value.shape), "dtype": str(value.dtype)}
    if isinstance(value, dict):
        return {key: _shape_tree(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_shape_tree(item) for item in value]
    return type(value).__name__


def assert_bar_action_only_supervision(
    processed_batch: dict[str, Any],
    action_labels: torch.Tensor,
    *,
    token_budget: int,
    action_vocab_size: int,
) -> None:
    """Fail closed unless BAR supervision contains action codes only.

    BAR does not insert action codes into ``input_ids``. The action expert takes
    a separate ``action_labels=[B, token_budget]`` tensor. Any LM-backbone
    ``labels`` tensor (if present) must be fully masked with ``-100`` so text /
    image-placeholder tokens never contribute to the loss.
    """
    text_labels = processed_batch.get("labels", None)
    if text_labels is not None:
        if not torch.is_tensor(text_labels):
            raise AssertionError(
                "CRITICAL FAILURE: LLM labels present but not a tensor; "
                "BAR protocol forbids active text supervision."
            )
        if not torch.all(text_labels == -100):
            raise AssertionError(
                "CRITICAL FAILURE: LLM labels detected active tokens! "
                "BAR protocol forces text-supervision to be completely masked with -100."
            )
    if action_labels.ndim != 2 or action_labels.shape[-1] != int(token_budget):
        raise AssertionError(
            "CRITICAL: Violated BAR action_labels contract! "
            f"Expected [B, {token_budget}], got {tuple(action_labels.shape)}"
        )
    if action_labels.dtype != torch.long:
        raise AssertionError(f"action labels must be torch.long, got {action_labels.dtype}")
    if action_labels.numel() == 0:
        raise AssertionError("action labels are empty")
    lo = int(action_labels.min().item())
    hi = int(action_labels.max().item())
    if lo < 0 or hi >= int(action_vocab_size):
        raise AssertionError(
            f"action labels outside [0,{action_vocab_size}): min={lo}, max={hi}"
        )


def _param_component(name: str) -> str:
    """Bucket a Lightning parameter name. Embeddings are taken out of the tower they sit in."""
    if "embed" in name.lower():
        return "embeddings"
    if "vision_model" in name:
        return "vision_tower"
    if "connector" in name:
        return "projector"
    if "text_model" in name:
        return "language_model"
    if "action_expert" in name:
        return "action_expert"
    if "action_token_embedding" in name or "action_lm_head" in name or "bos_embedding" in name:
        return "action_head"
    return "other"


def _write_param_groups(module: L.LightningModule, *, decay_wd: float, path: Path) -> None:
    rows = []
    summary: dict[str, dict[str, int]] = {}
    for name, param in module.named_parameters():
        component = _param_component(name)
        if not param.requires_grad:
            group = "frozen"
            wd = None
        elif param.ndim <= 1 or name.endswith(".bias") or "norm" in name.lower():
            group = "no_decay"
            wd = 0.0
        else:
            group = "decay"
            wd = float(decay_wd)
        bucket = summary.setdefault(
            component, {"tensors": 0, "numel": 0, "decay": 0, "no_decay": 0, "frozen": 0}
        )
        bucket["tensors"] += 1
        bucket["numel"] += int(param.numel())
        bucket[group] += int(param.numel())
        rows.append(
            {
                "parameter_name": name,
                "shape": list(param.shape),
                "requires_grad": bool(param.requires_grad),
                "optimizer_group": group,
                "weight_decay": wd,
                "component": component,
            }
        )
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps({"summary": summary, "parameters": rows}, indent=2))
    print(f"[train_vla] param_groups={path} components={json.dumps(summary)}", flush=True)


class VLATrainingWrapper(L.LightningModule):
    """
    Unified VLA Training Wrapper supporting multiple strategies.

    Strategies:
    - ar: Auto-Regressive - uses prompt mask-based labels
    - bar: Blockwise Auto-Regressive - encodes action tokens with random position offset
    - pd: Parallel Decoding - encodes action tokens, standard forward
    - ki: Knowledge Isolation - uses action as labels directly
    """

    VALID_STRATEGIES = {"ar", "bar", "pd", "ki"}

    def __init__(self, cfg):
        super().__init__()
        self.cfg = cfg
        self.strategy = cfg.get("strategy", "ar")

        if self.strategy not in self.VALID_STRATEGIES:
            raise ValueError(
                f"Invalid strategy: {self.strategy}. Must be one of {self.VALID_STRATEGIES}"
            )

        self.processor = self._init_processor(cfg)
        self.model = self._init_model(cfg)
        self.debug_overfit = bool(cfg.get("debug_overfit", False))
        self._debug_shapes_checked = False
        self._debug_grad_checked = False
        self._action_only_gate_done = False
        self._debug_optimizer_losses: list[float] = []
        self._skipped_optimizer_steps = 0
        self._last_scaler_scale: float | None = None

        # may be different across different modes, 'assistant\n' for most of the cases
        self._answer_start = self.processor.tokenizer(cfg.MODEL.answer_start_token)["input_ids"]

    def _init_processor(self, cfg) -> VisionLanguageActionProcessor:
        action_processor_cls = get_obj_from_str(cfg.MODEL.action_processor._target_)
        vl_processor_cls = get_obj_from_str(cfg.MODEL.vl_processor._target_)

        action_processor = action_processor_cls.from_pretrained(**cfg.MODEL.action_processor.kwargs)
        try:
            action_processor = action_processor.to(self.device).eval()
        except Exception:
            pass
        vl_processor = vl_processor_cls.from_pretrained(**cfg.MODEL.vl_processor.kwargs)
        vl_processor.image_processor.do_image_splitting = False
        vl_processor.image_processor.do_resize = False

        return VisionLanguageActionProcessor(
            action_processor, vl_processor, **cfg.MODEL.vla_processor.kwargs
        )

    def _init_model(self, cfg):
        model_cls = get_obj_from_str(cfg.MODEL.vlm._target_)
        model = model_cls.from_pretrained(**cfg.MODEL.vlm.kwargs).train()

        # AR strategy requires resizing token embeddings
        if self.strategy == "ar":
            model.resize_token_embeddings(len(self.processor.tokenizer))

        if cfg.TRAINING.use_lora:
            peft_config = OmegaConf.to_container(cfg.TRAINING.lora_kwargs, resolve=True)
            peft_config = LoraConfig(**peft_config)
            model = get_peft_model(model, peft_config)

        self._apply_trainable_scope(model)
        return model

    def _apply_trainable_scope(self, model) -> None:
        """Freeze the pretrained VLM and train the action stack.

        The 2M action_lm_head reads a randomly initialized action expert.
        Freezing that expert would probe random features, not SmolVLM.
        `action_stack` therefore trains action_expert, the action-token
        embedding, bos_embedding, and action_lm_head.
        """
        scope = str(self.cfg.TRAINING.get("trainable", "all"))
        if scope == "all":
            return
        # action_head is the linear probe: only action_lm_head.
        # The action expert stays at random init, so a flat dev curve
        # does not by itself mean the pretrained VLM has no signal.
        # action_stack also trains that expert.
        markers_by_scope = {
            "action_head": ("action_lm_head",),
            "action_stack": (
                "action_expert",
                "action_token_embedding",
                "action_lm_head",
                "bos_embedding",
            ),
        }
        if scope not in markers_by_scope:
            raise ValueError(
                f"TRAINING.trainable must be all|action_head|action_stack, got {scope!r}"
            )
        markers = markers_by_scope[scope]
        trainable = frozen = 0
        for name, param in model.named_parameters():
            keep = any(marker in name for marker in markers)
            param.requires_grad_(keep)
            if keep:
                trainable += int(param.numel())
            else:
                frozen += int(param.numel())
        if trainable == 0:
            raise RuntimeError("action_stack scope selected no parameters")
        print(
            f"[train_vla] trainable_scope={scope} "
            f"trainable={trainable} frozen={frozen}",
            flush=True,
        )

    def train(self, mode: bool = True):
        super().train(mode)
        scope = str(self.cfg.TRAINING.get("trainable", "all"))
        if not mode or scope == "all":
            return self
        vlm = getattr(self.model, "vlm", None)
        if vlm is not None:
            vlm.eval()
        if scope == "action_head":
            expert = getattr(self.model, "action_expert", None)
            if expert is not None:
                expert.eval()
        return self

    # =========================================================================
    # Training Steps (Strategy-specific)
    # =========================================================================

    def training_step(self, batch, batch_idx=None):
        """Dispatch to strategy-specific training step."""
        self._batch_window_start = batch.pop("window_start", None)
        self._batch_window_task = batch.pop("window_task", None)
        return getattr(self, f"_training_step_{self.strategy}")(batch, batch_idx)

    def _training_step_ar(self, batch, batch_idx=None):
        """AR strategy: Prompt mask-based labels, next-token prediction."""
        del batch["action"]
        processed_batch = dict_apply(lambda x: x.to(self.device), batch)

        # Create labels with prompt masking
        labels = processed_batch["input_ids"].clone()
        answer_start_tensor = torch.tensor(self._answer_start, device=self.device, dtype=torch.long)
        unfolded_input_ids = labels.unfold(dimension=1, size=len(self._answer_start), step=1)
        matches = (unfolded_input_ids == answer_start_tensor).all(dim=2)
        match_start_indices = torch.argmax(matches.int(), dim=1)
        match_end_indices = match_start_indices + len(self._answer_start) - 1
        sequence_indices = torch.arange(labels.shape[1], device=self.device).expand(
            labels.shape[0], -1
        )
        prompt_mask = sequence_indices <= match_end_indices.unsqueeze(1)
        padding_mask = processed_batch["attention_mask"] == 0
        labels[prompt_mask | padding_mask] = -100

        outputs = self.model(
            **processed_batch,
            use_cache=False,
            output_attentions=False,
            output_hidden_states=False,
            return_dict=True,
            labels=labels,
        )
        loss = outputs.loss

        # Logging
        with torch.no_grad():
            logits_for_loss = outputs.logits[:, :-1, :]
            labels_for_loss = labels[:, 1:]
            active_loss_mask = labels_for_loss.reshape(-1) != -100
            active_logits = logits_for_loss.reshape(-1, logits_for_loss.size(-1))[active_loss_mask]
            active_labels = labels_for_loss.reshape(-1)[active_loss_mask]
            if active_labels.numel() > 0:
                acc = (
                    (active_labels.unsqueeze(1) == active_logits.topk(1, dim=-1).indices)
                    .float()
                    .mean()
                )
            else:
                acc = torch.zeros(1, device=self.device)

        _log_scalar(
            self, "acc/acc@1", acc, on_step=True, on_epoch=True, prog_bar=True, sync_dist=True
        )
        _log_scalar(
            self, "train/loss", loss, on_step=True, on_epoch=True, prog_bar=True, sync_dist=True
        )
        return loss

    def _training_step_bar(self, batch, batch_idx=None):
        """BAR strategy: Encodes action tokens, random_position_offset=True."""
        self.processor.action_processor.to(self.device, torch.float32)
        action_items = batch.pop("action")
        processed_batch = dict_apply(lambda x: x.to(self.device), batch)
        action = torch.stack(action_items, dim=0).to(device=self.device, dtype=torch.float32)

        action_tokens = torch.tensor(
            self.processor.action_processor.encode(action), device=self.device, dtype=torch.long
        )

        # Production fail-closed: every FSDP rank inspects supervision before
        # any dirty gradient can be written (first working step, step == 0).
        if int(self.global_step) == 0 and not self._action_only_gate_done:
            assert_bar_action_only_supervision(
                processed_batch,
                action_tokens,
                token_budget=int(self.cfg.MODEL.action_processor.token_len),
                action_vocab_size=int(self.cfg.MODEL.action_processor.vocab_size),
            )
            if dist.is_available() and dist.is_initialized():
                dist.barrier()
            if self.global_rank == 0:
                print(
                    "[ActionOnlyGate] PASS step=0: LM labels fully masked or absent; "
                    f"action_labels={tuple(action_tokens.shape)} "
                    f"(token_budget={int(self.cfg.MODEL.action_processor.token_len)})",
                    flush=True,
                )
                if self.debug_overfit:
                    print(
                        "[Debug Overfit][Shapes] "
                        f"inputs={_shape_tree(processed_batch)} "
                        f"labels={_shape_tree(action_tokens)}",
                        flush=True,
                    )
                    print(
                        "[Debug Overfit][Mask Check] PASS: BAR action-only "
                        "supervision invariant held on step 0.",
                        flush=True,
                    )
            self._action_only_gate_done = True
            self._debug_shapes_checked = True

        vocab = int(self.cfg.MODEL.action_processor.vocab_size)
        action_finite = bool(torch.isfinite(action).all().item())
        tokens_ok = bool(
            action_tokens.numel() > 0
            and int(action_tokens.min().item()) >= 0
            and int(action_tokens.max().item()) < vocab
        )
        input_bad = _floating_nonfinite_keys(processed_batch)
        if not action_finite or not tokens_ok or input_bad:
            self._record_nonfinite(
                batch_idx=batch_idx,
                reason="nonfinite_input" if (not action_finite or input_bad) else "action_token_range",
                action_span=_finite_span(action),
                token_min=int(action_tokens.min().item()) if action_tokens.numel() else None,
                token_max=int(action_tokens.max().item()) if action_tokens.numel() else None,
                input_bad=input_bad,
            )
            return None

        outputs = self.model(
            **processed_batch,
            return_dict=True,
            labels=action_tokens,
            # Random offsets make exact single-batch convergence nondeterministic.
            random_position_offset=not self.debug_overfit,
        )
        loss = outputs.loss
        logits = outputs.logits
        loss_finite = bool(torch.isfinite(loss.detach()).all().item())
        logits_finite = bool(torch.isfinite(logits.detach()).all().item())
        if not loss_finite or not logits_finite:
            self._record_nonfinite(
                batch_idx=batch_idx,
                reason="nonfinite_forward",
                action_span=_finite_span(action),
                token_min=int(action_tokens.min().item()),
                token_max=int(action_tokens.max().item()),
                input_bad=[],
                loss_span=_finite_span(loss.detach()),
                logits_span=_finite_span(logits),
            )
            raise RuntimeError(
                "BAR forward loss or logits are non-finite on a finite batch. "
                "Backward was not run. See nonfinite.jsonl."
            )

        with torch.no_grad():
            acc = (outputs.logits.argmax(dim=-1) == action_tokens).float().mean()

        _log_scalar(
            self, "acc/acc@1", acc, on_step=True, on_epoch=True, prog_bar=True, sync_dist=True
        )
        _log_scalar(
            self, "train/loss", loss, on_step=True, on_epoch=True, prog_bar=True, sync_dist=True
        )
        return loss

    @torch.no_grad()
    def bar_teacher_forced(self, batch) -> tuple[torch.Tensor, torch.Tensor]:
        """One teacher-forced forward. No generate(), no backward."""
        if self.strategy != "bar":
            raise RuntimeError("teacher-forced radar is implemented for strategy=bar")
        self.processor.action_processor.to(self.device, torch.float32)
        batch = _clone_batch(batch)
        batch.pop("window_start", None)
        batch.pop("window_task", None)
        action_items = batch.pop("action")
        processed_batch = dict_apply(lambda x: x.to(self.device), batch)
        action = torch.stack(action_items, dim=0).to(device=self.device, dtype=torch.float32)
        action_tokens = torch.tensor(
            self.processor.action_processor.encode(action),
            device=self.device,
            dtype=torch.long,
        )
        outputs = self.model(
            **processed_batch,
            return_dict=True,
            labels=action_tokens,
            random_position_offset=False,
        )
        correct = outputs.logits.argmax(dim=-1) == action_tokens
        acc = correct.float().mean()
        acc_by_pos = correct.float().mean(dim=0)
        logits_ok = bool(torch.isfinite(outputs.logits).all().item())
        return outputs.loss.detach(), acc.detach(), acc_by_pos.detach(), logits_ok

    def optimizer_step(self, epoch, batch_idx, optimizer, optimizer_closure=None):
        """Count a skipped update from the GradScaler scale change.

        Lightning's precision plugin calls scaler.step and scaler.update inside
        optimizer.step. A skipped step multiplies the scale by backoff_factor
        (0.5). Reading found-inf in on_before_optimizer_step missed that skip.
        """
        scaler = getattr(getattr(self.trainer, "precision_plugin", None), "scaler", None)
        before = None
        if scaler is not None:
            try:
                before = float(scaler.get_scale())
            except Exception:
                before = None
        optimizer.step(closure=optimizer_closure)
        if scaler is None or before is None:
            return
        try:
            after = float(scaler.get_scale())
        except Exception:
            return
        self._last_scaler_scale = after
        if after < before:
            self._skipped_optimizer_steps += 1
            print(
                "[calvin] scaler_skipped "
                f"global_step={int(self.trainer.global_step)} "
                f"scale {before:.0f}->{after:.0f} "
                f"skipped_optimizer_steps={self._skipped_optimizer_steps}",
                flush=True,
            )

    def _record_nonfinite(self, **payload) -> None:
        record = {
            "epoch": int(self.trainer.current_epoch) if self.trainer is not None else None,
            "global_step": int(self.trainer.global_step) if self.trainer is not None else None,
            "window_start": self._batch_window_start,
            "window_task": self._batch_window_task,
        }
        record.update(payload)
        line = json.dumps(record, default=str)
        print(f"[calvin] {line}", flush=True)
        ckpt_dir = Path(self.cfg.TRAINING.ckpt_dir)
        ckpt_dir.mkdir(parents=True, exist_ok=True)
        with (ckpt_dir / "nonfinite.jsonl").open("a") as handle:
            handle.write(line + "\n")

    def on_before_optimizer_step(self, optimizer) -> None:
        """Debug-overfit gradient check. Skipped updates are counted in optimizer_step."""
        if not self.debug_overfit:
            return
        if dist.is_available() and dist.is_initialized():
            dist.barrier()

        if not self._debug_grad_checked:
            selected_name = ""
            local_norm = torch.zeros((), device=self.device, dtype=torch.float32)
            fallback: tuple[str, torch.Tensor] | None = None
            for name, param in self.model.named_parameters():
                if not param.requires_grad or param.grad is None:
                    continue
                norm = param.grad.detach().float().norm()
                if fallback is None:
                    fallback = (name, norm)
                if "action_lm_head" in name or name.endswith("lm_head.weight"):
                    selected_name, local_norm = name, norm
                    break
            if not selected_name and fallback is not None:
                selected_name, local_norm = fallback
            if not selected_name:
                raise AssertionError("CRITICAL: no trainable parameter has a gradient")

            # FSDP gradients are sharded. MAX catches a non-zero shard while
            # still rejecting a globally detached head.
            global_norm = local_norm.clone()
            if dist.is_available() and dist.is_initialized():
                dist.all_reduce(global_norm, op=dist.ReduceOp.MAX)
            value = float(global_norm.item())
            if self.global_rank == 0:
                print(
                    f"[Grad Check] Layer: {selected_name} | "
                    f"Gradient Norm = {value:.5f}",
                    flush=True,
                )
            if not np.isfinite(value) or value <= DEBUG_GRAD_MIN_NORM:
                raise AssertionError(
                    f"CRITICAL: gradient is detached/non-finite for {selected_name}: {value}"
                )
            self._debug_grad_checked = True

        if dist.is_available() and dist.is_initialized():
            dist.barrier()

    def on_fit_start(self) -> None:
        if not self.debug_overfit:
            return
        scaler = getattr(self.trainer.precision_plugin, "scaler", None)
        if not isinstance(scaler, ShardedGradScaler):
            raise AssertionError(
                "debug-overfit requires torch.distributed.fsdp.ShardedGradScaler; "
                f"got {type(scaler).__name__}"
            )
        if self.global_rank == 0:
            print(
                "[Debug Overfit][FSDP] ShardedGradScaler active; "
                "all debug log points use dist.barrier().",
                flush=True,
            )

    def on_train_batch_end(self, outputs, batch, batch_idx) -> None:
        if not self.debug_overfit:
            return
        # global_step changes only after an optimizer step. Record one scalar
        # per optimizer step, not every accumulation micro-step.
        if outputs is None:
            return
        loss = outputs.get("loss") if isinstance(outputs, dict) else outputs
        if not torch.is_tensor(loss):
            return
        step = int(self.global_step)
        if step <= len(self._debug_optimizer_losses):
            return
        value = float(loss.detach().float().cpu().item())
        self._debug_optimizer_losses.append(value)
        if dist.is_available() and dist.is_initialized():
            dist.barrier()
        if self.global_rank == 0:
            print(
                f"[Debug Overfit] optimizer_step={step:02d}/{DEBUG_OVERFIT_STEPS} "
                f"loss={value:.8f}",
                flush=True,
            )
        if dist.is_available() and dist.is_initialized():
            dist.barrier()

    def on_train_end(self) -> None:
        if not self.debug_overfit:
            return
        losses = self._debug_optimizer_losses
        if len(losses) < DEBUG_OVERFIT_STEPS:
            raise AssertionError(
                f"debug-overfit recorded {len(losses)} optimizer losses; "
                f"expected {DEBUG_OVERFIT_STEPS}"
            )
        first, final = losses[0], losses[-1]
        increases = sum(b > a + max(1e-6, abs(a) * 1e-3) for a, b in zip(losses, losses[1:]))
        if DEBUG_OVERFIT_SKIP_PLATEAU:
            if self.global_rank == 0:
                print(
                    f"[Debug Overfit] VRAM-profile complete first={first:.8f} "
                    f"final={final:.8f} steps={len(losses)} "
                    f"(plateau assert skipped)",
                    flush=True,
                )
            return
        if (
            not np.isfinite(final)
            or final > first * DEBUG_FINAL_LOSS_RATIO
            or final > DEBUG_FINAL_LOSS_MAX
        ):
            raise AssertionError(
                f"debug-overfit plateau: first={first:.6g}, final={final:.6g}; "
                f"required final <= {DEBUG_FINAL_LOSS_RATIO:.0%} of initial "
                f"and <= {DEBUG_FINAL_LOSS_MAX}"
            )
        # Treat sub-0.1% movement as fp16 noise; all material steps must descend.
        if increases:
            raise AssertionError(
                f"debug-overfit is not monotone within fp16 tolerance: "
                f"{increases} material loss increases"
            )
        if self.global_rank == 0:
            print(
                f"[Debug Overfit] PASS first={first:.8f} final={final:.8f} "
                f"ratio={final / first:.4f} increases={increases}/{len(losses)-1}",
                flush=True,
            )

    def _training_step_pd(self, batch, batch_idx=None):
        """PD strategy: Encodes action tokens, standard forward."""
        self.processor.action_processor.to(self.device, torch.float32)
        processed_batch = dict_apply(lambda x: x.to(self.device), batch)

        action = torch.stack(batch["action"], dim=0).to(device=self.device, dtype=torch.float32)
        del batch["action"]

        action_tokens = torch.tensor(
            self.processor.action_processor.encode(action), device=self.device, dtype=torch.long
        )

        outputs = self.model(
            **processed_batch,
            use_cache=False,
            output_attentions=False,
            output_hidden_states=False,
            return_dict=True,
            labels=action_tokens,
        )
        loss = outputs.loss

        with torch.no_grad():
            acc = (outputs.logits.argmax(dim=-1) == action_tokens).float().mean()

        _log_scalar(
            self, "acc/acc@1", acc, on_step=True, on_epoch=True, prog_bar=True, sync_dist=True
        )
        _log_scalar(
            self, "train/loss", loss, on_step=True, on_epoch=True, prog_bar=True, sync_dist=True
        )
        return loss

    def _training_step_ki(self, batch, batch_idx=None):
        """KI strategy: Uses action as labels directly."""
        processed_batch = dict_apply(lambda x: x.to(self.device), batch)

        action = torch.stack(batch["action"], dim=0).to(device=self.device, dtype=self.dtype)
        del batch["action"]

        outputs = self.model(
            **processed_batch,
            use_cache=True,
            return_dict=True,
            labels=action,
        )
        loss = outputs.loss

        _log_scalar(
            self, "train/loss", loss, on_step=True, on_epoch=True, prog_bar=True, sync_dist=True
        )
        return loss

    # =========================================================================
    # Validation Steps (Strategy-specific)
    # =========================================================================

    def validation_step(self, batch, batch_idx=None):
        """Dispatch to strategy-specific validation step."""
        return getattr(self, f"_validation_step_{self.strategy}")(batch, batch_idx)

    def _validation_step_ar(self, batch, batch_idx=None):
        """AR strategy: Uses model.generate(), decodes with processor."""
        action = torch.stack(batch["action"], dim=0).to(self.device, dtype=torch.float32)
        del batch["action"]
        processed_batch = dict_apply(lambda x: x.to(self.device), batch)

        with torch.no_grad():
            outputs = self.model.generate(**processed_batch, max_new_tokens=200)

        pred_action = self.processor.batch_decode(
            outputs,
            decode_actions=True,
            actions_only=True,
            skip_special_tokens=False,
            action_processor_kwargs={"embodiment_ids": 0},
        )
        pred_action = torch.stack(
            [
                torch.zeros_like(action[0])
                if each is None
                else torch.tensor(each, device=action[0].device, dtype=torch.float32)
                for each in pred_action
            ],
            dim=0,
        ).to(self.device, dtype=torch.float32)

        loss = (action - pred_action).abs().mean()
        _log_scalar(
            self, "val/l1_dist", loss, on_step=True, on_epoch=True, prog_bar=True, sync_dist=True
        )

    def _validation_step_bar(self, batch, batch_idx=None):
        """BAR strategy: Uses model.generate() with position_offset=3."""
        self.processor.action_processor.to(self.device, torch.float32)
        processed_batch = dict_apply(lambda x: x.to(self.device), batch)

        action = torch.stack(batch["action"], dim=0).to(device=self.device, dtype=torch.float32)
        del batch["action"]

        with torch.no_grad():
            pred_action_tokens = self.model.generate(
                **processed_batch, return_dict=True, position_offset=3
            )

        pred_action = torch.tensor(
            self.processor.action_processor.decode(pred_action_tokens.tolist())[0],
            device=self.device,
            dtype=torch.float32,
        )
        loss = (action - pred_action).abs().mean()
        _log_scalar(
            self, "val/l1_dist", loss, on_step=True, on_epoch=True, prog_bar=True, sync_dist=True
        )

    def _validation_step_pd(self, batch, batch_idx=None):
        """PD strategy: Forward pass + argmax."""
        self.processor.action_processor.to(self.device, torch.float32)
        processed_batch = dict_apply(lambda x: x.to(self.device), batch)

        action = torch.stack(batch["action"], dim=0).to(device=self.device, dtype=torch.float32)
        del batch["action"]

        with torch.no_grad():
            outputs = self.model(
                **processed_batch,
                use_cache=False,
                output_attentions=False,
                output_hidden_states=False,
                return_dict=True,
            )
            pred_action_tokens = outputs.logits.argmax(dim=-1)

        pred_action = torch.tensor(
            self.processor.action_processor.decode(pred_action_tokens.tolist())[0],
            device=self.device,
            dtype=torch.float32,
        )
        loss = (action - pred_action).abs().mean()
        _log_scalar(
            self, "val/l1_dist", loss, on_step=True, on_epoch=True, prog_bar=True, sync_dist=True
        )

    def _validation_step_ki(self, batch, batch_idx=None):
        """KI strategy: Uses model.sample() with sampling_steps=10."""
        processed_batch = dict_apply(lambda x: x.to(self.device), batch)

        action = torch.stack(batch["action"], dim=0).to(device=self.device, dtype=self.dtype)
        del batch["action"]

        with torch.no_grad():
            pred_action = self.model.sample(
                **processed_batch,
                use_cache=True,
                return_dict=True,
                sampling_steps=10,
            )

        loss = (action - pred_action).abs().mean()
        _log_scalar(
            self, "val/l1_dist", loss, on_step=True, on_epoch=True, prog_bar=True, sync_dist=True
        )

    # =========================================================================
    # Optimizer Configuration (Shared)
    # =========================================================================

    def configure_optimizers(self):
        opt_kwargs = dict(OmegaConf.to_container(self.cfg.TRAINING.optimizer.kwargs, resolve=True) or {})
        # foreach Adam needs one huge contiguous workspace; under HAMI that is
        # the restore/step spike that OOMs while torch still reports free MiB.
        opt_kwargs.setdefault("foreach", False)
        opt_cls = get_obj_from_str(self.cfg.TRAINING.optimizer._target_)
        weight_decay = float(opt_kwargs.get("weight_decay", 0.0))
        # 0.05 is the stage-5 regularizer. 1e-10 production yamls stay one group.
        if weight_decay >= 1e-4:
            opt_kwargs.pop("weight_decay")
            decay, no_decay = [], []
            for name, param in self.named_parameters():
                if not param.requires_grad:
                    continue
                if param.ndim <= 1 or name.endswith(".bias") or "norm" in name.lower():
                    no_decay.append(param)
                else:
                    decay.append(param)
            optimizer = opt_cls(
                [
                    {"params": decay, "weight_decay": weight_decay},
                    {"params": no_decay, "weight_decay": 0.0},
                ],
                **opt_kwargs,
            )
            print(
                f"[train_vla] optimizer={self.cfg.TRAINING.optimizer._target_} "
                f"foreach={opt_kwargs.get('foreach')} matrix_wd={weight_decay} "
                f"decay_params={len(decay)} no_decay_params={len(no_decay)}",
                flush=True,
            )
            _write_param_groups(
                self,
                decay_wd=weight_decay,
                path=Path(self.cfg.TRAINING.ckpt_dir) / "param_groups.json",
            )
        else:
            optimizer = opt_cls(self.parameters(), **opt_kwargs)
            print(
                f"[train_vla] optimizer={self.cfg.TRAINING.optimizer._target_} "
                f"foreach={opt_kwargs.get('foreach')} fused={opt_kwargs.get('fused')}",
                flush=True,
            )

        def lr_lambda(current_step: int):
            if current_step < self.cfg.TRAINING.warmup_steps:
                start_factor = 1e-6
                return start_factor + (1.0 - start_factor) * (
                    current_step / self.cfg.TRAINING.warmup_steps
                )
            else:
                decay_steps = self.cfg.TRAINING.training_steps - self.cfg.TRAINING.warmup_steps
                current_decay_step = current_step - self.cfg.TRAINING.warmup_steps
                if decay_steps <= 0:
                    return 1e-1
                end_factor = 1e-1
                progress = min(1.0, current_decay_step / decay_steps)
                cosine_decay = 0.5 * (1 + np.cos(np.pi * progress))
                return end_factor + (1.0 - end_factor) * cosine_decay

        scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda)

        return {
            "optimizer": optimizer,
            "lr_scheduler": {
                "scheduler": scheduler,
                "interval": "step",
                "frequency": 1,
            },
        }


# =============================================================================
# Main Entry Point
# =============================================================================

def _peel_resume_arg(argv: list[str]) -> str | None:
    """Accept ``--resume PATH`` without breaking OmegaConf CLI overrides."""
    if "--resume" not in argv:
        return None
    idx = argv.index("--resume")
    if idx + 1 >= len(argv):
        raise SystemExit("--resume requires a checkpoint path")
    path = argv[idx + 1]
    del argv[idx : idx + 2]
    return path


def _seed_best_score_from_ckpt(ckpt_path: str | Path) -> float | None:
    """Recover prior best monitor so resume does not clobber a better artefact."""
    try:
        blob = torch.load(str(ckpt_path), map_location="cpu", weights_only=False)
    except Exception as exc:  # noqa: BLE001 — best-effort only
        print(f"[resume] could not peek best score from {ckpt_path}: {exc}", flush=True)
        return None
    callbacks = blob.get("callbacks") if isinstance(blob, dict) else None
    if isinstance(callbacks, dict):
        for payload in callbacks.values():
            if isinstance(payload, dict) and "best_score" in payload:
                try:
                    return float(payload["best_score"])
                except (TypeError, ValueError):
                    pass
    metrics = blob.get("callback_metrics") if isinstance(blob, dict) else None
    if isinstance(metrics, dict):
        for key in ("val/l1_dist", "val/l1_dist_epoch"):
            if key in metrics:
                val = metrics[key]
                if torch.is_tensor(val):
                    return float(val.detach().cpu().item())
                try:
                    return float(val)
                except (TypeError, ValueError):
                    pass
    return None


if __name__ == "__main__":
    resume_cli = _peel_resume_arg(sys.argv)
    cfg = get_cfg()
    resume_ckpt = resume_cli or cfg.get("resume_ckpt") or cfg.TRAINING.get("resume_ckpt")
    if resume_ckpt:
        resume_ckpt = str(Path(resume_ckpt).expanduser().resolve())
        if not Path(resume_ckpt).is_file():
            raise FileNotFoundError(f"--resume checkpoint not found: {resume_ckpt}")
        print(f"[resume] ckpt_path={resume_ckpt}", flush=True)

    run_seed = int(cfg.get("seed", cfg.TRAINING.get("seed", 0)))
    seed_everything(run_seed)
    try:
        L.seed_everything(run_seed, workers=True)
    except Exception:
        pass
    print(f"[train_vla] seed={run_seed} (DATA_SPLIT_SEED fixed for matched val)", flush=True)

    # Cap allocator before model/optim materialize so resume Adam restore
    # cannot grow reserved into the HAMI Device OOM …/85520809984 wall.
    test_mode = cfg.get("test_mode", False)
    if torch.cuda.is_available() and not test_mode:
        frac = float(os.environ.get("CUDA_MEMORY_FRACTION", "0.85"))
        try:
            torch.cuda.set_per_process_memory_fraction(frac)
            print(f"[train_vla] set_per_process_memory_fraction={frac}", flush=True)
        except RuntimeError as exc:
            print(f"[train_vla] memory_fraction skipped: {exc}", flush=True)

    training_model = VLATrainingWrapper(cfg)
    train_dataloader, val_dataloader = create_dataloaders(
        cfg, training_model.processor, training_model.strategy
    )

    # Test mode: 10 steps, no logging, no checkpoints
    debug_overfit = bool(cfg.get("debug_overfit", False))
    if debug_overfit and training_model.strategy != "bar":
        raise ValueError("--debug-overfit reliability gate is frozen for strategy=bar")

    trainer_cfg = OmegaConf.to_container(cfg.TRAINING.trainer, resolve=True)
    accumulate = int(trainer_cfg.get("accumulate_grad_batches", 1))
    if debug_overfit:
        train_dataloader = make_debug_overfit_loader(
            train_dataloader,
            optimizer_steps=DEBUG_OVERFIT_STEPS,
            accumulate_grad_batches=accumulate,
        )

    callbacks = []
    if not test_mode and not debug_overfit:
        callbacks.append(
            CudaMemoryHygiene(
                every_n_steps=25,
                reserved_flush_gib=44.0,
                slack_flush_gib=4.0,
                always_flush_before_optim=True,
            )
        )
        callbacks.append(LearningRateMonitor(logging_interval="step"))
        ckpt_interval = int(cfg.TRAINING.get("checkpoint_interval", 1000))
        monitor = cfg.TRAINING.get("checkpoint_monitor", "val/l1_dist")
        if monitor is not None:
            monitor = str(monitor)
        prior_best = None
        if monitor is not None and resume_ckpt:
            prior_best = _seed_best_score_from_ckpt(resume_ckpt)
        # latest/ only when monitor is null. best/ tracked the broken val/l1_dist.
        callbacks.append(
            RollingDiskCheckpoint(
                cfg.TRAINING.ckpt_dir,
                every_n_train_steps=ckpt_interval,
                monitor=monitor,
                mode=str(cfg.TRAINING.get("checkpoint_mode", "min")),
                best_score=prior_best,
            )
        )
        if prior_best is not None:
            print(f"[resume] seeded RollingDiskCheckpoint.best_score={prior_best}", flush=True)
        radar_train = getattr(train_dataloader, "_radar_train_loader", None)
        radar_dev = getattr(train_dataloader, "_radar_dev_loader", None)
        if radar_train is not None and radar_dev is not None:
            radar_every = int(cfg.TRAINING.get("radar_every_optimizer_steps", 1000))
            callbacks.append(
                TeacherForcedRadar(
                    radar_train,
                    radar_dev,
                    every_n_optimizer_steps=radar_every,
                    log_path=Path(cfg.TRAINING.ckpt_dir) / "radar.jsonl",
                )
            )
            manifest = getattr(train_dataloader, "_split_manifest", None)
            if manifest is not None:
                manifest_path = Path(cfg.TRAINING.ckpt_dir) / "split_manifest.json"
                manifest_path.parent.mkdir(parents=True, exist_ok=True)
                manifest_path.write_text(json.dumps(manifest, indent=2))
                print(f"[calvin-split] wrote {manifest_path}", flush=True)

    trainer_kwargs = dict(trainer_cfg)
    # Single-GPU production uses strategy=auto (native Lightning, no FSDP).
    # Multi-GPU FSDP + 16-mixed still needs ShardedGradScaler via FSDPPrecision.
    precision = str(trainer_kwargs.get("precision", ""))
    strategy = str(trainer_kwargs.get("strategy", "auto") or "auto")
    devices = trainer_kwargs.get("devices", 1)
    n_devices = len(devices) if isinstance(devices, (list, tuple)) else int(devices or 1)
    want_fsdp = "fsdp" in strategy.lower()
    if want_fsdp and n_devices <= 1:
        # Hard veto: 1-rank FSDP collectives have hung this pipeline post-ckpt.
        print(
            "[train_vla] world_size=1 → forcing strategy=auto (disable FSDP)",
            flush=True,
        )
        strategy = "auto"
        trainer_kwargs["strategy"] = "auto"
        want_fsdp = False
    use_fsdp_mixed = (
        not test_mode
        and precision in {"16-mixed", "16"}
        and want_fsdp
    )
    if want_fsdp:
        from lightning.pytorch.strategies import FSDPStrategy

        trainer_kwargs["strategy"] = FSDPStrategy(state_dict_type="full")
    if use_fsdp_mixed:
        try:
            from lightning.pytorch.plugins.precision import FSDPPrecision
        except ImportError:
            from lightning.pytorch.plugins import FSDPPrecision
        trainer_kwargs["plugins"] = [FSDPPrecision("16-mixed")]
        trainer_kwargs.pop("precision", None)
        trainer_kwargs.pop("gradient_clip_val", None)
        trainer_kwargs.pop("gradient_clip_algorithm", None)

    if debug_overfit:
        trainer_kwargs.update(
            {
                "limit_val_batches": 0,
                "num_sanity_val_steps": 0,
                "use_distributed_sampler": False,
                "deterministic": True,
                "log_every_n_steps": 1,
            }
        )
        if not use_fsdp_mixed:
            raise RuntimeError(
                "--debug-overfit requires FSDP + fp16 mixed precision so the "
                "ShardedGradScaler/barrier gate is real; got "
                f"strategy={strategy!r}, precision={precision!r}"
            )

    episode_disjoint = bool(getattr(train_dataloader, "_episode_disjoint", False))
    print(
        f"[train_vla] strategy={trainer_kwargs.get('strategy')!r} "
        f"precision={trainer_kwargs.get('precision', precision)!r} "
        f"devices={devices} episode_disjoint={episode_disjoint}",
        flush=True,
    )

    # RollingDiskCheckpoint owns saves under TRAINING.ckpt_dir.
    # Disable Lightning's default ModelCheckpoint — it was dumping ~30G
    # duplicates into lightning_logs/ and filling the PVC.
    # Episode-disjoint runs do not use Lightning validation: the old interval
    # counted microbatches and the metric was generate() L1 on train windows.
    trainer_init = dict(
        accelerator="cuda",
        max_steps=(
            DEBUG_OVERFIT_STEPS
            if debug_overfit
            else (
                10
                if test_mode
                else int(cfg.TRAINING.get("stop_after_steps") or cfg.TRAINING.training_steps)
            )
        ),
        enable_progress_bar=True,
        enable_checkpointing=False,
        callbacks=callbacks,
        logger=False if (test_mode or debug_overfit) else True,
    )
    if episode_disjoint:
        trainer_init["limit_val_batches"] = 0
        trainer_init["num_sanity_val_steps"] = 0
    else:
        trainer_init["val_check_interval"] = cfg.TRAINING.get("val_check_interval", 1000)
    trainer = L.Trainer(**trainer_init, **trainer_kwargs)

    fit_val = None if episode_disjoint else val_dataloader
    trainer.fit(
        training_model,
        train_dataloader,
        fit_val,
        ckpt_path=resume_ckpt if resume_ckpt else None,
    )
