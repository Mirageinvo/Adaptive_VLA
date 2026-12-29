"""Durable training state at completed validation boundaries."""

from contextlib import contextmanager
import fcntl
import json
import os
from pathlib import Path
import random
from tempfile import NamedTemporaryFile

import torch

from .data import sha256_file


@contextmanager
def training_directory(path, *, resume):
    """Take an exclusive run lock before preparing models or touching checkpoints."""
    if resume:
        if not path.is_dir():
            raise FileNotFoundError(f"Resume directory does not exist: {path}")
    else:
        path.mkdir(parents=True, exist_ok=False)
    with (path / ".trainer.lock").open("ab") as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError as error:
            raise RuntimeError(f"Another trainer owns {path}") from error
        if resume:
            # An interrupted serialization leaves temporary files, while the committed
            # state can still be read. Remove only temporary files made by these writers.
            for parent, pattern in ((path, ".training_state.pt.*"), (path, ".bar_last.pt.*"),
                                    (path, ".tree_*_last.pt.*"), (path / "best", ".*.pt.*")):
                for pending in parent.glob(pattern):
                    pending.unlink()
        yield


def _sync_directory(path):
    fd = os.open(path, os.O_RDONLY | os.O_DIRECTORY)
    try:
        os.fsync(fd)
    finally:
        os.close(fd)


def _atomic_write(path, write):
    path.parent.mkdir(parents=True, exist_ok=True)
    with NamedTemporaryFile(mode="wb", dir=path.parent, prefix=f".{path.name}.", delete=False) as stream:
        temporary = Path(stream.name)
        try:
            write(stream)
            stream.flush()
            os.fsync(stream.fileno())
            stream.close()
            os.replace(temporary, path)
            _sync_directory(path.parent)
        finally:
            temporary.unlink(missing_ok=True)


def atomic_json(path, value):
    blob = (json.dumps(value, indent=2, ensure_ascii=False, allow_nan=False) + "\n").encode("utf-8")
    _atomic_write(path, lambda stream: stream.write(blob))


def verify_config(path, config, *, resume):
    if resume and path.is_file():
        saved = json.loads(path.read_text())
        if saved != config:
            difference = sorted(key for key in saved.keys() | config.keys() if saved.get(key) != config.get(key))
            raise ValueError(f"Resume configuration changed: {', '.join(difference)}")
    elif resume and (path.parent / "training_state.pt").exists():
        raise ValueError("Missing frozen configuration for resume checkpoint")
    else:
        atomic_json(path, config)
    return sha256_file(path)


def _parameters(model, names):
    state = dict(model.named_parameters())
    return {key: state[key] for key in names}


def model_weights(model, names):
    return {key: value.detach().cpu() for key, value in _parameters(model, names).items()}


@torch.no_grad()
def restore_weights(model, names, weights):
    parameters = _parameters(model, names)
    if weights.keys() != parameters.keys():
        raise ValueError("Checkpoint parameter names changed")
    for key, target in parameters.items():
        source = weights[key]
        if source.shape != target.shape or source.dtype != target.dtype:
            raise ValueError(f"Checkpoint parameter metadata changed for {key}")
        target.copy_(source)


def save_best(root, stage, step, model, names):
    path = root / "best" / f"{stage}_{step:06d}.pt"
    save_weights(path, model, names)
    return {"file": str(path.relative_to(root)), "sha256": sha256_file(path)}


def save_weights(path, model, names):
    _atomic_write(path, lambda stream: torch.save(model_weights(model, names), stream))


def best_path(root, best):
    path = root / best["file"]
    if sha256_file(path) != best["sha256"]:
        raise ValueError(f"Best checkpoint SHA-256 mismatch: {path}")
    return path


def publish_weights(source, destination):
    """Publish an existing durable weight file without writing a second copy."""
    if destination.exists() and os.path.samefile(source, destination):
        return
    pending = destination.with_name(f".{destination.name}.link")
    pending.unlink(missing_ok=True)
    os.link(source, pending)
    os.replace(pending, destination)
    _sync_directory(destination.parent)


def save_training_state(root, config_sha, progress, model, names, optimizer, sampler, device):
    state = dict(format_version=1, config_sha256=config_sha, progress=progress,
                 weights=model_weights(model, names), optimizer=optimizer.state_dict(),
                 sampler=sampler.bit_generator.state, python_rng=random.getstate(),
                 cpu_rng=torch.get_rng_state(),
                 cuda_rng=torch.cuda.get_rng_state(device) if device.type == "cuda" else None)
    _atomic_write(root / "training_state.pt", lambda stream: torch.save(state, stream))


def load_training_state(root, config_sha):
    path = root / "training_state.pt"
    if not path.is_file():
        return None
    state = torch.load(path, map_location="cpu", weights_only=True)
    if state.get("format_version") != 1 or state.get("config_sha256") != config_sha:
        raise ValueError("Resume state belongs to another configuration or checkpoint format")
    return state


def restore_training_state(state, model, names, optimizer, sampler, device):
    restore_weights(model, names, state["weights"])
    optimizer.load_state_dict(state["optimizer"])
    sampler.bit_generator.state = state["sampler"]
    random.setstate(state["python_rng"])
    torch.set_rng_state(state["cpu_rng"])
    if device.type == "cuda":
        torch.cuda.set_rng_state(state["cuda_rng"], device)


def validation_state(validation):
    return dict(best=validation.best, best_step=validation.best_step,
                reference=validation.reference, stale=validation.stale)


def restore_validation(validation, state):
    validation.best = state["best"]
    validation.best_step = state["best_step"]
    validation.reference = state["reference"]
    validation.stale = state["stale"]


def release_superseded_best(root, previous, current):
    """Remove a superseded best file only after its replacement state is durable."""
    if previous and previous != current:
        (root / previous["file"]).unlink(missing_ok=True)
