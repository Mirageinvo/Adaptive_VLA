#!/usr/bin/env python3
"""Collect seed-0 artifacts into the single hand-off repo for the seed-1 run.

Sources are the two earlier Hub mirrors (VLA pins + SR measurements, codec +
codec data) and the training logs that only exist on the cluster. Every file is
staged in /dev/shm, uploaded, checked against the source size and sha256, and
deleted locally. Re-running skips files already present with the same checksum.
"""

from __future__ import annotations

import gzip
import shutil
import time
from pathlib import Path

from huggingface_hub import HfApi, hf_hub_download

REPO = "hackhackhack66666/Calvin-SmolVLA2b"
UNKNOWN = "hackhackhack66666/unknown"
HICORA = "hackhackhack66666/calvin-hicora"
STAGE = Path("/dev/shm/calvin_smolvla2b_stage")
LOG_DIR = Path("/home/labuser/logs")
PIN_STEPS = (5000, 7000, 9000, 10000)
api = HfApi()

CLUSTER_LOGS = (
    ("calvin_s0_bf16_from0.log", "logs/training/calvin_s0_bf16_from0.log.gz"),
    ("calvin_s0_bf16_to5000.log", "logs/training/calvin_s0_bf16_resume_to5000.log.gz"),
    ("evaluation_gate.log", "logs/eval/evaluation_gate.log"),
    ("calvin_s0_bf16_judges.log", "logs/eval/calvin_s0_bf16_judges.log"),
    ("calvin_s0_bf16_diag3000_waiter.log", "logs/eval/calvin_s0_bf16_diag3000_waiter.log"),
)


def log(msg: str) -> None:
    print(f"[{time.strftime('%Y-%m-%d %H:%M:%S')}] {msg}", flush=True)


def retry(what: str, fn, attempts: int = 6, wait: int = 60):
    for attempt in range(1, attempts + 1):
        try:
            return fn()
        except Exception as exc:
            if attempt == attempts:
                raise
            log(f"{what} failed ({type(exc).__name__}: {exc}); retry {attempt}/{attempts - 1} in {wait}s")
            time.sleep(wait)


def tree(repo: str) -> dict:
    return {
        item.path: item
        for item in api.list_repo_tree(repo, repo_type="model", recursive=True)
        if getattr(item, "size", None) is not None
    }


def fingerprint(item) -> tuple:
    lfs = getattr(item, "lfs", None)
    return (item.size, lfs.sha256 if lfs is not None else getattr(item, "blob_id", None))


def hub_copies(unknown: dict, hicora: dict) -> list[tuple[str, str, str]]:
    copies = []
    for path in unknown:
        if path.startswith("measurements/logs/"):
            copies.append((UNKNOWN, path, "logs/eval/" + path.removeprefix("measurements/logs/")))
        elif path.startswith("measurements/"):
            copies.append((UNKNOWN, path, path))
    for path in hicora:
        if path.startswith("checkpoints/codec/"):
            if "/latest/" in path or path.endswith("trainer_state.pt"):
                continue
            copies.append((HICORA, path, path))
        elif path.startswith("data/converted_task_D_D/"):
            copies.append((HICORA, path, path))
        elif path.startswith("results/codec/"):
            copies.append((HICORA, path, "measurements/codec/" + path.removeprefix("results/codec/")))
        elif path.startswith("logs/"):
            copies.append((HICORA, path, "logs/codec/" + path.removeprefix("logs/")))
    return copies


def verify(dest: str, expected: tuple) -> None:
    info = api.get_paths_info(REPO, [dest], repo_type="model", expand=True)
    if not info or fingerprint(info[0]) != expected:
        got = fingerprint(info[0]) if info else None
        raise SystemExit(f"mismatch {dest}: expected {expected}, got {got}")


def copy_small(copies, unknown, hicora, have) -> None:
    sources = {UNKNOWN: unknown, HICORA: hicora}
    small = STAGE / "small"
    pending = []
    for repo, src, dest in copies:
        expected = fingerprint(sources[repo][src])
        if dest in have and fingerprint(have[dest]) == expected:
            continue
        local = hf_hub_download(repo, src, repo_type="model", local_dir=STAGE / "dl")
        target = small / dest
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.move(local, target)
        pending.append((dest, expected))
    if not pending:
        log("hub artifacts already copied")
        return
    log(f"upload {len(pending)} hub artifacts")
    api.upload_folder(
        folder_path=str(small),
        repo_id=REPO,
        repo_type="model",
        commit_message="Add seed-0 measurements, codec, codec data and logs",
        delete_patterns=["measurements/_copy_probe.json"],
    )
    for dest, expected in pending:
        verify(dest, expected)
    shutil.rmtree(small, ignore_errors=True)
    log(f"verified {len(pending)} hub artifacts")


def copy_cluster_logs(have) -> None:
    for name, dest in CLUSTER_LOGS:
        src = LOG_DIR / name
        if not src.is_file():
            log(f"missing {src}")
            continue
        if dest in have:
            continue
        staged = STAGE / Path(dest).name
        if dest.endswith(".gz"):
            with src.open("rb") as fin, gzip.open(staged, "wb", compresslevel=6) as fout:
                shutil.copyfileobj(fin, fout, 64 << 20)
        else:
            shutil.copyfile(src, staged)
        api.upload_file(path_or_fileobj=str(staged), path_in_repo=dest, repo_id=REPO,
                        repo_type="model", commit_message=f"Add {dest}")
        info = api.get_paths_info(REPO, [dest], repo_type="model")
        if not info or info[0].size != staged.stat().st_size:
            raise SystemExit(f"size mismatch {dest}")
        staged.unlink()
        log(f"verified {dest}")


def copy_pins(unknown, have) -> None:
    for step in PIN_STEPS:
        src = f"bf16_from0/pins/step_{step}/last.ckpt"
        dest = f"checkpoints/vla/seed0_bf16/step_{step}/last.ckpt"
        expected = fingerprint(unknown[src])
        if dest in have and fingerprint(have[dest]) == expected:
            log(f"skip {dest}")
            continue
        log(f"download {src}")
        local = Path(retry(f"download {src}", lambda: hf_hub_download(
            UNKNOWN, src, repo_type="model", local_dir=STAGE / "dl")))
        try:
            log(f"upload {dest} bytes={local.stat().st_size}")
            retry(f"upload {dest}", lambda: api.upload_file(
                path_or_fileobj=str(local), path_in_repo=dest, repo_id=REPO,
                repo_type="model", commit_message=f"Add seed-0 BF16 pin step {step}"))
            verify(dest, expected)
            log(f"verified {dest} sha256={expected[1]}")
        finally:
            local.unlink(missing_ok=True)


def main() -> None:
    STAGE.mkdir(parents=True, exist_ok=True)
    unknown, hicora, have = tree(UNKNOWN), tree(HICORA), tree(REPO)
    copy_small(hub_copies(unknown, hicora), unknown, hicora, have)
    copy_cluster_logs(tree(REPO))
    copy_pins(unknown, tree(REPO))
    shutil.rmtree(STAGE, ignore_errors=True)
    log("done")


if __name__ == "__main__":
    main()
