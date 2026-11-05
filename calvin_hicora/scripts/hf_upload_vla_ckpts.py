#!/usr/bin/env python3
"""Upload pinned full VLA checkpoints (model + optimizer) to HF, verify, then free disk.

Fail-closed chain per file:
  1. sha256 + size of the local snapshot,
  2. upload via HfApi (xet) straight from the file (no git clone -> no extra disk),
  3. read back remote LFS sha256 + size,
  4. only on exact match: rm -f the snapshot hardlink.

Only paths under SNAPSHOT_ROOT are ever deleted; the training `latest/` files are never
touched (they are the resume points of the live runs).
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import sys
import time
from pathlib import Path

from huggingface_hub import HfApi

SNAPSHOT_ROOT = Path("/datasets/labuser/checkpoints/vla/hf_upload_snapshot").resolve()
REPO_ROOT = Path("/datasets/labuser/repo/Adaptive_VLA")


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        while chunk := f.read(64 << 20):
            h.update(chunk)
    return h.hexdigest()


def log(msg: str) -> None:
    print(f"[{time.strftime('%Y-%m-%d %H:%M:%S')}] {msg}", flush=True)


def remote_lfs(api: HfApi, repo: str, path_in_repo: str) -> tuple[str | None, int | None]:
    infos = api.get_paths_info(repo, [path_in_repo], repo_type="model", expand=True)
    if not infos:
        return None, None
    info = infos[0]
    lfs = getattr(info, "lfs", None)
    sha = getattr(lfs, "sha256", None) if lfs is not None else None
    return sha, getattr(info, "size", None)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--repo", default="hackhackhack66666/calvin")
    ap.add_argument("--no-delete", action="store_true")
    args = ap.parse_args()

    jobs = [
        ("production_s0/last.ckpt", "s0_step16k_full.ckpt", 16000, 0,
         "third_party/actioncodec/config/train/bar_calvin_production_s0_h100_1gpu.yaml"),
        ("production_s1/last.ckpt", "s1_step15k_full.ckpt", 15000, 1,
         "third_party/actioncodec/config/train/bar_calvin_production_s1_h100_1gpu.yaml"),
    ]
    api = HfApi()
    manifest: dict = {"repo": args.repo, "files": []}
    failed = False

    for rel, name, step, seed, cfg_rel in jobs:
        src = (SNAPSHOT_ROOT / rel).resolve()
        if SNAPSHOT_ROOT not in src.parents:
            log(f"REFUSE {src}: outside snapshot root")
            return 2
        if not src.is_file():
            log(f"SKIP {name}: {src} missing (already uploaded+deleted?)")
            continue
        size = src.stat().st_size
        log(f"{name}: sha256 of {src} ({size / 1e9:.2f} GB)...")
        local_sha = sha256_file(src)
        log(f"{name}: local sha256={local_sha}")

        r_sha, r_size = remote_lfs(api, args.repo, name)
        if r_sha == local_sha and r_size == size:
            log(f"{name}: already on HF with identical sha, skip upload")
        else:
            t0 = time.time()
            log(f"{name}: uploading...")
            api.upload_file(
                path_or_fileobj=str(src), path_in_repo=name, repo_id=args.repo,
                repo_type="model",
                commit_message=f"Add full Lightning ckpt seed{seed} step{step} (model+optimizer)",
            )
            log(f"{name}: upload done in {(time.time() - t0) / 60:.1f} min")
            r_sha, r_size = remote_lfs(api, args.repo, name)

        ok = r_sha == local_sha and r_size == size
        log(f"{name}: remote sha256={r_sha} size={r_size} -> {'MATCH' if ok else 'MISMATCH'}")
        cfg = REPO_ROOT / cfg_rel
        if ok and cfg.is_file():
            api.upload_file(path_or_fileobj=str(cfg), path_in_repo=f"configs/{cfg.name}",
                            repo_id=args.repo, repo_type="model",
                            commit_message=f"Add train config seed{seed}")
        manifest["files"].append({"path_in_repo": name, "seed": seed, "global_step": step,
                                  "size": size, "sha256": local_sha, "verified": ok,
                                  "contents": "Lightning ckpt: state_dict+optimizer_states+"
                                              "lr_schedulers+loops (resumable)"})
        if not ok:
            failed = True
            log(f"{name}: KEEP local snapshot (verification failed)")
            continue
        if args.no_delete:
            log(f"{name}: --no-delete, keeping {src}")
            continue
        os.remove(src)
        log(f"{name}: rm -f {src} done (hardlink released)")

    tmp = SNAPSHOT_ROOT / "upload_manifest.json"
    tmp.write_text(json.dumps(manifest, indent=2))
    api.upload_file(path_or_fileobj=str(tmp), path_in_repo="upload_manifest.json",
                    repo_id=args.repo, repo_type="model", commit_message="Update upload manifest")
    log("ALL DONE" if not failed else "FINISHED WITH FAILURES")
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
