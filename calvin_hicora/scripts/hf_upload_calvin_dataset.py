#!/usr/bin/env python3
"""Upload the CALVIN task_D_D copy used for training to a HF dataset repo.

The split folders hold ~611k episode_*.npz frames, above the Hub limits on files
per repo and per folder, so frames go up as uncompressed tar shards. Extracting
every shard into one directory restores task_D_D/{training,validation}/ exactly.
Shards are built one at a time in /dev/shm so the nearly full disks are untouched.
Re-running skips shards already on the Hub with the recorded size.
"""

from __future__ import annotations

import hashlib
import json
import os
import shutil
import tarfile
import time
from pathlib import Path

from huggingface_hub import HfApi

REPO = "hackhackhack66666/calvin_dataset"
SRC = Path("/mnt/aicenter1-datasets/labuser/calvin_full/task_D_D")
SCRATCH = Path("/dev/shm/calvin_dataset_upload")
STATE = Path("/home/labuser/logs/calvin_dataset_upload_state.json")
FRAMES_PER_SHARD = 25000
EXPECTED_FRAMES = {"training": 512077, "validation": 99022}
MIN_SCRATCH_FREE = 20 * 1024**3
api = HfApi()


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


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(64 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def load_state() -> dict:
    return json.loads(STATE.read_text()) if STATE.is_file() else {}


def save_state(state: dict) -> None:
    STATE.write_text(json.dumps(state, indent=2, sort_keys=True))


def remote_sizes() -> dict[str, int]:
    sizes = {}
    for item in api.list_repo_tree(REPO, repo_type="dataset", recursive=True):
        size = getattr(item, "size", None)
        if size is not None:
            sizes[item.path] = int(size)
    return sizes


def upload_verified(path: Path, dest: str) -> dict:
    local_sha = sha256_file(path)
    local_size = path.stat().st_size
    log(f"upload {dest} bytes={local_size}")
    retry(f"upload {dest}", lambda: api.upload_file(
        path_or_fileobj=str(path),
        path_in_repo=dest,
        repo_id=REPO,
        repo_type="dataset",
        commit_message=f"Add {dest}",
    ))
    info = api.get_paths_info(REPO, [dest], repo_type="dataset", expand=True)[0]
    remote_sha = info.lfs.sha256 if info.lfs is not None else None
    if info.size != local_size or (remote_sha is not None and remote_sha != local_sha):
        raise SystemExit(f"remote mismatch for {dest}: size={info.size} sha={remote_sha}")
    log(f"verified {dest} sha256={local_sha}")
    return {"sha256": local_sha, "bytes": local_size}


def episode_names(split_dir: Path) -> list[str]:
    with os.scandir(split_dir) as entries:
        names = [e.name for e in entries if e.name.startswith("episode_") and e.name.endswith(".npz")]
    return sorted(names)


def meta_paths(split_dir: Path) -> list[Path]:
    paths = []
    for root, dirs, files in os.walk(split_dir):
        dirs.sort()
        for name in sorted(files):
            if Path(root) == split_dir and name.startswith("episode_") and name.endswith(".npz"):
                continue
            paths.append(Path(root) / name)
    return paths


def write_tar(tar_path: Path, members: list[Path]) -> None:
    tmp = tar_path.with_suffix(".tar.part")
    with tarfile.open(tmp, "w", format=tarfile.PAX_FORMAT) as tar:
        for path in members:
            tar.add(path, arcname=str(path.relative_to(SRC)), recursive=False)
    tmp.rename(tar_path)


def upload_shard(state: dict, remote: dict[str, int], dest: str, members: list[Path], extra: dict) -> None:
    done = state.get(dest)
    if done and remote.get(dest) == done["bytes"]:
        log(f"skip {dest}: already on hub")
        return
    if shutil.disk_usage(SCRATCH).free < MIN_SCRATCH_FREE:
        raise SystemExit("not enough /dev/shm space for the next shard")
    tar_path = SCRATCH / Path(dest).name
    log(f"build {dest} files={len(members)}")
    write_tar(tar_path, members)
    try:
        state[dest] = {**upload_verified(tar_path, dest), **extra}
        save_state(state)
    finally:
        tar_path.unlink(missing_ok=True)


def readme(index: dict) -> str:
    rows = "\n".join(
        f"| `{dest}` | {info['split']} | {info['n_files']} | {info['first']} … {info['last']} |"
        for dest, info in sorted(index.items())
        if info.get("kind") == "episodes"
    )
    return f"""---
license: mit
tags: [robotics, calvin, task_D_D]
pretty_name: CALVIN task_D_D (training copy, rgb + actions)
---

# CALVIN task_D_D — копия, на которой обучались наши чекпоинты

Это ровно тот каталог, который использовался как `DATASET.root` при обучении
fullbar SmolVLA-2.2B (seed 0) и как `--dataset` в closed-loop SR-оценке.

- Источник: [CALVIN](https://github.com/mees/calvin), `{SRC.name}.zip`
  (`http://calvin.cs.uni-freiburg.de/dataset/task_D_D.zip`), лицензия MIT.
- Кадров: training {EXPECTED_FRAMES['training']}, validation {EXPECTED_FRAMES['validation']}.
- **Отличие от оригинала:** при распаковке выброшены `depth_*` и tactile.
  Оставлены `rgb_static`, `rgb_gripper`, `actions`, `rel_actions`, `robot_obs`, `scene_obs`.
  Подробности — в `extract_manifest.json`.

## Как восстановить

```bash
huggingface-cli download {REPO} --repo-type dataset --local-dir calvin_dataset
mkdir -p calvin_full/task_D_D
for f in calvin_dataset/shards/*.tar; do tar -xf "$f" -C calvin_full/task_D_D; done
```

Получится `calvin_full/task_D_D/task_D_D/{{training,validation}}/` — та же
раскладка, что на кластере:

- обучение: `DATASET.root=calvin_full/task_D_D`
- SR-оценка: `--dataset calvin_full/task_D_D/task_D_D`

Контрольные суммы и диапазоны кадров каждого шарда — в `shards/index.json`.
Метаданные сплитов (`ep_start_end_ids.npy`, `lang_annotations/`, `.hydra/` и т.д.)
лежат в `shards/*_meta.tar`.

## Шарды кадров

| файл | сплит | кадров | диапазон |
|---|---|---:|---|
{rows}
"""


def main() -> None:
    SCRATCH.mkdir(parents=True, exist_ok=True)
    state = load_state()
    remote = remote_sizes()
    data_root = SRC / "task_D_D"
    for split, expected in EXPECTED_FRAMES.items():
        split_dir = data_root / split
        names = episode_names(split_dir)
        if len(names) != expected:
            raise SystemExit(f"{split}: {len(names)} frames, expected {expected}")
        log(f"{split}: {len(names)} frames")
        meta = meta_paths(split_dir)
        upload_shard(state, remote, f"shards/{split}_meta.tar", meta,
                     {"kind": "meta", "split": split, "n_files": len(meta)})
        for start in range(0, len(names), FRAMES_PER_SHARD):
            chunk = names[start:start + FRAMES_PER_SHARD]
            dest = f"shards/{split}_{start // FRAMES_PER_SHARD:03d}.tar"
            upload_shard(state, remote, dest, [split_dir / n for n in chunk],
                         {"kind": "episodes", "split": split, "n_files": len(chunk),
                          "first": chunk[0], "last": chunk[-1]})
    for name in ("extract_manifest.json", ".stream_state.json"):
        path = SRC / name
        if path.is_file():
            upload_verified(path, name.lstrip("."))
    index = {k: v for k, v in state.items() if k.startswith("shards/")}
    api.upload_file(path_or_fileobj=json.dumps(index, indent=2, sort_keys=True).encode(),
                    path_in_repo="shards/index.json", repo_id=REPO, repo_type="dataset",
                    commit_message="Add shard index")
    api.upload_file(path_or_fileobj=readme(index).encode(), path_in_repo="README.md",
                    repo_id=REPO, repo_type="dataset", commit_message="Add dataset card")
    shutil.rmtree(SCRATCH, ignore_errors=True)
    log(f"done: {len(index)} shards")


if __name__ == "__main__":
    main()
