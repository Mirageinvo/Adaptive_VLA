"""Pin LeRobot artifacts, LIBERO-Long starts and episode-level adaptation splits."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
from urllib.parse import quote

import numpy as np

ROOT = Path("data/smolvla/libero_10")
SUITE = "libero_10"
H, R = 50, 10
SOURCES = {
    "assets": ("datasets/lerobot/libero-assets", "0b3ea86be5fe169d0fd036ae63d1070ec09e90f6"),
    "policy": ("models/lerobot/smolvla_libero", "1611e7bf8e0769ca05e39c7604fdee32a96dd82d"),
    "vlm": ("models/HuggingFaceTB/SmolVLM2-500M-Video-Instruct", "4cde9d208e19519c36917aa170fffc7e381aa0ad"),
    "dataset": ("datasets/lerobot/libero", "a1aaacb7f6cd6ee5fb43120f673cebb0cfea7dd4"),
}


def sha(path):
    with Path(path).open("rb") as src:
        return hashlib.file_digest(src, "sha256").hexdigest()


def digest(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, allow_nan=False).encode()).hexdigest()


def array_hash(value):
    return hashlib.sha256(np.ascontiguousarray(value).tobytes()).hexdigest()


def read(path):
    return json.loads(Path(path).read_text())


def write(path, data):
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile("w", dir=path.parent, delete=False) as f:
        json.dump(data, f, indent=2, allow_nan=False)
    os.replace(f.name, path)


def immutable(path, data):
    if path.exists():
        if read(path) != data:
            raise ValueError(f"Refusing to replace a different manifest at {path}")
    else:
        write(path, data)


def sources(root, download=False, dataset=True):
    manifest = {}
    for kind, (repo, revision) in SOURCES.items():
        if not dataset and kind == "dataset":
            continue
        index = root / (kind + ".source.json")
        if download and not index.exists():
            api = f"https://huggingface.co/api/{repo}/revision/{revision}?blobs=true"
            write(index, json.loads(subprocess.check_output(["curl", "-fsSL", "--retry", "4", api])))
        meta = read(index)
        if meta["sha"] != revision or meta["id"] != repo.split("/", 1)[1]:
            raise ValueError(f"Wrong {kind} revision")
        files = {}
        for item in meta["siblings"]:
            name = item["rfilename"]
            if name.startswith(".") or name.endswith(".md") or (kind in ("vlm", "policy") and "/" in name):
                continue
            dst = root / kind / name
            if not dst.resolve().is_relative_to((root / kind).resolve()):
                raise ValueError(name)
            if download and not dst.exists():
                dst.parent.mkdir(exist_ok=True, parents=True)
                url = f"https://huggingface.co/{repo.removeprefix('models/')}/resolve/{revision}/{quote(name)}"
                tmp = dst.with_name(dst.name + ".part")
                subprocess.run(["curl", "-fsSL", "--retry", "4", url, "-o", tmp], check=True)
                tmp.replace(dst)
            if dst.stat().st_size != item["size"]:
                raise ValueError(f"Size mismatch {dst}")
            files[name] = sha(dst)
            if "lfs" in item:
                good = files[name] == item["lfs"]["sha256"]
            else:
                header = f"blob {item['size']}\0".encode()
                good = hashlib.sha1(header + dst.read_bytes()).hexdigest() == item["blobId"]
            if not good:
                raise ValueError(f"Content mismatch {dst}")
        manifest[kind] = dict(repo=repo, revision=revision, files=files)
    return manifest


def bank(tasks):
    if len(tasks) != 10:
        raise ValueError("Expected all 10 Long tasks")
    ordered = []
    for i, (name, language, states) in enumerate(tasks):
        unique = {}
        for j, state in enumerate(states):
            key = array_hash(state)
            unique.setdefault(key, dict(task_id=i, task_name=name, language=language, init_id=j,
                                        raw_init_sha256=key, env_seed=101000 + i * 1000 + j))
        keys = sorted(unique, key=lambda k: hashlib.sha256(f"svla-v1|{i}|{k}".encode()).digest())
        ordered.append([unique[k] for k in keys])
    n = min(map(len, ordered))
    if n < 10:
        raise ValueError("Too few distinct starts for dev100")
    cut = min(40, n)
    # Round-robin so the first 20 are exactly two starts per task.
    out = dict(suite=SUITE, hz=20, settle=10, horizon=520, H=H, R=R, control="relative")
    for split, lo, hi in (("dev", 0, 10), ("confirm", 10, cut), ("reserve", cut, n)):
        out[split] = [rows[j] for j in range(lo, hi) for rows in ordered]
    return out


def bind_assets(root, install=False):
    from importlib.metadata import distribution
    target = (root / "assets").resolve(strict=True)
    link = Path(distribution("hf-libero").locate_file("libero/libero/assets"))
    if install and not link.exists() and not link.is_symlink():
        if sys.prefix == sys.base_prefix or not link.is_relative_to(Path(sys.prefix)):
            raise RuntimeError("Use the isolated LIBERO virtual environment")
        link.symlink_to(target, target_is_directory=True)
    if link.resolve(strict=True) != target:
        raise RuntimeError(f"Expected {link} to point to verified assets in {target}")


def load_suite():
    from lerobot.envs.libero import _get_suite, get_task_init_states
    suite = _get_suite(SUITE)
    tasks = [(task.name, task.language, get_task_init_states(suite, i)) for i, task in enumerate(suite.tasks)]
    return suite, bank(tasks)


def make_split(episodes, seed=101):
    groups = []
    validation = []
    for task in range(10):
        rows = sorted((r for r in episodes if r["task_id"] == task),
                      key=lambda r: digest([seed, task, r["episode"]]))
        if len(rows) < 2:
            raise ValueError(f"Missing train or validation episodes for task {task}")
        n = max(1, round(len(rows) / 10))
        valid, train = rows[:n], rows[n:]
        groups.append(dict(train=train, valid=valid))
        total = sum(r["length"] for r in valid)
        ends = np.cumsum([r["length"] for r in valid])
        for t in np.linspace(0, total - 1, 16, dtype=int):
            i = int(ends.searchsorted(t, side="right"))
            validation.append(int(valid[i]["start"] + t - (ends[i - 1] if i else 0)))
    return dict(groups=groups, validation=validation, seed=seed)


def index_dataset(root, starts):
    import pyarrow.parquet as pq
    import pandas as pd
    tasks = pd.read_parquet(root / "meta/tasks.parquet")
    names = {r["language"].strip(): r["task_id"] for r in starts["dev"]}
    mapping = {int(r.task_index): names[name.strip()] for name, r in tasks.iterrows()
               if name.strip() in names}
    if len(mapping) != 10:
        raise ValueError(f"Long task names differ between simulator and dataset: {names}, {tasks.index}")
    frames = []
    for file in sorted((root / "data").rglob("*.parquet")):
        frames.append(pq.read_table(file, columns=["episode_index", "frame_index", "index", "task_index",
                                                    "action", "observation.state"]).to_pandas())
    df = pd.concat(frames, ignore_index=True)
    if not np.array_equal(df["index"], np.arange(len(df))):
        raise ValueError("Dataset indices are not contiguous")
    episodes = []
    for episode, rows in df.groupby("episode_index"):
        key = int(rows.task_index.iloc[0])
        if rows.task_index.nunique() != 1 or not np.array_equal(rows.frame_index, np.arange(len(rows))):
            raise ValueError(f"Misaligned episode {episode}")
        if key not in mapping:
            continue
        if not np.all(np.diff(rows["index"]) == 1):
            raise ValueError("Episode spans non-contiguous rows")
        actions = np.stack(rows.action)
        states = np.stack(rows["observation.state"])
        if (actions.shape[1] != 7 or states.shape[1] != 8 or not np.isfinite(states).all()
                or not np.isfinite(actions).all() or np.max(abs(actions)) > 1.0001):
            raise ValueError(f"Unexpected action/state contract at {episode}")
        episodes.append(dict(task_id=mapping[key], episode=int(episode), start=int(rows.index[0]),
                             length=len(rows), actions_sha256=array_hash(actions), state_sha256=array_hash(states)))
    return make_split(episodes)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root", type=Path, default=ROOT)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--download", action="store_true")
    p.add_argument("--without-dataset", action="store_true")
    a = p.parse_args()
    immutable(a.out / "sources.json", sources(a.root, a.download, not a.without_dataset))
    bind_assets(a.root, install=True)
    _, starts = load_suite()
    immutable(a.out / "bank.json", starts)
    if not a.without_dataset:
        immutable(a.out / "split.json", index_dataset(a.root / "dataset", starts))
    print(f"dev {len(starts['dev'])}, confirm {len(starts['confirm'])}, reserve {len(starts['reserve'])}")


if __name__ == "__main__":
    main()
