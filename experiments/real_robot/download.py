"""Fetch a pinned Cobot Magic dataset snapshot and its SHA-256 inventory."""

from argparse import ArgumentParser
import json
from pathlib import Path

from huggingface_hub import HfApi, snapshot_download
from huggingface_hub.hf_api import RepoFile

from .data import EPISODE, write_new_json


SOURCES = {
    "pick_place_green_beans": (
        "HomaSim/aloha-pick-place", "pick_place_green_beans",
        "2bd6fc39d1687ecd85b84139c07a787128c42bd4", False,
    ),
    "stack_cans": (
        "Mirageinv/cobot-magic-stack-cans", "raw",
        "444fe7d75b491de0a6e288340bf49e1bc75aad6b", False,
    ),
}


def fetch(task, dest, *, revision=None, workers=8):
    repo, folder, default_revision, token = SOURCES[task]
    hub = HfApi()
    info = hub.dataset_info(repo, revision=revision or default_revision, token=token)
    pinned = info.sha
    inventory = []
    for entry in hub.list_repo_tree(repo, folder, repo_type="dataset", revision=pinned, token=token):
        if not isinstance(entry, RepoFile) or not EPISODE.fullmatch(Path(entry.path).name):
            continue
        if entry.lfs is None:
            raise ValueError(f"No SHA-256 in LFS inventory for {entry.path}")
        inventory.append(dict(type="file", path=entry.path, size=entry.size, lfs={"oid": entry.lfs.sha256}))
    if not inventory:
        raise ValueError(f"No episodes in {repo}/{folder} at {pinned}")
    prefix = "homasim" if task == "pick_place_green_beans" else task
    root = dest / f"{prefix}_{pinned[:7]}"
    root.mkdir(parents=True, exist_ok=True)
    inventory_file = root / "hub-tree.json"
    if inventory_file.exists():
        def by_path(entries):
            return {entry["path"]: (entry["size"], entry["lfs"]["oid"]) for entry in entries
                    if entry["type"] == "file" and EPISODE.fullmatch(Path(entry["path"]).name)}

        if by_path(json.loads(inventory_file.read_text())) != by_path(inventory):
            raise ValueError(f"The existing inventory belongs to another snapshot: {inventory_file}")
    else:
        write_new_json(inventory_file, sorted(inventory, key=lambda e: e["path"]))
    print(f"{len(inventory)} episodes at {pinned}: {root}", flush=True)
    snapshot_download(repo, repo_type="dataset", revision=pinned, token=token,
                      allow_patterns=[f"{folder}/episode_*.hdf5"], local_dir=root, max_workers=workers)
    print(f"Dataset directory: {root / folder}", flush=True)


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("task", choices=SOURCES)
    parser.add_argument("--dest", type=Path, required=True)
    parser.add_argument("--revision")
    parser.add_argument("--workers", type=int, default=8)
    args = parser.parse_args()
    fetch(args.task, args.dest, revision=args.revision, workers=args.workers)


if __name__ == "__main__":
    main()
