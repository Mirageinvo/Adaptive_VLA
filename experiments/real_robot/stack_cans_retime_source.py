"""Export a frozen numeric train/dev source for the offline Stack Cans teacher."""
from argparse import ArgumentParser
import json
import os
from pathlib import Path
from tempfile import TemporaryDirectory

import h5py
import numpy as np
import torch

from .data import EPISODE, check_header, right_channels, sha256_file


def export(args):
    split = json.loads(args.split.read_text())
    features = json.loads((args.feature_bank / "manifest.json").read_text())
    fit = json.loads((args.first_open_fit / "first_open_report.json").read_text())
    labels_path = args.first_open_fit / "train_labels.json"
    labels = json.loads(labels_path.read_text())
    head, *events = map(json.loads, args.events.read_text().splitlines())
    split_digest = sha256_file(args.split)
    events_digest = sha256_file(args.events)
    labels_digest = sha256_file(labels_path)
    if (split["task"] != "stack_cans"
            or not head["split"] == features["split"] == fit["split"] == split_digest
            or not head["tree"] == features["parent"] == fit["parent"]
            or fit["events_sha256"] != events_digest or fit["labels_sha256"] != labels_digest):
        raise ValueError("Expected the frozen Stack Cans split, first-opening markers and corrected labels")
    marks = {event["file"]: event for event in events}
    header = dict(split_sha256=split_digest, first_open_sha256=events_digest,
                  labels_sha256=labels_digest, source="numeric_only")
    with TemporaryDirectory(dir=args.out.parent) as staging:
        temp = Path(staging) / "source.jsonl"
        with temp.open("w", encoding="utf-8") as stream:
            print(json.dumps(header, allow_nan=False), file=stream)
            for partition in ("train", "dev"):
                for episode in split["partitions"][partition]:
                    name, digest = episode["file"], episode["sha256"]
                    mark = marks[name]
                    if not EPISODE.fullmatch(name) or (mark["partition"], mark["sha256"]) != (partition, digest):
                        raise ValueError(f"Invalid source marker for {name}")
                    original = args.root / name
                    if sha256_file(original) != digest:
                        raise ValueError(f"Source episode changed: {name}")
                    with h5py.File(original, "r") as file:
                        if check_header(file, "stack_cans") != episode["rows"]:
                            raise ValueError(f"Unexpected episode length: {name}")
                        qpos = right_channels(np.asarray(file["observations/qpos"], dtype=float))
                        action = right_channels(np.asarray(file["action"], dtype=float))
                        stamps = np.asarray(file["timestamps"], dtype=float)
                    if not np.array_equal(qpos[1:], action[:-1]):
                        raise ValueError(f"Action row does not refer to next measured state: {name}")
                    row_file = args.feature_bank / (Path(name).stem + ".pt")
                    if sha256_file(row_file) != features["episodes"][name]["file_hash"]:
                        raise ValueError(f"Wrong late transition source: {name}")
                    row = torch.load(row_file, map_location="cpu", weights_only=True)
                    close = next((e["action_index"] for e in row["events"] if e["direction"] == "close"), None)
                    release = next((e["action_index"] for e in row["events"] if e["direction"] == "open"), None)
                    if close != mark["close"]:
                        raise ValueError(f"Closing markers disagree: {name}")
                    intent = list(labels[digest])
                    if partition == "dev":
                        lo, hi = mark["onset"], min(mark["plateau"] + 8, close)
                        if -1 in intent[lo:hi]:
                            raise ValueError(f"Dev first opening conflicts with a closed label: {name}")
                        intent[lo:hi] = [1]*(hi-lo)
                    print(json.dumps(dict(file=name, sha256=digest, partition=partition, qpos=qpos.tolist(),
                                          timestamps=(stamps-stamps[0, 5]).tolist(),
                                          events=dict(first_open=mark["onset"], close=close, release=release),
                                          intent=intent), allow_nan=False), file=stream)
        os.link(temp, args.out)


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    for name in ("root", "split", "feature-bank", "events", "first-open-fit", "out"):
        parser.add_argument("--" + name, type=Path, required=True)
    export(parser.parse_args())
