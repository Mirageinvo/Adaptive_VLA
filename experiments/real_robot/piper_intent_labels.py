"""Estimate label gaps on unreviewed demos using the existing anchored width detector."""
from argparse import ArgumentParser
from pathlib import Path
from statistics import median
import json

import h5py

from .data import sha256_file, write_new_json
from .offline import width_changes


def detect(root, report):
    data = json.loads(report.read_text())
    results = {}
    for row in data["episodes"]:
        if row["partition"] not in ("train", "dev"):
            continue
        source = root / row["file"]
        if sha256_file(source) != row["sha256"]:
            raise ValueError("Training episode changed")
        with h5py.File(source) as f:
            changes = width_changes(f["action"][:, -1].astype(float) * 1000)
        peaks = {}
        for kind, phase in (("close", "closing_candidate"), ("open", "release_candidate")):
            if phase in row["phases"]:
                lo, hi = row["phases"][phase]
                peaks[kind] = [t for t, event in changes if lo <= t < hi and kind == event]
        results[row["file"]] = dict(sha256=row["sha256"], candidates=peaks, all_changes=changes)
    return dict(split_sha256=data["split_sha256"], labels_sha256=data["labels_sha256"],
                report_sha256=sha256_file(report), episodes=results)


def summarize(ref, reviewed, detected, *, unbounded=False):
    if any(ref[name] != detected[name] for name in ("split_sha256", "labels_sha256")):
        raise ValueError("Wrong proxy reference")
    result = dict(report_sha256=detected["report_sha256"])
    for partition, manual in (("train", False), ("train", True), ("dev", True)):
        rows = [row for row in ref[partition] if (row["file"] in reviewed) == manual]
        block = result[partition + ("_reviewed" if manual else "_unreviewed")] = {}
        for kind, sign in (("close", -1), ("open", 1)):
            details = []
            excluded = dict(no_phase=0, no_crossing=0, multiple=0)
            for row in rows:
                proxy = detected["episodes"][row["file"]]
                if proxy["sha256"] != row["sha256"]:
                    raise ValueError("Wrong proxy episode")
                indices = proxy["candidates"].get(kind)
                if unbounded:
                    # No use of the label mask or the phase detector for selecting these times.
                    changes = proxy["all_changes"]
                    close = next((i for i, k in changes if k == "close"), None)
                    release = next((i for i, k in changes if k == "open" and close is not None and i > close), None)
                    chosen = close if kind == "close" else release
                    indices = [] if chosen is None else [chosen]
                if not indices or len(indices) != 1:
                    excluded["no_phase" if indices is None else "multiple" if indices else "no_crossing"] += 1
                    continue
                t = indices[0]
                y = row["labels"]
                truth = reviewed.get(row["file"], {}).get("accepted_events", [])
                details.append(dict(file=row["file"], proxy_index=t, label=y[t],
                                    pre8_unknown=y[t-8:t].count(0), pre1_unknown=y[t-1] == 0,
                                    next_target=next((i for i, v in enumerate(y[t:]) if v == sign), None),
                                    offset_vs_review=next((t-e["action_index"] for e in truth
                                                           if e["direction"] == kind), None)))
            offsets = [abs(x["offset_vs_review"]) for x in details if x["offset_vs_review"] is not None]
            gaps = [x["next_target"] for x in details if x["next_target"] is not None]
            block[kind] = dict(episodes=len(rows), selected=len(details), excluded=excluded,
                               pre1_unknown=sum(x["pre1_unknown"] for x in details),
                               pre8_unknown=sum(x["pre8_unknown"] for x in details),
                               onset_unknown=sum(x["label"] == 0 for x in details),
                               paired_review=len(offsets), within_two=sum(x <= 2 for x in offsets),
                               target_in_8=sum(g < 8 for g in gaps), target_in_20=sum(g < 20 for g in gaps),
                               median_steps_to_target=median(gaps) if gaps else None,
                               details=details)
    return result


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("report", type=Path)
    parser.add_argument("out", type=Path)
    args = parser.parse_args()
    write_new_json(args.out, detect(args.root, args.report))
