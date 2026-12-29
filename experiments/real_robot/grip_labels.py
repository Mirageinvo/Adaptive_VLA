"""Build and inspect gripper intent candidates from recorded action rows."""

from argparse import ArgumentParser
from dataclasses import asdict, dataclass
import csv
import json
from pathlib import Path

import h5py
import numpy as np
from PIL import Image, ImageDraw

from .data import MODEL_CAMERAS, Windows, check_header, decoded_rgb, sha256_file, write_new_json


@dataclass(frozen=True)
class Calibration:
    # Widths are physical jaw openings in millimetres.
    empty_closed_mm: float = 8.0
    hold_min_mm: float = 45.0
    hold_max_mm: float = 90.0
    min_open_gap_mm: float = 2.5
    stable_range_mm: float = 1.4
    stable_radius: int = 3
    minimum_hold_steps: int = 18
    minimum_open_steps: int = 6
    minimum_held_motion_rad: float = 0.08

    def __post_init__(self):
        if not (0 < self.empty_closed_mm < self.hold_min_mm < self.hold_max_mm):
            raise ValueError("Require ordered closed and hold-width limits")
        if not all(np.isfinite(x) and x > 0 for x in (
                self.min_open_gap_mm, self.stable_range_mm, self.minimum_held_motion_rad)):
            raise ValueError("Invalid width or motion tolerance")
        if min(self.stable_radius, self.minimum_hold_steps, self.minimum_open_steps) < 1:
            raise ValueError("Run and smoothing lengths must be positive")


def runs(mask):
    boundaries = np.flatnonzero(np.diff(np.r_[False, mask, False]))
    return zip(boundaries[::2], boundaries[1::2], strict=True)


def phase_candidates(action, settings):
    """Infer grip-state candidates. Transients and unsupported holds stay unknown."""
    action = np.asarray(action)
    if action.ndim != 2 or action.shape[1] != 7 or len(action) < 1 or not np.isfinite(action).all():
        raise ValueError("Expected measured right joint positions and gripper width for one episode")
    width = 1000 * action[:, 6]
    radius = settings.stable_radius
    smooth_windows = np.lib.stride_tricks.sliding_window_view(np.pad(width, radius, mode="edge"), 2 * radius + 1)
    stable = np.ptp(smooth_windows, axis=1) <= settings.stable_range_mm
    labels = np.zeros(len(width), dtype=np.int8)
    candidates = []
    for start, stop in runs(stable & (width >= settings.hold_min_mm) & (width <= settings.hold_max_mm)):
        if stop - start < settings.minimum_hold_steps:
            continue
        segment = width[start:stop]
        if np.ptp(segment) > settings.stable_range_mm:
            continue
        if np.ptp(action[start:stop, :6], axis=0).max() < settings.minimum_held_motion_rad:
            continue
        held = float(np.median(segment))
        wide = stable & (width >= held + settings.min_open_gap_mm)
        anchors = [(int(a), int(b)) for a, b in runs(wide) if b - a >= settings.minimum_open_steps]
        before = [pair for pair in anchors if pair[1] <= start]
        after = [pair for pair in anchors if pair[0] >= stop]
        if before and after:
            candidates.append((int(start), int(stop), held, before, after))
    candidates.sort(key=lambda candidate: candidate[1] - candidate[0], reverse=True)

    # The chosen hold must be distinctly longer than alternative plausible contacts.
    report = dict(hold_candidates=len(candidates), phases={})
    if not candidates:
        report["reason"] = "no_stable_moving_hold_between_wider_openings"
        return labels, report
    start, stop, held, before, after = candidates[0]
    if len(candidates) > 1 and candidates[1][1] - candidates[1][0] >= 0.65 * (stop - start):
        report["reason"] = "ambiguous_multiple_holds"
        return labels, report

    phases = report["phases"]
    if width[0] <= settings.empty_closed_mm:
        initial = next(runs(stable & (width <= settings.empty_closed_mm)), None)
        if initial and initial[0] == 0 and initial[1] <= before[0][0]:
            labels[:initial[1]] = -1
            phases["initial_closed"] = [0, int(initial[1])]
    # Separate open stretches using the local hold width instead of a global can diameter.
    for a, b in before + after:
        labels[a:b] = 1
    labels[start:stop] = -1
    phases.update(approach_open=list(before[-1]),
                  closing_candidate=[before[-1][1], start],
                  hold_carry=[start, stop],
                  release_candidate=[stop, after[0][0]],
                  retract_open=list(after[0]))
    report.update(reason=None, held_width_mm=held,
                  approach_width_mm=float(np.median(width[slice(*before[-1])])),
                  retract_width_mm=float(np.median(width[slice(*after[0])])))
    return labels, report


def label_counts(labels):
    return dict(open=int(np.count_nonzero(labels == 1)), close_hold=int(np.count_nonzero(labels == -1)),
                unknown=int(np.count_nonzero(labels == 0)))


def manual_review(labels, intervals):
    """Apply explicit reviewed half-open action-index intervals."""
    checked = np.zeros(len(labels), dtype=bool)
    for interval in intervals:
        start, stop, intent = interval["start"], interval["stop"], interval["label"]
        if (not isinstance(start, int) or not isinstance(stop, int) or not 0 <= start < stop <= len(labels)
                or intent not in (-1, 0, 1) or checked[start:stop].any()):
            raise ValueError(f"Invalid or overlapping reviewed interval: {interval}")
        checked[start:stop] = True
        labels[start:stop] = intent
    return int(checked.sum())


def preview_episode(root, item, labels, out):
    indices = [(0, "start")]
    for name, (a, b) in item["phases"].items():
        if name in ("closing_candidate", "release_candidate") and a < b:
            indices.extend(((a, f"{name} start"), ((a + b) // 2, name), (b, f"{name} end")))
        else:
            indices.append(((a + b) // 2 if a < b else a, name))
    indices.append((len(labels) - 1, "end"))
    if len(indices) == 2:
        indices[1:1] = [(len(labels) * i // 5, f"frame_{i}") for i in range(1, 5)]
    iw, ih, header = 200, 150, 36
    canvas = Image.new("RGB", (iw * len(indices), len(MODEL_CAMERAS) * ih + header), "#eeeeee")
    writer = ImageDraw.Draw(canvas)
    with h5py.File(root / item["file"], "r") as file:
        values = file["action"][:]
        for k, (index, phase) in enumerate(indices):
            # action[t] equals the next observed qpos. The final action has no next image.
            frame = min(index + 1, len(labels) - 1)
            writer.text((iw * k + 4, 2), phase, fill="black")
            writer.text((iw * k + 4, 16), f"a{index} / frame {frame}  {values[index, 13] * 1000:.1f} mm",
                        fill="black")
            for j, camera in enumerate(MODEL_CAMERAS):
                pixels = decoded_rgb(file[f"observations/images/{camera}"][frame].tobytes())
                canvas.paste(Image.fromarray(pixels).resize((iw, ih)), (iw * k, header + ih * j))
    canvas.save(out / f"{item['file']}.jpg")
    with (out / f"{item['file']}.csv").open("w", newline="", encoding="utf-8") as stream:
        table = csv.writer(stream)
        table.writerow(["action_index", "width_mm", "label", *[f"J{i}_rad" for i in range(1, 7)]])
        table.writerows((idx, float(row[13] * 1000), int(label), *row[7:13])
                        for idx, (row, label) in enumerate(zip(values, labels, strict=True)))


def generate(root, split, calibration, *, partitions, reviewed):
    labels, report, totals = {}, [], {}
    for partition in partitions:
        windows = Windows(root, split, partition)
        totals[partition] = dict(episodes=len(windows.episodes), open=0, close_hold=0, unknown=0)
        for episode in windows.episodes:
            with h5py.File(root / episode["file"], "r") as file:
                if check_header(file, split["task"]) != episode["rows"]:
                    raise ValueError(f"Unexpected length of {episode['file']}")
                action = file["action"][:, 7:]
            predicted, flags = phase_candidates(action, calibration)
            digest = episode["sha256"]
            reviewed_count = manual_review(predicted, reviewed.get(digest, []))
            counts = label_counts(predicted)
            for name, count in counts.items():
                totals[partition][name] += count
            labels[digest] = predicted.tolist()
            report.append(dict(file=episode["file"], sha256=digest, partition=partition,
                               reviewed_count=reviewed_count, **flags, **counts))
    if set(reviewed) - set(labels):
        raise ValueError("Review references episodes outside the selected split")
    return labels, report, totals


def audit_summary(episodes, labels):
    phases = ("closing_candidate", "release_candidate")
    summary = {}
    for partition in sorted({item["partition"] for item in episodes}):
        selected = [item for item in episodes if item["partition"] == partition]
        commands = sum(len(labels[item["sha256"]]) for item in selected)
        labeled = sum(item["open"] + item["close_hold"] for item in selected)
        transitions = {}
        for phase in phases:
            intervals = [labels[item["sha256"]][slice(*item["phases"][phase])]
                         for item in selected if phase in item["phases"]]
            unknown = [segment.count(0) for segment in intervals]
            count = sum(map(len, intervals))
            transitions[phase] = dict(episodes=len(intervals), commands=count, unknown_commands=sum(unknown),
                                      unknown_fraction=sum(unknown) / count if count else None,
                                      unknown_steps_p50_p95=np.percentile(unknown, [50, 95]).tolist()
                                      if unknown else None)
        summary[partition] = dict(labeled_fraction=labeled / commands,
                                  reviewed_episodes=sum(item["reviewed_count"] > 0 for item in selected),
                                  missing_hold=[item["file"] for item in selected if item["hold_candidates"] == 0],
                                  ambiguous_hold=[item["file"] for item in selected
                                                  if item["reason"] == "ambiguous_multiple_holds"],
                                  transitions=transitions)
    return summary


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("split", type=Path)
    parser.add_argument("--out", required=True, type=Path)
    parser.add_argument("--calibration", type=Path, help="Optional task-specific JSON from train review")
    parser.add_argument("--review", type=Path, help="Reviewed intervals keyed by episode SHA-256")
    parser.add_argument("--preview-count", type=int, default=20, help="Sample size before adding anomalous episodes")
    parser.add_argument("--include-test", action="store_true", help="Use the frozen calibration on test too")
    args = parser.parse_args()
    if args.preview_count < 0:
        parser.error("preview-count must be nonnegative")
    split = json.loads(args.split.read_text())
    calibration = Calibration(**json.loads(args.calibration.read_text())) if args.calibration else Calibration()
    reviewed = json.loads(args.review.read_text()) if args.review else {}
    partitions = ("train", "dev", "test") if args.include_test else ("train", "dev")
    labels, report, totals = generate(args.root, split, calibration, partitions=partitions, reviewed=reviewed)
    args.out.mkdir(parents=True, exist_ok=False)
    label_path = args.out / "labels.json"
    write_new_json(label_path, labels)
    previews = []
    dev_budget = min(args.preview_count // 2, totals["dev"]["episodes"])
    for partition in ("train", "dev"):
        selected = [item for item in report if item["partition"] == partition]
        uncertain = sorted(selected, key=lambda item: item["unknown"])
        budget = args.preview_count - dev_budget if partition == "train" else dev_budget
        sample = np.linspace(0, len(uncertain) - 1, min(budget, len(uncertain)), dtype=int)
        anomalies = {i for i, item in enumerate(uncertain) if item["reason"]} if args.preview_count else set()
        for index in sorted(set(sample) | anomalies):
            item = uncertain[index]
            preview_episode(args.root, item, labels[item["sha256"]], args.out)
            previews.append(item["file"])
    write_new_json(args.out / "report.json", dict(
        task=split["task"], split_sha256=sha256_file(args.split), labels_sha256=sha256_file(label_path),
        method="width-and-motion candidates; lift and physical contact require image review",
        calibration=asdict(calibration), totals=totals, episodes=report, previews=previews,
        audit=audit_summary(report, labels),
        review_sha256=sha256_file(args.review) if args.review else None))
    print(json.dumps(totals, ensure_ascii=False))


if __name__ == "__main__":
    main()
