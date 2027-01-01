"""Stack Cans trial recorder and operator-scored register. No ROS or actuator dependencies."""
import argparse
from collections import Counter
from contextlib import closing, contextmanager, ExitStack
from datetime import datetime, timezone
import fcntl
import json
import math
import os
from pathlib import Path
from queue import Empty, Full, Queue
import random
import sqlite3
import subprocess
import tempfile
import threading
from time import monotonic_ns
from uuid import uuid4

import numpy as np
from PIL import Image

from .protocol import IMAGE_SHAPE, MODEL_CAMERAS

MODELS = ("L8-right7", "L16-right7", "BAR")
FAILURES = ("miss", "drop", "release", "placement", "timeout", "intervention", "safety", "system", "other")


def now():
    return datetime.now(timezone.utc).isoformat()


def encode(value):
    return json.dumps(value, ensure_ascii=False, allow_nan=False, sort_keys=True)


def save(path, fields):
    with path.open("x", encoding="utf-8") as stream:
        stream.write(encode(fields) + "\n")
        stream.flush()
        os.fsync(stream.fileno())


@contextmanager
def exclusive(root):
    root.mkdir(mode=0o700, parents=True, exist_ok=True)
    with (root / ".session.lock").open("a") as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError as exc:
            raise RuntimeError("Another session is still running in this directory") from exc
        yield


@contextmanager
def database(root):
    uri = (root / "trials.sqlite").resolve().as_uri() + "?mode=rw"
    with closing(sqlite3.connect(uri, uri=True)) as db, db:
        db.row_factory = sqlite3.Row
        yield db


def initialize(root, models, n=20, seed=101):
    if not models or not set(models) <= set(MODELS) or len(set(models)) != len(models) or not 1 <= n <= 10000:
        raise ValueError("Choose distinct supported models and a valid setup count")
    setups = list(range(1, n+1))
    random.Random(seed).shuffle(setups)
    with exclusive(root):
        (root / "trials.sqlite").touch(mode=0o600, exist_ok=False)
        with database(root) as db:
            db.execute("""CREATE TABLE trials(id INTEGER PRIMARY KEY, setup INTEGER, model TEXT,
                       directory TEXT UNIQUE, protocol TEXT, started TEXT, ended TEXT, result TEXT,
                       note TEXT, confirmation TEXT, UNIQUE(setup,model))""")
            for i, setup in enumerate(setups):
                k = i % len(models)
                db.executemany("INSERT INTO trials(setup,model) VALUES (?,?)",
                               [(setup, m) for m in models[k:] + models[:k]])


def begin(root, model, directory, protocol, expected_setup=None):
    if not isinstance(protocol, dict) or not protocol:
        raise ValueError("Pin the scored policy and experiment settings")
    with database(root) as db:
        row = db.execute("SELECT * FROM trials WHERE result IS NULL ORDER BY id LIMIT 1").fetchone()
        if not row or row["started"] or row["model"] != model:
            raise ValueError("No matching unstarted trial. Check status before running")
        if expected_setup is not None and row["setup"] != expected_setup:
            raise ValueError("Physical setup number differs from the next scheduled trial")
        previous = db.execute("SELECT protocol FROM trials WHERE model=? AND started IS NOT NULL LIMIT 1",
                              (model,)).fetchone()
        if previous and previous["protocol"] != encode(protocol):
            raise ValueError("Scored model configuration changed")
        db.execute("UPDATE trials SET directory=?, started=?, protocol=? WHERE id=?",
                   (directory, now(), encode(protocol), row["id"]))
        return row["id"], row["setup"]


def _finish(root, result, note, confirmation=None, directory=None):
    if result not in ("success", *FAILURES):
        raise ValueError("Unknown outcome")
    with database(root) as db:
        row = db.execute("SELECT * FROM trials WHERE started IS NOT NULL AND result IS NULL").fetchone()
        if not row or (directory and directory != row["directory"]):
            raise ValueError("No matching active trial")
        if result == "success":
            c = confirmation or {}
            seconds = c.get("stable_seconds", 0)
            if (not all(c.get(k) is True for k in ("placed", "released", "withdrawn", "no_intervention"))
                    or not math.isfinite(seconds) or seconds < 3):
                raise ValueError("Confirm placement, release, withdrawal, 3 s stability and no intervention")
            path = root / row["directory"]
            stop = json.loads((path / "stop.json").read_text())
            if (stop["id"] != row["id"] or stop["reason"] != "completed"
                    or stop.get("published", 0) == 0 or stop.get("settled_seconds", 0) < 3
                    or any(stop["video"][camera]["span_ns"] < 3_000_000_000
                           or (path / f"{camera}.mjpeg").stat().st_size == 0 for camera in MODEL_CAMERAS)):
                raise ValueError("Incomplete recording or abnormal stop cannot be scored as success")
        db.execute("UPDATE trials SET ended=?, result=?, note=?, confirmation=? WHERE id=?",
                   (now(), result, note, encode(confirmation), row["id"]))


def finish(root, result, note="", confirmation=None):
    with exclusive(root):
        _finish(root, result, note, confirmation)


def wilson(w, n):
    if not n:
        return None
    z, p = 1.95996398454, w/n
    center = (w + z*z/2) / (n + z*z)
    half = z * math.sqrt(n*p*(1-p) + z*z/4) / (n + z*z)
    return [max(0., center-half), min(1., center+half)]


def report(root, *, export=False):
    with database(root) as db:
        rows = [dict(r) for r in db.execute("SELECT * FROM trials ORDER BY id")]
    for row in rows:
        for key in ("protocol", "confirmation"):
            if row[key]:
                row[key] = json.loads(row[key])
    scores = {}
    for model in dict.fromkeys(r["model"] for r in rows):
        series = [r for r in rows if r["model"] == model]
        counts = Counter(r["result"] or "pending" for r in series if r["started"])
        w, n = counts["success"], sum(counts.values())
        scores[model] = dict(successes=w, started=n, planned=len(series), outcomes=dict(counts),
                             sr=w/n if n else None, wilson95=wilson(w, n) if not counts["pending"] else None,
                             preliminary=n < len(series) or bool(counts["pending"]))
    result = dict(scores=scores, next=next((r for r in rows if not r["result"]), None))
    if export:
        result["trials"] = rows
    return result


class Trial:
    """Use as a context around a whole session. Check writer health before each command."""
    def __init__(self, root, model, mode, metadata, *, expected_setup=None):
        if mode not in ("observe", "pilot", "scored") or model not in MODELS:
            raise ValueError("Invalid trial mode or model")
        self.root, self.model, self.mode = Path(root), model, mode
        self.metadata = metadata
        self.path = self.root / f"{mode}-{model}-{uuid4().hex}"
        self.expected_setup = expected_setup
        self.setup = self.id = None
        self.pending = Queue(maxsize=512)
        self.slots = threading.BoundedSemaphore(48)
        self.error = self.failure = None
        self.video = {key: dict(frames=0, span_ns=0) for key in MODEL_CAMERAS}
        self.done = threading.Event()
        self.published = 0
        self.settled_seconds = 0.
        self.writer = threading.Thread(target=self._write, daemon=True)

    def __enter__(self):
        self.files = ExitStack()
        try:
            self.files.enter_context(exclusive(self.root))
            self.path.mkdir(mode=0o700)
            self.log = self.files.enter_context((self.path / "events.jsonl").open("x", buffering=1))
            self.streams = {c: self.files.enter_context((self.path / f"{c}.mjpeg").open("xb"))
                            for c in MODEL_CAMERAS}
            if self.mode == "scored":
                self.id, self.setup = begin(self.root, self.model, self.path.name,
                                            self.metadata.get("protocol", self.metadata), self.expected_setup)
            save(self.path / "trial.json", dict(started=now(), model=self.model, mode=self.mode,
                                                id=self.id, setup=self.setup, metadata=self.metadata))
            self.writer.start()
            return self
        except BaseException as exc:
            try:
                if self.id is not None:
                    _finish(self.root, "system", str(exc), directory=self.path.name)
            finally:
                self.files.close()
            raise

    def check(self):
        if self.error is not None:
            raise RuntimeError(f"Trial recording failed: {self.error}") from self.error
        if self.done.is_set() or not self.writer.is_alive():
            raise RuntimeError("Recorder is not active")
        if self.failure:
            raise RuntimeError(f"Trial already failed: {self.failure}")

    def fail(self, reason, detail):
        if reason not in FAILURES:
            raise ValueError("Unknown trial failure")
        if self.failure is None:
            self.failure = reason, str(detail)

    def _enqueue(self, record, image=None):
        try:
            self.pending.put_nowait((record, image))
        except Full as exc:
            self.error = RuntimeError("Event queue overflow")
            raise self.error from exc

    def event(self, kind, **fields):
        self.check()
        try:
            self._enqueue(encode(dict(kind=kind, monotonic_ns=monotonic_ns(), fields=fields)))
        except Exception as exc:
            self.error = exc
            raise

    def frame(self, camera, image, stamp_ns):
        self.check()
        try:
            if (camera not in self.video or image.shape != IMAGE_SHAPE or image.dtype != np.uint8
                    or stamp_ns <= 0):
                raise ValueError("Invalid frame")
            if not self.slots.acquire(blocking=False):
                raise RuntimeError("Frame queue overflow")
            self._enqueue(dict(kind="frame", camera=camera, stamp_ns=int(stamp_ns),
                               monotonic_ns=monotonic_ns()), image.copy())
        except Exception as exc:
            self.error = exc
            raise

    def _write(self):
        try:
            while not self.done.is_set() or not self.pending.empty():
                try:
                    entry, image = self.pending.get(timeout=.05)
                except Empty:
                    continue
                if image is not None:
                    c = entry["camera"]
                    stream, stats = self.streams[c], self.video[c]
                    stamp = entry["stamp_ns"]
                    if stamp <= stats.get("last_ns", 0):
                        raise ValueError("Non-monotone camera stamps")
                    entry["offset"] = stream.tell()
                    Image.fromarray(image).save(stream, format="JPEG", quality=90)
                    stream.flush()
                    entry["bytes"] = stream.tell() - entry["offset"]
                    stats["frames"] += 1
                    stats["last_ns"] = stamp
                    stats["span_ns"] = stamp - stats.setdefault("first_ns", stamp)
                    entry = encode(entry)
                    self.slots.release()
                self.log.write(entry + "\n")
                if image is None:
                    record = json.loads(entry)
                    if record["kind"] == "published":
                        self.published += 1
                    elif record["kind"] == "settled" and self.published:
                        self.settled_seconds = float(record["fields"]["seconds"])
            for stream in (*self.streams.values(), self.log):
                os.fsync(stream.fileno())
        except BaseException as exc:
            self.error = exc

    def __exit__(self, exc_type, exc, tb):
        try:
            self.done.set()
            self.writer.join()
            if exc is not None:
                reason = ("intervention" if isinstance(exc, KeyboardInterrupt) else
                          "timeout" if isinstance(exc, TimeoutError) else "system")
                self.fail(reason, f"{exc_type.__name__}: {exc}")
            if self.error is not None:
                self.fail("system", str(self.error))
            reason, detail = self.failure or ("completed", "")
            try:
                save(self.path / "stop.json", dict(ended=now(), id=self.id, reason=reason, detail=detail,
                                                   video=self.video, writer_error=str(self.error or ""),
                                                   published=self.published, settled_seconds=self.settled_seconds))
            finally:
                if self.failure and self.id is not None:
                    _finish(self.root, reason, detail, directory=self.path.name)
            if self.error and exc is None:
                raise RuntimeError("Failed to record trial") from self.error
        finally:
            self.files.close()


def convert_video(root, attempt):
    """Decode MJPEG using the original ROS capture intervals, including frame gaps."""
    attempt = attempt.resolve()
    if attempt.parent != root.resolve() or not (attempt / "stop.json").is_file():
        raise ValueError("Provide the full path of a finished trial under ROOT")
    frames = {camera: [] for camera in MODEL_CAMERAS}
    with (attempt / "events.jsonl").open() as log:
        for line in log:
            item = json.loads(line)
            if item["kind"] == "frame":
                frames[item["camera"]].append(item)
    for camera, entries in frames.items():
        if not entries:
            raise ValueError(f"No frames for {camera}")
        output = attempt / f"{camera}.mp4"
        if output.exists():
            raise FileExistsError(output)
        with tempfile.TemporaryDirectory(dir=attempt) as temp:
            folder = Path(temp)
            playlist = folder / "timestamps.ffconcat"
            with (attempt / f"{camera}.mjpeg").open("rb") as stream, playlist.open("x") as index:
                print("ffconcat version 1.0", file=index)
                for i, frame in enumerate(entries):
                    stream.seek(frame["offset"])
                    jpg = folder / f"{i}.jpg"
                    jpg.write_bytes(stream.read(frame["bytes"]))
                    print("file", jpg.name, file=index)
                    print("option framerate 1000", file=index)
                    if i+1 < len(entries):
                        dt = entries[i+1]["stamp_ns"] - frame["stamp_ns"]
                        print("duration", f"{dt/1e9:.9f}", file=index)
            mp4 = folder / "out.mp4"
            subprocess.run(["ffmpeg", "-nostdin", "-loglevel", "error", "-xerror", "-f", "concat",
                            "-safe", "0", "-i", str(playlist), "-vsync", "vfr", "-c:v", "libx264",
                            "-pix_fmt", "yuv420p", "-movflags", "+faststart", str(mp4)], check=True)
            os.link(mp4, output)


def main():
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    parser.add_argument("root", type=Path)
    commands = parser.add_subparsers(dest="op", required=True)
    init = commands.add_parser("init")
    init.add_argument("models", choices=MODELS, nargs="+")
    init.add_argument("--n", type=int, default=20)
    init.add_argument("--seed", type=int, default=101)
    commands.add_parser("status")
    commands.add_parser("export")
    video = commands.add_parser("video")
    video.add_argument("attempt", type=Path)
    end = commands.add_parser("end", allow_abbrev=False)
    end.add_argument("result", choices=("success", *FAILURES))
    end.add_argument("--note", default="")
    for name in ("placed", "released", "withdrawn", "no-intervention"):
        end.add_argument("--" + name, action="store_true")
    end.add_argument("--stable-seconds", type=float, default=0)
    args = parser.parse_args()
    try:
        if args.op == "init":
            initialize(args.root, args.models, args.n, args.seed)
        elif args.op == "video":
            convert_video(args.root, args.attempt)
            return
        elif args.op == "end":
            confirmation = dict(placed=args.placed, released=args.released, withdrawn=args.withdrawn,
                                no_intervention=args.no_intervention, stable_seconds=args.stable_seconds)
            finish(args.root, args.result, args.note, confirmation)
        print(json.dumps(report(args.root, export=args.op == "export"), indent=2, ensure_ascii=False))
    except (ValueError, RuntimeError, OSError, sqlite3.Error, subprocess.CalledProcessError) as exc:
        parser.exit(1, f"Stack Cans register: {exc}\n")


if __name__ == "__main__":
    main()
