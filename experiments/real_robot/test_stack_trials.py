"""Offline checks of provenance, failure accounting, recorder and video export."""
import json
from pathlib import Path
from shutil import which
import subprocess
from tempfile import TemporaryDirectory
import threading
import unittest
from unittest.mock import patch

import numpy as np

from .protocol import IMAGE_SHAPE, MODEL_CAMERAS
from .stack_trials import Trial, convert_video, finish, initialize, report


CONFIRMED = dict(placed=True, released=True, withdrawn=True, stable_seconds=3, no_intervention=True)
PROTOCOL = dict(protocol=dict(checkpoint="test", deadline_ms=500))


class TrialTests(unittest.TestCase):
    def setUp(self):
        tmp = TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.image = np.zeros(IMAGE_SHAPE, dtype=np.uint8)
        initialize(self.root, ["L8-right7", "L16-right7"], n=2)

    def session(self, model="L8-right7", mode="scored", meta=None):
        return Trial(self.root, model, mode, meta or PROTOCOL)

    def add_frames(self, trial):
        for camera in MODEL_CAMERAS:
            for stamp in (1, 100000001, 3000000001):
                trial.frame(camera, self.image, stamp)

    def test_paired_schedules_outcomes_and_protocol(self):
        with self.assertRaises(FileExistsError):
            initialize(self.root, ["BAR"])
        for mode in ("pilot", "observe"):
            with self.session(mode=mode) as trial:
                self.assertIsNone(trial.setup)
        self.assertEqual(report(self.root)["scores"]["L8-right7"]["started"], 0)
        with self.assertRaises(ValueError), self.session("L16-right7"):
            self.fail()
        with self.session() as trial:
            setup_one = trial.setup
            self.add_frames(trial)
            trial.event("published", target=[0.] * 7, stamp_ns=1)
            trial.event("settled", seconds=3.01)
            with self.assertRaises(RuntimeError):
                finish(self.root, "timeout")
            with self.assertRaises(RuntimeError), self.session(mode="pilot"):
                self.fail()
        pending = report(self.root)["scores"]["L8-right7"]
        self.assertTrue(pending["preliminary"])
        self.assertEqual(pending["started"], 1)
        self.assertEqual(pending["outcomes"], {"pending": 1})
        with self.assertRaises(ValueError), self.session():
            self.fail()
        for field in CONFIRMED:
            with self.assertRaises(ValueError):
                finish(self.root, "success", confirmation={**CONFIRMED, field: 2.9 if field == "stable_seconds" else False})
        finish(self.root, "success", confirmation=CONFIRMED)
        with self.session("L16-right7") as second:
            self.assertEqual(second.setup, setup_one)
        finish(self.root, "intervention")
        with self.assertRaisesRegex(ValueError, "configuration"), self.session("L16-right7", meta={"different": 1}):
            self.fail()
        with self.session("L16-right7") as third:
            self.assertNotEqual(third.setup, setup_one)
            third.fail("safety", "interlock")
        with self.assertRaises(TimeoutError), self.session() as fourth:
            self.assertEqual(fourth.setup, third.setup)
            raise TimeoutError("watchdog")
        result = report(self.root, export=True)
        self.assertEqual([r["result"] for r in result["trials"]], ["success", "intervention", "safety", "timeout"])
        self.assertIsNone(result["next"])
        self.assertAlmostEqual(result["scores"]["L8-right7"]["sr"], .5)
        self.assertAlmostEqual(result["scores"]["L8-right7"]["wilson95"][0], .09453, places=4)
        self.assertEqual(result["scores"]["L16-right7"]["sr"], 0)
        self.assertFalse(result["scores"]["L16-right7"]["preliminary"])

    def test_no_success_if_no_video_or_crash(self):
        with self.session() as trial:
            trial.event("prediction", plan=[[1., 2.]], elapsed_ms=10)
        with self.assertRaises(ValueError):
            finish(self.root, "success", confirmation=CONFIRMED)
        (trial.path / "stop.json").unlink()  # Simulate process death after opening the trial.
        with self.assertRaises(FileNotFoundError):
            finish(self.root, "success", confirmation=CONFIRMED)
        finish(self.root, "system")
        self.assertEqual(report(self.root)["scores"]["L8-right7"]["outcomes"], {"system": 1})

    def test_requires_expected_setup_and_published_commands(self):
        next_setup = report(self.root)["next"]["setup"]
        with self.assertRaisesRegex(ValueError, "Physical setup"), \
                Trial(self.root, "L8-right7", "scored", PROTOCOL, expected_setup=next_setup + 1):
            self.fail()
        self.assertEqual(report(self.root)["scores"]["L8-right7"]["started"], 0)
        with Trial(self.root, "L8-right7", "scored", PROTOCOL, expected_setup=next_setup) as trial:
            self.add_frames(trial)
            trial.event("settled", seconds=3.1)
        with self.assertRaisesRegex(ValueError, "cannot be scored"):
            finish(self.root, "success", confirmation=CONFIRMED)

    def test_background_exception_is_fatal_and_stays_in_denominator(self):
        with patch("PIL.Image.Image.save", side_effect=OSError("disk full")):
            with self.assertRaisesRegex(RuntimeError, "disk full"), self.session() as trial:
                trial.frame(MODEL_CAMERAS[0], self.image, 1)
                trial.writer.join(3)
                trial.check()
        self.assertIn("disk full", (trial.path / "stop.json").read_text())
        self.assertEqual(report(self.root)["scores"]["L8-right7"]["outcomes"], {"system": 1})
        with self.assertRaises(ValueError):
            finish(self.root, "success", confirmation=CONFIRMED)

    def test_bounded_capture_backlog_fails_closed(self):
        gate = threading.Event()
        with self.assertRaisesRegex(RuntimeError, "overflow"), self.session() as trial:
            with patch.object(trial, "slots", threading.BoundedSemaphore(1)), \
                    patch("PIL.Image.Image.save", side_effect=lambda *a, **k: gate.wait(1)):
                try:
                    trial.frame(MODEL_CAMERAS[0], self.image, 1)
                    trial.frame(MODEL_CAMERAS[1], self.image, 1)
                finally:
                    gate.set()

    @unittest.skipUnless(which("ffmpeg") and which("ffprobe"), "FFmpeg not installed")
    def test_video_export_preserves_capture_times(self):
        with self.session() as trial:
            self.add_frames(trial)
            trial.event("state", joint=[0., 1.])
        events = [json.loads(line) for line in (trial.path / "events.jsonl").read_text().splitlines()]
        self.assertEqual(events[-1]["fields"]["joint"], [0., 1.])
        self.assertEqual(sum(e["kind"] == "frame" for e in events), 6)
        convert_video(self.root, trial.path)
        for camera in MODEL_CAMERAS:
            pts = subprocess.check_output(["ffprobe", "-loglevel", "error", "-select_streams", "v",
                                           "-show_entries", "frame=pts_time", "-of", "json",
                                           str(trial.path / f"{camera}.mp4")])
            np.testing.assert_allclose([float(r["pts_time"]) for r in json.loads(pts)["frames"]], [0., .1, 3.])
