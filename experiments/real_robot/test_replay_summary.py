"""Check that a report can't mix incompatible evaluated Tree checkpoints."""

import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

from .data import sha256_file
from .offline import PREMATURE_RELEASE_SCOPE
from .replay_summary import summarize, TREE_REPLAYS


def save(path, value):
    path.write_text(json.dumps(value))
    return sha256_file(path)


class ReplaySummaryTests(unittest.TestCase):
    def test_rejects_mixed_checkpoints_even_when_stage_and_starts_match(self):
        with TemporaryDirectory() as directory:
            root = Path(directory)
            tree_run, bar_run, replay = (root / name for name in ("tree", "bar", "dev"))
            for path in (tree_run, bar_run, replay):
                path.mkdir()
            split, labels, events = (root / (name + ".json") for name in ("split", "labels", "events"))
            split_hash, labels_hash, events_hash = (save(path, {"file": path.stem})
                                                    for path in (split, labels, events))
            bar = dict(task="stack_cans", split_sha256=split_hash, weights_sha256="bar_weights",
                       codec_weights_sha256="codec_weights", reload_verified=True)
            bar_manifest = save(bar_run / "train.json", bar)
            common = dict(task=bar["task"], partition="dev", status="completed", split_sha256=split_hash,
                          evaluation_bank_sha256="bank", windows=128, horizon=20, execute=8,
                          motion_rad_per_command=.01)
            timing = {"gripper_switch_timing": {"premature_release_scope": PREMATURE_RELEASE_SCOPE}}
            parent = dict(bar_report_sha256=bar_manifest, bar_weights_sha256="bar_weights")
            save(replay / "hold.json", dict(common, policy="hold", checkpoint_id="hold_current_right_state",
                                           paths_verified={}, metrics={}))
            save(replay / "bar.json", dict(common, policy="bar", checkpoint_id="bar_weights",
                                           paths_verified=dict(parent, codec_weights_sha256="codec_weights"),
                                           grip_events_sha256=events_hash, metrics=timing))
            manifests = {stage: save(tree_run / f"{stage}.json", dict(
                stage=stage, weights_sha256=stage + "_weights", split_sha256=split_hash, labels_sha256=labels_hash,
                bar_weights_sha256="bar_weights", bar_config_sha256=bar_manifest, reload_verified=True))
                for stage in ("final_only", "joint")}
            for label, (stage, depth) in TREE_REPLAYS.items():
                weights = stage + "_weights"
                provenance = dict(parent, stage=stage, depth=depth, labels_sha256=labels_hash,
                                  tree_weights_sha256=weights, tree_report_sha256=manifests[stage])
                save(replay / f"{label}.json", dict(common, policy="tree", checkpoint_id=weights,
                     paths_verified=provenance, labels_sha256=labels_hash, grip_events_sha256=events_hash,
                     metrics=timing))
            result = summarize(replay, bar_run, tree_run, split, labels, events)
            self.assertEqual(result["checkpoints"]["tree_L8"]["checkpoint_id"], "joint_weights")
            path = replay / "tree_L16.json"
            record = json.loads(path.read_text())
            record["checkpoint_id"] = record["paths_verified"]["tree_weights_sha256"] = "another_joint_weights"
            save(path, record)
            with self.assertRaisesRegex(ValueError, r"tree_L16\.json.*selected checkpoint"):
                summarize(replay, bar_run, tree_run, split, labels, events)
