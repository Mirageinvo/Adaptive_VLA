"""Contract tests for PiPER action alignment, image channels and episode splits."""

from io import BytesIO
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

import h5py
import numpy as np
from PIL import Image

from .data import ATTRS, CAMERAS, SCHEMA, Windows, audit_directory, audit_episode, freeze_split, sha256_file


TASK = "pick_place_green_beans"


def make_episode(path, offset, *, shifted=False):
    count = 5
    state = (np.arange(14, dtype=np.float32) + offset + np.arange(count + 1, dtype=np.float32)[:, None])
    stamps = np.repeat(1_790_000_000 + np.arange(count + 1, dtype=np.float64)[:, None] / 30, 7, axis=1)
    with h5py.File(path, "w") as file:
        file.attrs.update(task=TASK, **ATTRS)
        file["observations/qpos"] = state[:-1]
        file["action"] = state[:-1] if shifted else state[1:]
        file["timestamps"] = stamps[:-1]
        file["action_timestamps"] = stamps[1:, 3:]
        for index, name in enumerate(CAMERAS):
            stream = BytesIO()
            Image.new("RGB", (640, 480), (30 + index * 70, 0, 0)).save(stream, format="JPEG")
            images = file.create_dataset(f"observations/images/{name}", (count,), dtype=h5py.vlen_dtype("uint8"))
            for row in range(count):
                images[row] = np.frombuffer(stream.getvalue(), dtype=np.uint8)


class DataTests(unittest.TestCase):
    def test_alignment_and_tail(self):
        with TemporaryDirectory() as directory:
            root = Path(directory)
            path = root / "episode_0.hdf5"
            make_episode(path, 0)
            self.assertEqual(audit_episode(path, TASK, decode_all=True)["rows"], 5)
            entry = dict(file=path.name, rows=5, sha256=sha256_file(path))
            split = dict(schema=SCHEMA, task=TASK, partitions=dict(train=[entry]))
            window = Windows(root, split, "train")
            first, last = window[0], window[4]
            np.testing.assert_array_equal(first["state"], np.arange(7, 14))
            self.assertEqual(first["state"].shape, (7,))
            self.assertEqual(first["target"].shape, (20, 7))
            np.testing.assert_array_equal(first["target"][0], np.arange(8, 15))
            np.testing.assert_array_equal(last["target"][0], np.arange(12, 19))
            self.assertEqual(int(last["valid"].sum()), 1)
            np.testing.assert_array_equal(last["target"][1:], 0)
            self.assertEqual(last["action_timestamps"].dtype, np.dtype("float64"))
            self.assertAlmostEqual(last["action_timestamps"][0, 0] - last["timestamps"][3], 1/30, places=6)
            self.assertLess(first["images"][0, 0, 0, 0], first["images"][1, 0, 0, 0])
            with self.assertRaises(IndexError):
                window[len(window)]

    def test_audit_and_group_split(self):
        with TemporaryDirectory() as directory:
            root = Path(directory)
            for i in range(6):
                make_episode(root / f"episode_{i}.hdf5", i, shifted=i == 5)
            (root / "episode_6.hdf5").write_bytes((root / "episode_0.hdf5").read_bytes())
            audit = audit_directory(root, TASK, decode_all=True)
            self.assertEqual([e["file"] for e in audit["episodes"] if e["status"] == "excluded"],
                             ["episode_5.hdf5", "episode_6.hdf5"])
            groups = {f"episode_{i}.hdf5": i // 2 for i in range(5)}
            split = freeze_split(audit, seed=101, dev=1, test=1, groups=groups)["partitions"]
            splits_per_group = {group: [name for name, rows in split.items()
                                        if any(row["group"] == group for row in rows)]
                                for group in set(groups.values())}
            self.assertTrue(all(len(names) == 1 for names in splits_per_group.values()))
            self.assertEqual(sum(map(len, split.values())), 5)


if __name__ == "__main__":
    unittest.main()
