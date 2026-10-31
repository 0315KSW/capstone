"""Synthetic fixtures verify preprocessing independently of cameras and datasets."""
import contextlib
import importlib.util
import io
import json
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
SPEC = importlib.util.spec_from_file_location("keypoints", ROOT / "tools" / "keypoints.py")
KEYPOINTS = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(KEYPOINTS)


def frame(x, y, *, people_list=False):
    person = {"hand_right_keypoints_2d": [value for _ in range(21) for value in (x, y, 0.8)]}
    return {"people": [person] if people_list else person}


def write_frame(directory, number, data):
    directory.mkdir(parents=True, exist_ok=True)
    (directory / f"frame_{number}.json").write_text(json.dumps(data), encoding="utf-8")


class KeypointTests(unittest.TestCase):
    def setUp(self):
        work = ROOT / ".test-work"
        work.mkdir(exist_ok=True)
        self.temporary = tempfile.TemporaryDirectory(dir=work)
        self.addCleanup(self.temporary.cleanup)
        self.root = Path(self.temporary.name)

    def test_normalization_and_natural_frame_order(self):
        for number in (10, 2, 1):
            write_frame(self.root, number, frame(number * 192, 540))
        result = KEYPOINTS.convert_folder(self.root, frames=3)
        self.assertEqual(result.shape, (3, 42))
        self.assertEqual(result.dtype, np.float32)
        np.testing.assert_allclose(result[:, 0], [0.1, 0.2, 1.0])
        np.testing.assert_allclose(result[:, 1], [0.5, 0.5, 0.5])

    def test_single_person_list_schema(self):
        write_frame(self.root, 1, frame(960, 540, people_list=True))
        np.testing.assert_allclose(KEYPOINTS.convert_folder(self.root, frames=1), 0.5)

    def test_incomplete_sequence_is_rejected(self):
        write_frame(self.root, 1, frame(960, 540))
        with self.assertRaisesRegex(ValueError, "Need 30 frames"):
            KEYPOINTS.convert_folder(self.root)

    def test_invalid_landmarks_are_rejected(self):
        cases = [[], {"people": []}, {"people": [{}, {}]}, {"people": {}},
                 {"people": {"hand_right_keypoints_2d": [1] * 60}}, frame(float("nan"), 0)]
        for data in cases:
            with self.subTest(data=data):
                write_frame(self.root, 1, data)
                with self.assertRaises(ValueError):
                    KEYPOINTS.convert_folder(self.root, frames=1)

    def test_zero_or_invalid_dimensions_are_rejected(self):
        for options in ({"frames": 0}, {"width": 0}, {"height": -1}, {"width": float("inf")}):
            with self.subTest(options=options), self.assertRaises(ValueError):
                KEYPOINTS.convert_folder(self.root, **options)

    def test_output_cannot_be_overwritten(self):
        output = self.root / "sequence.npy"
        expected = np.ones((30, 42), dtype=np.float32)
        KEYPOINTS.save_sequence(output, expected)
        with self.assertRaises(FileExistsError):
            KEYPOINTS.save_sequence(output, np.zeros((30, 42)))
        np.testing.assert_array_equal(np.load(output, allow_pickle=False), expected)

    def test_inspection_rejects_object_and_nonfinite_arrays(self):
        output = self.root / "sequence.npy"
        for array in (np.full((30, 42), np.nan), np.ones((3, 42)), np.array([{}], dtype=object)):
            np.save(output, array)
            with self.subTest(dtype=str(array.dtype)), self.assertRaises(ValueError):
                KEYPOINTS.inspect_sequence(output)

    def test_batch_view_filter_and_cli_inspection(self):
        source = self.root / "source"
        for view in ("F", "R"):
            write_frame(source / ("NIA_SL_WORD1520_REAL01_" + view), 1, frame(960, 540))
        output = self.root / "output"
        with contextlib.redirect_stdout(io.StringIO()):
            status = KEYPOINTS.main(["batch", str(source), str(output), "--frames", "1", "--view", "F"])
            checked = KEYPOINTS.main(["inspect", str(output), "--frames", "1"])
        self.assertEqual((status, checked), (0, 0))
        self.assertEqual([p.name for p in output.glob("*.npy")], ["NIA_SL_WORD1520_REAL01_F.npy"])

    def test_batch_reports_incomplete_folder_and_no_overwrite(self):
        source = self.root / "source"
        write_frame(source / "NIA_SL_WORD0001_REAL01_F", 1, frame(960, 540))
        output = self.root / "output"
        with contextlib.redirect_stdout(io.StringIO()):
            status = KEYPOINTS.main(["batch", str(source), str(output), "--frames", "2"])
        self.assertEqual(status, 1)
        self.assertFalse(output.exists())
        output.mkdir()
        protected = output / "NIA_SL_WORD0001_REAL01_F.npy"
        protected.write_bytes(b"preserve")
        with contextlib.redirect_stderr(io.StringIO()):
            status = KEYPOINTS.main(["batch", str(source), str(output), "--frames", "1"])
        self.assertEqual(status, 1)
        self.assertEqual(protected.read_bytes(), b"preserve")

    def test_convert_and_inspect_command_line(self):
        source = self.root / "frames"
        write_frame(source, 1, frame(960, 540))
        output = self.root / "sequence.npy"
        command = [sys.executable, "-B", str(ROOT / "tools" / "keypoints.py")]
        converted = subprocess.run(command + ["convert", str(source), str(output), "--frames", "1"],
                                   text=True, capture_output=True, check=True)
        checked = subprocess.run(command + ["inspect", str(output), "--frames", "1"],
                                 text=True, capture_output=True, check=True)
        self.assertEqual(json.loads(converted.stdout)["shape"], [1, 42])
        self.assertEqual(json.loads(checked.stdout)["checked"], 1)


if __name__ == "__main__":
    unittest.main()
