"""Run with python3 tools/test_make_hq_dataset.py (requires NumPy)."""
import json
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

SCRIPT = Path(__file__).with_name("make_hq_dataset.py")

CALIB = {
    "cameras": [
        {"name": "left", "intrinsic": {"fl_x": 785.6572, "fl_y": 785.9985,
                                       "cx": 1448.8664, "cy": 1449.2693},
         "distortion": {"params": {"k1": 0.0821305, "k2": -0.0118242,
                                   "k3": -0.0034225, "k4": 0.0001044}}},
        {"name": "right", "intrinsic": {"fl_x": 789.9702, "fl_y": 789.8969,
                                        "cx": 1453.5991, "cy": 1448.8837},
         "distortion": {"params": {"k1": 0.0828045, "k2": -0.0134522,
                                   "k3": -0.0020376, "k4": -0.0002917}}},
    ]
}


class MakeHqDatasetTest(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        root = Path(self.tmp.name)
        self.root = root

        # v66 pose run: sparse_gs/0 with the three files spirula reads
        pose = root / "pose" / "sparse_gs" / "0"
        pose.mkdir(parents=True)
        (pose / "images.txt").write_text(
            "# Image list with two lines of data per image:\n"
            "1 1 0 0 0 0 0 0 1 left/1.jpg\n\n"
            "2 1 0 0 0 0 0 0 2 right/1.jpg\n\n")
        (pose / "points3D.txt").write_text(
            "# 3D point list with one line of data per point:\n"
            "1 0 0 0 255 255 255 0.5 1 0 2 0\n")

        # fisheye originals
        for side in ("left", "right"):
            d = root / "fish" / side
            d.mkdir(parents=True)
            (d / "1.jpg").write_bytes(b"\xff\xd8\xff\xd9")

        (root / "calib.json").write_text(json.dumps(CALIB))
        self.out = root / "hq"

    def tearDown(self):
        self.tmp.cleanup()

    def run_script(self):
        subprocess.run(
            [sys.executable, str(SCRIPT),
             "--pose-run", str(self.root / "pose"),
             "--fisheye", str(self.root / "fish"),
             "--calibration", str(self.root / "calib.json"),
             "--out", str(self.out)],
            check=True, capture_output=True)

    def test_camera_becomes_opencv_fisheye(self):
        self.run_script()
        lines = (self.out / "sparse" / "0" / "cameras.txt").read_text().splitlines()
        rows = [l for l in lines if not l.startswith("#")]
        self.assertEqual(len(rows), 2)
        left = rows[0].split()
        self.assertEqual(left[1], "OPENCV_FISHEYE")
        self.assertEqual((left[2], left[3]), ("2912", "2912"))
        self.assertAlmostEqual(float(left[4]), 785.6572, places=4)
        self.assertAlmostEqual(float(left[11]), 0.0001044, places=6)

    def test_poses_copied_unchanged(self):
        self.run_script()
        src = (self.root / "pose" / "sparse_gs" / "0" / "images.txt").read_bytes()
        dst = (self.out / "sparse" / "0" / "images.txt").read_bytes()
        self.assertEqual(src, dst, "位姿必须字节照抄")

    def test_points_are_txt_because_parser_ignores_ply(self):
        self.run_script()
        self.assertTrue((self.out / "sparse" / "0" / "points3D.txt").is_file())

    def test_images_linked_per_side(self):
        self.run_script()
        for side in ("left", "right"):
            link = self.out / "images" / side / "1.jpg"
            self.assertTrue(link.is_symlink(), f"{side} 应为软链到鱼眼原图")
            self.assertTrue(link.resolve().is_file())


if __name__ == "__main__":
    unittest.main()
