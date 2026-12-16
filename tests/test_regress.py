#!/usr/bin/env python3
"""regress.py 单帧输出异常与参数范围校验测试。"""
import importlib.util
import json
import os
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace

ROOT = Path(__file__).resolve().parents[1]
REGRESS = ROOT / "tools" / "regress.py"


def load_regress():
    spec = importlib.util.spec_from_file_location("regress_mod", REGRESS)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


FAKE_BINARY = r'''#!/usr/bin/env python3
import json, os, sys
args = sys.argv[1:]
image = args[args.index("--image") + 1]
name = os.path.basename(image)
if "bad_json" in name:
    print('{"direction":')
elif "no_direction" in name:
    print(json.dumps({"first_step": [0, 0, 0]}))
elif "no_first" in name:
    print(json.dumps({"direction": "left"}))
elif "non_dict" in name:
    print("[1,2,3]")
elif "wrong_direction_type" in name:
    print(json.dumps({"direction": 123, "first_step": [0, 0, 0]}))
else:
    print(json.dumps({"direction": "left", "first_step": [0, 0, 0],
                      "inference_ms": 1.5, "preprocess_ms": 0.2}))
'''


class RegressTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.mod = load_regress()
        cls.tmp = tempfile.TemporaryDirectory()
        cls.tmpdir = Path(cls.tmp.name)
        cls.fake = cls.tmpdir / "fake_bin.py"
        cls.fake.write_text(FAKE_BINARY)
        cls.fake.chmod(0o755)
        cls.frames = cls.tmpdir / "frames"
        cls.frames.mkdir()

    @classmethod
    def tearDownClass(cls):
        cls.tmp.cleanup()

    def make_args(self):
        return SimpleNamespace(
            binary=str(self.fake),
            model="dummy",
            stats=ROOT / "assets" / "stats.json",
            frames_dir=self.frames,
            backend="ort",
            core=0,
            ld_path="",
            timeout=10,
        )

    def test_run_one_invalid_json_and_missing_fields(self):
        args = self.make_args()
        for frame, needle in [
            ("x_bad_json", "invalid json"),
            ("x_no_direction", "direction"),
            ("x_no_first", "first_step"),
            ("x_non_dict", "json"),
            ("x_wrong_direction_type", "direction type"),
        ]:
            with self.subTest(frame=frame):
                result = self.mod.run_one(args, frame, "left")
                self.assertIn("error", result)
                self.assertEqual(result["frame"], frame)
                self.assertEqual(result["expected"], "left")
                self.assertIn(needle, result["error"])
                self.assertNotIn("ok", result)

    def test_run_one_valid(self):
        result = self.mod.run_one(self.make_args(), "x_valid", "left")
        self.assertTrue(result["ok"])
        self.assertEqual(result["got"], "left")
        self.assertEqual(result["first_step"], [0, 0, 0])

    def test_batch_reports_errors_and_continues(self):
        for name in ["bad_json", "no_direction", "no_first", "valid"]:
            (self.frames / f"frame_{name}.jpg").write_bytes(b"")
        ref = {
            "frames": [
                {"frame": "frame_bad_json.jpg", "direction": "left"},
                {"frame": "frame_no_direction.jpg", "direction": "left"},
                {"frame": "frame_no_first.jpg", "direction": "left"},
                {"frame": "frame_valid.jpg", "direction": "left"},
            ]
        }
        ref_path = self.tmpdir / "ref.json"
        ref_path.write_text(json.dumps(ref))
        out = self.tmpdir / "report.json"
        p = subprocess.run([
            sys.executable, str(REGRESS),
            "--binary", str(self.fake),
            "--model", "dummy",
            "--reference", str(ref_path),
            "--frames-dir", str(self.frames),
            "--out", str(out),
            "--jobs", "2",
        ], capture_output=True, text=True, timeout=60)
        self.assertEqual(p.returncode, 1, p.stderr)
        self.assertTrue(out.is_file(), "report must still be written")
        report = json.loads(out.read_text())
        self.assertEqual(report["total"], 4)
        self.assertEqual(report["ok"], 1)
        self.assertEqual(report["mismatched"], 0)
        self.assertEqual(report["errors"], 3)
        err_frames = {e["frame"]: e for e in report["error_frames"]}
        self.assertEqual(len(err_frames), 3)
        for frame in ["frame_bad_json", "frame_no_direction", "frame_no_first"]:
            self.assertIn(frame, err_frames)
            self.assertIn("expected", err_frames[frame])
            self.assertTrue(err_frames[frame]["error"])

    def test_argument_validation(self):
        base = [sys.executable, str(REGRESS), "--model", "dummy"]
        cases = [
            (["--jobs", "0"], "--jobs"),
            (["--jobs", "-1"], "--jobs"),
            (["--timeout", "0"], "--timeout"),
            (["--timeout", "-5"], "--timeout"),
            (["--limit", "-1"], "--limit"),
        ]
        for extra, option in cases:
            with self.subTest(extra=extra):
                p = subprocess.run(base + extra, capture_output=True, text=True,
                                   timeout=30)
                self.assertNotEqual(p.returncode, 0)
                self.assertIn(option, p.stderr)


if __name__ == "__main__":
    unittest.main()
