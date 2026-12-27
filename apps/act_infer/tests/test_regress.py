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

ROOT = Path(__file__).resolve().parents[3]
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
elif "bad_first_len" in name:
    print(json.dumps({"direction": "left", "first_step": [0, 0]}))
elif "bad_first_elem" in name:
    print(json.dumps({"direction": "left", "first_step": [0, "x", 0]}))
elif "bad_first_nan" in name:
    print(json.dumps({"direction": "left", "first_step": [0, float("nan"), 0]}))
elif "bad_inference" in name:
    print(json.dumps({"direction": "left", "first_step": [0, 0, 0],
                      "inference_ms": "bad", "preprocess_ms": 0.2}))
elif "bad_preprocess" in name:
    print(json.dumps({"direction": "left", "first_step": [0, 0, 0],
                      "inference_ms": 1.0, "preprocess_ms": []}))
elif "bad_metric_inf" in name:
    print(json.dumps({"direction": "left", "first_step": [0, 0, 0],
                      "inference_ms": float("inf"), "preprocess_ms": 0.2}))
elif "valid_minimal" in name:
    print(json.dumps({"direction": "left", "first_step": [1, 2, 3]}))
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
            stats=ROOT / "apps/act_infer/assets" / "stats.json",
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
            ("x_bad_first_len", "first_step length"),
            ("x_bad_first_elem", "first_step[1]"),
            ("x_bad_first_nan", "first_step[1]"),
            ("x_bad_inference", "inference_ms"),
            ("x_bad_preprocess", "preprocess_ms"),
            ("x_bad_metric_inf", "inference_ms"),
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
        result = self.mod.run_one(self.make_args(), "x_valid_minimal", "left")
        self.assertTrue(result["ok"])
        self.assertEqual(result["first_step"], [1, 2, 3])

    def test_batch_reports_errors_and_continues(self):
        names = ["bad_json", "no_direction", "no_first", "bad_inference",
                 "valid"]
        for name in names:
            (self.frames / f"frame_{name}.jpg").write_bytes(b"")
        ref = {
            "frames": [
                {"frame": f"frame_{name}.jpg", "direction": "left"}
                for name in names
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
        self.assertEqual(report["total"], 5)
        self.assertEqual(report["ok"], 1)
        self.assertEqual(report["mismatched"], 0)
        self.assertEqual(report["errors"], 4)
        err_frames = {e["frame"]: e for e in report["error_frames"]}
        self.assertEqual(len(err_frames), 4)
        for frame in ["frame_bad_json", "frame_no_direction",
                      "frame_no_first", "frame_bad_inference"]:
            self.assertIn(frame, err_frames)
            self.assertIn("expected", err_frames[frame])
            self.assertTrue(err_frames[frame]["error"])

    def test_require_full_exact_frame_set_and_limit_conflict(self):
        base = [sys.executable, str(REGRESS), "--model", "dummy",
                "--frames-dir", str(self.frames)]

        def run_ref(frames, extra=()):
            ref_path = self.tmpdir / "ref_full.json"
            ref_path.write_text(json.dumps({"frames": frames}))
            return subprocess.run(
                base + ["--reference", str(ref_path),
                        "--out", str(self.tmpdir / "r.json")] + list(extra),
                capture_output=True, text=True, timeout=30)

        def frames_for(names):
            return [{"frame": n, "direction": "left"} for n in names]

        expected = [f"frame_{i:06d}.jpg" for i in range(666)]
        # 666 个错误名字
        wrong = [f"bad_{i:06d}.jpg" for i in range(666)]
        p = run_ref(frames_for(wrong), ["--require-full"])
        self.assertNotEqual(p.returncode, 0)
        self.assertIn("--require-full", p.stderr)
        # 缺一帧
        p = run_ref(frames_for(expected[:-1]), ["--require-full"])
        self.assertNotEqual(p.returncode, 0)
        self.assertIn("缺少 1 帧", p.stderr)
        # 多一帧
        p = run_ref(frames_for(expected + ["frame_999999.jpg"]), ["--require-full"])
        self.assertNotEqual(p.returncode, 0)
        self.assertIn("多出 1 帧", p.stderr)
        # 重复帧
        p = run_ref(frames_for(expected[:-1] + [expected[0]]), ["--require-full"])
        self.assertNotEqual(p.returncode, 0)
        self.assertIn("重复", p.stderr)
        # --require-full 与 --limit 冲突
        p = run_ref(frames_for(expected), ["--require-full", "--limit", "5"])
        self.assertNotEqual(p.returncode, 0)
        self.assertIn("--require-full", p.stderr)

    def test_batch_mode_reports_and_continues(self):
        batch_bin = self.tmpdir / "fake_batch.py"
        batch_bin.write_text(
            "#!/usr/bin/env python3\n"
            "import json, os, sys\n"
            "args=sys.argv[1:]\n"
            "paths=open(args[args.index('--image-list')+1]).read().splitlines()\n"
            "for image in paths:\n"
            "  name=os.path.basename(image)\n"
            "  if 'bad_json' in name: print('{\"direction\":'); continue\n"
            "  print(json.dumps({'image':image,'direction':'left',"
            "'first_step':[0,0,0],'inference_ms':1.0,'preprocess_ms':0.1}))\n")
        batch_bin.chmod(0o755)
        frames_dir = self.tmpdir / "batch_frames"
        frames_dir.mkdir()
        names = ["frame_a.jpg", "frame_bad_json.jpg", "frame_b.jpg"]
        for n in names:
            (frames_dir / n).write_bytes(b"")
        ref = {"frames": [{"frame": n, "direction": "left"} for n in names]}
        ref_path = self.tmpdir / "batch_ref.json"
        ref_path.write_text(json.dumps(ref))
        out = self.tmpdir / "batch_report.json"
        p = subprocess.run([
            sys.executable, str(REGRESS), "--binary", str(batch_bin),
            "--model", "dummy", "--reference", str(ref_path),
            "--frames-dir", str(frames_dir), "--out", str(out),
            "--batch", "--jobs", "2",
        ], capture_output=True, text=True, timeout=60)
        self.assertEqual(p.returncode, 1, p.stderr)
        report = json.loads(out.read_text())
        self.assertEqual(report["total"], 3)
        self.assertEqual(report["ok"], 2)
        self.assertEqual(report["errors"], 1)
        self.assertEqual(report["error_frames"][0]["frame"], "frame_bad_json")

    def test_batch_nonzero_exit_invalidates_already_printed_results(self):
        mod = load_regress()
        batch_bin = self.tmpdir / "crash_after_json.py"
        batch_bin.write_text(
            "#!/usr/bin/env python3\n"
            "import json, sys\n"
            "args=sys.argv[1:]\n"
            "paths=open(args[args.index('--image-list')+1]).read().splitlines()\n"
            "for p in paths:\n"
            "  print(json.dumps({'image':p,'direction':'left','first_step':[0,0,0]}), flush=True)\n"
            "print('batch boom', file=sys.stderr)\n"
            "sys.exit(3)\n")
        batch_bin.chmod(0o755)
        frames = [{"frame": f"frame_{i}.jpg", "direction": "left"}
                  for i in range(3)]
        args = SimpleNamespace(
            binary=str(batch_bin), model="dummy", stats="stats.json",
            frames_dir=self.tmpdir, core=None, backend="rknn", ld_path="",
            timeout=5)
        out = mod.run_batch(args, frames)
        self.assertEqual(len(out), 3)
        for item in out:
            self.assertIn("error", item)
            self.assertIn("3", item["error"])
            self.assertIn("batch boom", item["error"])

    def test_batch_timeout_is_capped(self):
        mod = load_regress()
        recorded = []

        class FakeCompleted:
            returncode = 0
            stdout = ""
            stderr = ""

        class FakeSubprocess:
            TimeoutExpired = subprocess.TimeoutExpired

            @staticmethod
            def run(cmd, **kwargs):
                recorded.append(kwargs.get("timeout"))
                return FakeCompleted()

        frames = [{"frame": f"frame_{i:06d}.jpg", "direction": "left"}
                  for i in range(222)]
        args = SimpleNamespace(
            binary="dummy", model="m", stats="s",
            frames_dir=self.tmpdir, core=None, backend="rknn", ld_path="",
            timeout=300)
        orig_subprocess = mod.subprocess
        mod.subprocess = FakeSubprocess
        try:
            mod.run_batch(args, frames)
            args.timeout = 3600
            mod.run_batch(args, frames)
            args.timeout = 300
            mod.run_batch(args, frames[:1])
        finally:
            mod.subprocess = orig_subprocess
        self.assertEqual(recorded, [900, 3600, 300])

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
