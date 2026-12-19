#!/usr/bin/env python3
"""CLI 数值参数与 --state 严格校验测试（使用 stub 后端，无需模型/ORT/NPU）。"""
import json
import os
import subprocess
import sys
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
BIN = Path(os.environ.get("ACT_INFER_BIN", str(ROOT / "build/act_infer")))
STATS = ROOT / "apps/act_infer/assets" / "stats.json"
IMAGE = ROOT / "apps/act_infer/assets" / "frame_000000.jpg"


class CLITest(unittest.TestCase):
    def run_cli(self, extra, with_base=True, env=None, stats=None):
        cmd = [str(BIN)]
        if with_base:
            cmd += [
                "--model", "dummy-model",
                "--stats", str(stats if stats is not None else STATS),
                "--image", str(IMAGE),
            ]
        cmd += extra
        run_env = os.environ.copy()
        if env:
            run_env.update(env)
        return subprocess.run(cmd, capture_output=True, text=True,
                              timeout=30, env=run_env)

    def assert_invalid(self, extra, option):
        p = self.run_cli(extra)
        self.assertNotEqual(p.returncode, 0,
                            f"expected failure for {extra}, stdout={p.stdout}")
        self.assertIn(option, p.stderr,
                      f"error message should mention {option}: {p.stderr!r}")

    def test_invalid_iters(self):
        bad = ["0", "-1", "abc", "1x", "", "1.5",
               "999999999999999999999999999999"]
        for value in bad:
            with self.subTest(value=value):
                self.assert_invalid(["--iters", value], "--iters")
        self.assert_invalid(["--iters"], "--iters")

    def test_invalid_warmup(self):
        for value in ["-1", "abc", "2x", "", "1.5", "999999999999999999999999"]:
            with self.subTest(value=value):
                self.assert_invalid(["--warmup", value], "--warmup")
        self.assert_invalid(["--warmup"], "--warmup")

    def test_invalid_core(self):
        for value in ["0", "4", "-1", "abc", "1x", "", "99", "99999999999999999999"]:
            with self.subTest(value=value):
                self.assert_invalid(["--core", value], "--core")
        self.assert_invalid(["--core"], "--core")

    def test_invalid_state(self):
        bad = [
            "", "1", "1,2,3", "1,2,", ",1", "1,", "1,,2", "1,2x", "1,2 ",
            "nan,0", "NaN,0", "inf,0", "-inf,0", "1e999,0", "0x1,2",
            "1;2", ",", " ",
        ]
        for value in bad:
            with self.subTest(value=value):
                self.assert_invalid(["--state", value], "--state")
        self.assert_invalid(["--state"], "--state")

    def test_missing_option_values(self):
        for option in ["--model", "--stats", "--image", "--backend",
                       "--dump-image"]:
            with self.subTest(option=option):
                # 先给齐必需参数，再把选项放在末尾且不带值
                p = self.run_cli([
                    "--model", "m", "--stats", str(STATS),
                    "--image", str(IMAGE), option,
                ], with_base=False)
                self.assertNotEqual(p.returncode, 0)
                self.assertIn(option, p.stderr)

    def test_valid_json_output(self):
        p = self.run_cli([
            "--state", "-0.1,0.2", "--iters", "2", "--warmup", "1",
            "--core", "3", "--json",
        ])
        self.assertEqual(p.returncode, 0, p.stderr)
        lines = [line for line in p.stdout.splitlines() if line.strip()]
        payload = json.loads(lines[-1])
        self.assertEqual(payload["direction"], "straight")
        self.assertEqual(payload["iters"], 2)
        self.assertEqual(len(payload["first_step"]), 3)
        self.assertAlmostEqual(payload["first_step"][0], 0.2, places=5)
        self.assertAlmostEqual(payload["first_step"][1], 0.2, places=5)

    def test_non_finite_backend_output_rejected(self):
        for mode in ("nan", "inf"):
            with self.subTest(mode=mode):
                p = self.run_cli(["--json"], env={"ACT_STUB_ACTION": mode})
                self.assertNotEqual(p.returncode, 0, p.stdout + p.stderr)
                self.assertIn("非有限", p.stderr)
                self.assertNotIn('{"backend"', p.stdout)

    def test_denormalization_overflow_rejected(self):
        import tempfile
        stats = {
            "observation.state": {"q01": [-0.079, 0.0], "q99": [0.2, 0.2]},
            "action": {"q01": [-3.0e38, 0.0, 0.0],
                       "q99": [3.0e38, 0.2, 0.0]},
        }
        with tempfile.TemporaryDirectory() as td:
            p = Path(td) / "overflow_stats.json"
            p.write_text(json.dumps(stats))
            r = self.run_cli(["--json"], stats=p, env={"ACT_STUB_ACTION": "finite"})
        self.assertNotEqual(r.returncode, 0, r.stdout + r.stderr)
        self.assertIn("非有限", r.stderr)
        self.assertNotIn('{"backend"', r.stdout)

    def test_image_list_batch_mode(self):
        import tempfile
        with tempfile.TemporaryDirectory() as td:
            lst = Path(td) / "list.txt"
            lst.write_text(f"{IMAGE}\n{IMAGE}\n")
            p = self.run_cli([
                "--model", "dummy-model", "--stats", str(STATS),
                "--image-list", str(lst), "--iters", "2", "--json",
            ], with_base=False)
            self.assertEqual(p.returncode, 0, p.stderr)
            lines = [json.loads(x) for x in p.stdout.splitlines()
                     if x.strip().startswith("{")]
            self.assertEqual(len(lines), 2)
            for d in lines:
                self.assertEqual(d["direction"], "straight")
                self.assertEqual(d["iters"], 2)
                self.assertEqual(len(d["first_step"]), 3)

            bad = Path(td) / "list_bad.txt"
            bad.write_text(f"{Path(td) / 'missing.jpg'}\n{IMAGE}\n")
            p = self.run_cli([
                "--model", "dummy-model", "--stats", str(STATS),
                "--image-list", str(bad), "--json",
            ], with_base=False)
            self.assertNotEqual(p.returncode, 0)
            objs = [json.loads(x) for x in p.stdout.splitlines()
                    if x.strip().startswith("{")]
            self.assertEqual(len(objs), 2)
            self.assertIn("error", objs[0])
            self.assertEqual(objs[1]["direction"], "straight")

    def test_valid_default(self):
        p = self.run_cli([])
        self.assertEqual(p.returncode, 0, p.stderr)
        self.assertIn("direction=straight", p.stdout)
        self.assertIn("inference_ms=", p.stdout)
        p = self.run_cli(["--help"], with_base=False)
        self.assertEqual(p.returncode, 0)


if __name__ == "__main__":
    unittest.main()
