#!/usr/bin/env python3
"""tools/licheerv/npz_first.py 的输出格式、反归一化与错误退出码测试。"""
import json
import re
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[3]
SCRIPT = ROOT / "tools" / "licheerv" / "npz_first.py"
STATS = ROOT / "apps" / "act_infer" / "assets" / "stats.json"


class NpzFirstTest(unittest.TestCase):
    def run_script(self, npz_path, stats_path=STATS):
        return subprocess.run(
            [sys.executable, str(SCRIPT), str(npz_path), str(stats_path)],
            capture_output=True, text=True, timeout=30)

    def test_format_and_direction_match_documented_log_contract(self):
        with tempfile.TemporaryDirectory() as td:
            td = Path(td)
            stats = json.loads(STATS.read_text())
            q01 = np.asarray(stats["action"]["q01"][:3], dtype=np.float64)
            q99 = np.asarray(stats["action"]["q99"][:3], dtype=np.float64)
            d = np.where(q99 - q01 == 0, 1e-8, q99 - q01)

            # 取 task1.md 记录的两帧归一化前两维（GELU + BF16 模型），第三维补 0
            cases = [
                ("out_left.npz", (-0.3379, -0.9258), "left"),
                ("out_right.npz", (-0.2891, -1.0078), "right"),
            ]
            for fname, pair, expected_dir in cases:
                first_norm = np.asarray([pair[0], pair[1], 0.0], dtype=np.float64)
                chunk = np.tile(first_norm, (8, 1)).reshape(1, 8, 3, 1)  # model_runner [1,8,3,1] 形状
                npz_path = td / fname
                np.savez(npz_path, action_Add_f32=chunk.astype(np.float32))

                p = self.run_script(npz_path)
                self.assertEqual(p.returncode, 0, p.stdout + p.stderr)
                lines = p.stdout.strip().splitlines()
                self.assertEqual(len(lines), 2, p.stdout)
                m = re.fullmatch(r"first_step_denorm left=(-?\d+\.\d{6}) right=(-?\d+\.\d{6})", lines[0])
                self.assertIsNotNone(m, f"第一行格式与归档日志不符: {lines[0]!r}")
                denorm = (first_norm + 1.0) / 2.0 * d + q01
                self.assertAlmostEqual(float(m.group(1)), denorm[0], places=5)
                self.assertAlmostEqual(float(m.group(2)), denorm[1], places=5)
                self.assertEqual(lines[1], f"DIRECTION {expected_dir}", p.stdout)

    def test_output_key_action_preferred_over_other_arrays(self):
        with tempfile.TemporaryDirectory() as td:
            npz_path = Path(td) / "multi.npz"
            # action 键在 left，另一个键排在前面/字典序前也要优先选 action
            np.savez(npz_path, aaaa_extra=np.zeros((1, 8, 3), dtype=np.float32),
                     action=np.zeros((1, 8, 3), dtype=np.float32))
            p = self.run_script(npz_path)
            self.assertEqual(p.returncode, 0, p.stdout + p.stderr)
            self.assertIn("DIRECTION ", p.stdout)

    def test_invalid_inputs_exit_nonzero(self):
        with tempfile.TemporaryDirectory() as td:
            td = Path(td)
            # 文件不存在
            self.assertNotEqual(self.run_script(td / "missing.npz").returncode, 0)
            # 形状错误
            bad_shape = td / "bad_shape.npz"
            np.savez(bad_shape, action=np.zeros((4,), dtype=np.float32))
            self.assertNotEqual(self.run_script(bad_shape).returncode, 0)
            # NaN 输入
            nan_arr = td / "nan.npz"
            arr = np.zeros((1, 8, 3), dtype=np.float32)
            arr[0, 0, 0] = np.nan
            np.savez(nan_arr, action=arr)
            p = self.run_script(nan_arr)
            self.assertNotEqual(p.returncode, 0)
            self.assertIn("ERROR", p.stderr)


if __name__ == "__main__":
    unittest.main()
