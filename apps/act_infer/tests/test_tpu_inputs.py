#!/usr/bin/env python3
"""tools/make_tpu_inputs.py 产物名、NPZ 字段/形状与脚本/文档一致性测试。"""
import re
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[3]
TOOL = ROOT / "tools" / "make_tpu_inputs.py"
GOLDEN = [
    ROOT / "apps" / "act_infer" / "assets" / "frame_000000.jpg",
    ROOT / "apps" / "act_infer" / "assets" / "frame_000227.jpg",
]
EXPECTED = ["act_test_frame_000000.npz", "act_test_frame_000227.npz"]


class TpuInputsTest(unittest.TestCase):
    def test_generates_expected_names_fields_and_shapes(self):
        with tempfile.TemporaryDirectory() as td:
            out_dir = Path(td) / "tpu out"
            p = subprocess.run(
                [sys.executable, str(TOOL)] + [str(g) for g in GOLDEN] +
                ["--out-dir", str(out_dir)],
                capture_output=True, text=True, timeout=120)
            self.assertEqual(p.returncode, 0, p.stdout + p.stderr)
            files = sorted(x.name for x in out_dir.glob("*.npz"))
            self.assertEqual(files, EXPECTED)
            for name in EXPECTED:
                data = np.load(out_dir / name)
                self.assertEqual(set(data.files), {"image", "state"})
                self.assertEqual(data["image"].shape, (1, 3, 224, 224))
                self.assertEqual(data["state"].shape, (1, 2))
                self.assertEqual(data["image"].dtype, np.float32)
                self.assertEqual(data["state"].dtype, np.float32)
                self.assertTrue(np.isfinite(data["image"]).all())
                self.assertTrue(np.isfinite(data["state"]).all())

    def test_script_and_docs_reference_existing_artifact_names(self):
        for rel in ("scripts/tpu_task1.sh", "docs/task1.md"):
            text = (ROOT / rel).read_text()
            names = set(re.findall(r"act_test_[A-Za-z0-9_]+\.npz", text))
            self.assertTrue(names, f"{rel} 未引用 TPU npz 文件名")
            self.assertTrue(names <= set(EXPECTED),
                            f"{rel} 使用了与产物不一致的名字: {names}")
            self.assertIn("act_test_frame_000000.npz", names)
        script = (ROOT / "scripts" / "tpu_task1.sh").read_text()
        self.assertNotIn("act_test_000000.npz", script)
        self.assertIn("act_test_frame_000000.npz", script)
        doc = (ROOT / "tools" / "make_tpu_inputs.py").read_text()
        self.assertIn("act_test_frame_000000.npz", doc)


if __name__ == "__main__":
    unittest.main()
