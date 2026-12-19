#!/usr/bin/env python3
"""模型分块（每个 <50MB）与无损拼接脚本测试。"""
import hashlib
import subprocess
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
SCRIPT = ROOT / "scripts" / "assemble_model.sh"
MODEL_DIR = ROOT / "apps" / "act_infer" / "models"
MODEL = MODEL_DIR / "act_fp16.rknn"
SHA_FILE = MODEL_DIR / "act_fp16.rknn.sha256"


class ModelPackagingTest(unittest.TestCase):
    def test_repo_parts_under_50mb_and_hash_matches(self):
        parts = sorted(MODEL_DIR.glob("act_fp16.rknn.part-*"))
        self.assertGreaterEqual(len(parts), 2)
        for part in parts:
            self.assertLessEqual(part.stat().st_size, 50_000_000,
                                 f"{part.name} 超过 50MB")
        self.assertTrue(SHA_FILE.is_file())
        expected = SHA_FILE.read_text().split()[0]
        h = hashlib.sha256()
        for part in parts:
            h.update(part.read_bytes())
        self.assertEqual(h.hexdigest(), expected)
        if MODEL.is_file():
            self.assertEqual(hashlib.sha256(MODEL.read_bytes()).hexdigest(),
                             expected)

    def test_script_losslessly_assembles_repairs_and_rejects_corruption(self):
        with tempfile.TemporaryDirectory() as td:
            base = Path(td)
            target = base / "model.rknn"
            data = bytes((i * 37) % 256 for i in range(20000))
            part0 = base / "model.rknn.part-00"
            part1 = base / "model.rknn.part-01"
            part0.write_bytes(data[:12345])
            part1.write_bytes(data[12345:])
            sha = hashlib.sha256(data).hexdigest()
            (base / "model.rknn.sha256").write_text(f"{sha}  model.rknn\n")

            p = subprocess.run(["bash", str(SCRIPT), str(target)],
                               capture_output=True, text=True, timeout=30)
            self.assertEqual(p.returncode, 0, p.stdout + p.stderr)
            self.assertEqual(target.read_bytes(), data)

            # 损坏已拼接文件后应自动从分块修复
            target.write_bytes(b"corrupted")
            p = subprocess.run(["bash", str(SCRIPT), str(target)],
                               capture_output=True, text=True, timeout=30)
            self.assertEqual(p.returncode, 0, p.stdout + p.stderr)
            self.assertEqual(target.read_bytes(), data)

            # 分块损坏时必须失败且不发布错误目标
            target.unlink()
            part1.write_bytes(b"bad-part")
            p = subprocess.run(["bash", str(SCRIPT), str(target)],
                               capture_output=True, text=True, timeout=30)
            self.assertNotEqual(p.returncode, 0)
            self.assertFalse(target.exists())
            self.assertIn("SHA-256", p.stderr)

    def test_no_sidecar_is_noop(self):
        with tempfile.TemporaryDirectory() as td:
            target = Path(td) / "plain.onnx"
            p = subprocess.run(["bash", str(SCRIPT), str(target)],
                               capture_output=True, text=True, timeout=30)
            self.assertEqual(p.returncode, 0, p.stdout + p.stderr)


if __name__ == "__main__":
    unittest.main()
