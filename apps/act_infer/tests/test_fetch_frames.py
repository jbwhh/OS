#!/usr/bin/env python3
"""tools/fetch_frames.sh HTTP 错误、JPEG 校验与缓存处理测试（模拟 curl）。"""
import os
import shutil
import subprocess
import tempfile
import unittest
from pathlib import Path

from PIL import Image

ROOT = Path(__file__).resolve().parents[3]
SCRIPT = ROOT / "tools" / "fetch_frames.sh"

MOCK_CURL = r'''#!/bin/sh
out=""
url=""
while [ $# -gt 0 ]; do
  case "$1" in
    -o) out="$2"; shift 2 ;;
    --retry|--retry-delay|-m|--connect-timeout) shift 2 ;;
    -*) shift ;;
    *) url="$1"; shift ;;
  esac
done
name=$(basename "$url")
if [ -n "${MOCK_CURL_LOG:-}" ]; then
  echo "$name" >> "$MOCK_CURL_LOG"
fi
case "${MOCK_CURL_MODE:-success}" in
  fail404)
    printf 'Not Found' > "$out"; exit 22 ;;
  fail500)
    printf 'Internal Server Error' > "$out"; exit 22 ;;
  truncated)
    printf '\377\330\377\340truncated' > "$out"; exit 0 ;;
  one_fail)
    if [ "$name" = "${MOCK_CURL_FAIL_FRAME:-}" ]; then
      printf 'Not Found' > "$out"; exit 22
    fi
    cp "${MOCK_CURL_GOOD_FILE}" "$out"; exit 0 ;;
  success)
    cp "${MOCK_CURL_GOOD_FILE}" "$out"; exit 0 ;;
  *)
    exit 9 ;;
esac
'''


class FetchFramesTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.tmp = tempfile.TemporaryDirectory()
        cls.base = Path(cls.tmp.name)
        cls.good = cls.base / "good.jpg"
        Image.new("RGB", (8, 8), (10, 20, 30)).save(cls.good, format="JPEG")
        cls.good_bytes = cls.good.read_bytes()
        cls.bin = cls.base / "bin"
        cls.bin.mkdir()
        mock = cls.bin / "curl"
        mock.write_text(MOCK_CURL)
        mock.chmod(0o755)

    @classmethod
    def tearDownClass(cls):
        cls.tmp.cleanup()

    def run_fetch(self, dst, mode, fail_frame=""):
        log = self.base / f"curl-{mode}-{dst.name}.log"
        if log.exists():
            log.unlink()
        env = os.environ.copy()
        env["PATH"] = str(self.bin) + os.pathsep + env.get("PATH", "")
        env["MOCK_CURL_MODE"] = mode
        env["MOCK_CURL_GOOD_FILE"] = str(self.good)
        env["MOCK_CURL_LOG"] = str(log)
        env["MOCK_CURL_FAIL_FRAME"] = fail_frame
        env["FRAMES_BASE_URL"] = "http://mock.invalid/frames"
        env["JOBS"] = "32"
        p = subprocess.run(
            ["bash", str(SCRIPT), str(dst)],
            env=env, capture_output=True, text=True, timeout=180)
        return p, log

    def test_normal_download_all_666(self):
        dst = self.base / "normal"
        p, log = self.run_fetch(dst, "success")
        self.assertEqual(p.returncode, 0, p.stdout + p.stderr)
        self.assertIn("frames=666/666", p.stdout)
        self.assertEqual(len(list(dst.glob("frame_*.jpg"))), 666)
        self.assertEqual(len(log.read_text().splitlines()), 666)
        for n in (0, 123, 665):
            path = dst / f"frame_{n:06d}.jpg"
            self.assertEqual(path.read_bytes(), self.good_bytes)
        self.assertEqual(list(dst.glob("*.part*")), [])

    def test_http_404_and_500_fail_without_publishing(self):
        for mode in ("fail404", "fail500"):
            with self.subTest(mode=mode):
                dst = self.base / mode
                p, _ = self.run_fetch(dst, mode)
                self.assertNotEqual(p.returncode, 0, p.stdout + p.stderr)
                self.assertIn("下载失败", p.stderr)
                self.assertEqual(list(dst.glob("frame_*.jpg")), [])
                self.assertEqual(list(dst.glob("*.part*")), [])

    def test_truncated_jpeg_rejected(self):
        dst = self.base / "truncated"
        p, _ = self.run_fetch(dst, "truncated")
        self.assertNotEqual(p.returncode, 0, p.stdout + p.stderr)
        self.assertIn("JPEG 校验失败", p.stderr)
        self.assertEqual(list(dst.glob("frame_*.jpg")), [])
        self.assertEqual(list(dst.glob("*.part*")), [])

    def test_missing_one_frame_fails(self):
        dst = self.base / "one_fail"
        p, _ = self.run_fetch(dst, "one_fail", fail_frame="frame_000333.jpg")
        self.assertNotEqual(p.returncode, 0, p.stdout + p.stderr)
        self.assertFalse((dst / "frame_000333.jpg").exists())
        self.assertIn("frame_000333.jpg", p.stderr)
        self.assertEqual(list(dst.glob("*.part*")), [])

    def test_corrupt_cache_is_redownloaded_and_valid_cache_kept(self):
        dst = self.base / "cache"
        dst.mkdir()
        for n in range(666):
            shutil.copyfile(self.good, dst / f"frame_{n:06d}.jpg")
        corrupt = dst / "frame_000123.jpg"
        original = bytearray(self.good_bytes)
        original[0] ^= 0xFF  # 非 JPEG 头，必须重新下载
        corrupt.write_bytes(bytes(original))
        kept = dst / "frame_000001.jpg"
        kept_stat = kept.stat()
        p, log = self.run_fetch(dst, "success")
        self.assertEqual(p.returncode, 0, p.stdout + p.stderr)
        self.assertIn("缓存损坏，重新下载: frame_000123.jpg", p.stderr)
        self.assertEqual(corrupt.read_bytes(), self.good_bytes)
        self.assertEqual(log.read_text().splitlines(), ["frame_000123.jpg"])
        self.assertEqual(kept.stat().st_mtime_ns, kept_stat.st_mtime_ns)


if __name__ == "__main__":
    unittest.main()
