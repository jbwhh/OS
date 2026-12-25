#!/usr/bin/env python3
"""scripts/check_golden.sh 实际 shell 门禁行为测试（假推理程序）。"""
import os
import shutil
import subprocess
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
SCRIPT = ROOT / "scripts" / "check_golden.sh"

# macOS 没有 coreutils 的 timeout；此处提供一个等效 shim（TERM 后以 124
# 退出，与 GNU timeout 的超时退出码一致），仅在系统缺失时注入 PATH。
TIMEOUT_SHIM = r'''#!/usr/bin/env perl
use strict; use warnings;
my $t = shift @ARGV;
my $pid = fork();
if (!defined $pid) { exit 125; }
if ($pid == 0) { exec @ARGV or exit 127; }
local $SIG{ALRM} = sub { kill 'TERM', $pid; exit 124; };
alarm $t + 0;
waitpid $pid, 0;
exit $? >> 8;
'''

FAKE_BIN = r'''#!/usr/bin/env python3
import json, os, sys, time
args = sys.argv[1:]
image = args[args.index("--image") + 1]
mode = os.environ.get("MOCK_MODE", "pass")
if mode == "timeout":
    time.sleep(10)
if mode == "nonzero":
    print("inference failed", file=sys.stderr)
    sys.exit(1)
if mode == "bad_json":
    print("[stub] starting")
    print('{"backend": "stub", "direction":')
    sys.exit(0)
if mode == "nan":
    print('{"backend":"stub","direction":"left","first_step":[NaN,0,0]}')
    sys.exit(0)
if mode == "inf":
    print('{"backend":"stub","direction":"left","first_step":[Infinity,0,0]}')
    sys.exit(0)
if mode == "bool":
    print('{"backend":"stub","direction":"left","first_step":[true,0,0]}')
    sys.exit(0)
if mode == "wrong_len":
    print('{"backend":"stub","direction":"left","first_step":[0,0]}')
    sys.exit(0)
if mode == "wrong_direction":
    direction = "left"
elif mode == "pass":
    direction = "left" if "frame_000000" in image else "right"
else:
    direction = "left"
print("[stub] log line")
print(json.dumps({"backend": "stub", "direction": direction,
                  "first_step": [0.0, 0.0, 0.0]}))
'''


class CheckGoldenTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.tmp = tempfile.TemporaryDirectory()
        cls.base = Path(cls.tmp.name)
        cls.fake = cls.base / "fake_act_infer.py"
        cls.fake.write_text(FAKE_BIN)
        cls.fake.chmod(0o755)
        cls.model = cls.base / "dummy.rknn"
        cls.model.write_bytes(b"model")
        cls.assets = cls.base / "assets"
        cls.assets.mkdir()
        for name in ("frame_000000.jpg", "frame_000227.jpg"):
            (cls.assets / name).write_bytes(b"jpg")
        cls.stats = cls.base / "stats.json"
        cls.stats.write_text("{}")

    @classmethod
    def tearDownClass(cls):
        cls.tmp.cleanup()

    def run_gate(self, mode, timeout="5"):
        env = os.environ.copy()
        if shutil.which("timeout") is None:
            shim = self.base / "shim"
            shim.mkdir(exist_ok=True)
            tool = shim / "timeout"
            if not tool.exists():
                tool.write_text(TIMEOUT_SHIM)
                tool.chmod(0o755)
            env["PATH"] = str(shim) + os.pathsep + env["PATH"]
        env.update({
            "MOCK_MODE": mode,
            "ASSETS": str(self.assets),
            "STATS": str(self.stats),
            "TIMEOUT": timeout,
            "CORE": "3",
            "ITERS": "1",
        })
        return subprocess.run(
            ["bash", str(SCRIPT), str(self.fake), "ort", str(self.model)],
            env=env, capture_output=True, text=True, timeout=30)

    def test_pass(self):
        p = self.run_gate("pass")
        self.assertEqual(p.returncode, 0, p.stdout + p.stderr)
        self.assertIn("GOLDEN PASS (2/2)", p.stdout)
        self.assertIn("PASS frame_000000 -> left", p.stdout)
        self.assertIn("PASS frame_000227 -> right", p.stdout)

    def test_wrong_direction(self):
        p = self.run_gate("wrong_direction")
        self.assertNotEqual(p.returncode, 0)
        self.assertIn("GOLDEN FAIL", p.stdout)
        self.assertIn("FAIL frame_000227", p.stdout)

    def test_invalid_json_and_values(self):
        for mode in ("bad_json", "nan", "inf", "bool", "wrong_len"):
            with self.subTest(mode=mode):
                p = self.run_gate(mode)
                self.assertNotEqual(p.returncode, 0, p.stdout + p.stderr)
                self.assertIn("GOLDEN FAIL", p.stdout)

    def test_nonzero_exit_and_timeout(self):
        p = self.run_gate("nonzero")
        self.assertNotEqual(p.returncode, 0)
        self.assertIn("推理程序退出码 1", p.stdout)
        p = self.run_gate("timeout", timeout="1")
        self.assertNotEqual(p.returncode, 0)
        self.assertIn("GOLDEN FAIL", p.stdout)


if __name__ == "__main__":
    unittest.main()
