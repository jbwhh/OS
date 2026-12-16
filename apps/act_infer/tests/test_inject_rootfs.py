#!/usr/bin/env python3
"""scripts/inject_rootfs.sh 失败状态与镜像产物校验测试（mock debugfs）。"""
import json
import os
import shutil
import subprocess
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
SCRIPT = ROOT / "scripts" / "inject_rootfs.sh"

MOCK_DEBUGFS = r'''#!/usr/bin/env python3
import json, os, shlex, sys
from pathlib import Path
args = sys.argv[1:]
mode = os.environ.get("MOCK_DEBUGFS_MODE", "success")
state = Path(os.environ["MOCK_DEBUGFS_STATE"])
log = os.environ.get("MOCK_DEBUGFS_LOGFILE")
if log:
    with open(log, "a") as f:
        f.write(" ".join(shlex.quote(a) for a in args) + "\n")
if "-w" in args:
    print("debugfs 1.47.0 (5-Feb-2023)")
    if mode == "fail_write":
        print("mock write error: No space left on device", file=sys.stderr)
        sys.exit(1)
    cmds = args[args.index("-f") + 1]
    sizes = {}
    for raw in Path(cmds).read_text().splitlines():
        line = raw.strip()
        if not line or not line.startswith("write "):
            continue
        try:
            parts = shlex.split(line)
        except ValueError as exc:
            print(f"mock parse error: {exc}", file=sys.stderr)
            sys.exit(3)
        if len(parts) != 3:
            print(f"mock malformed write command: {line!r}", file=sys.stderr)
            sys.exit(3)
        _, src, dst = parts
        if not os.path.isfile(src):
            print(f"mock missing source: {src}", file=sys.stderr)
            sys.exit(4)
        sizes[dst] = os.path.getsize(src)
    state.write_text(json.dumps(sizes))
    print("debugfs: wrote %d files" % len(sizes))
    sys.exit(0)
if "-R" in args:
    cmd = args[args.index("-R") + 1]
    print("debugfs 1.47.0 (5-Feb-2023)")
    if cmd.startswith("stat "):
        path = cmd[5:].strip()
        try:
            path = shlex.split(path)[0]
        except Exception:
            pass
        sizes = json.loads(state.read_text()) if state.exists() else {}
        fail_path = os.environ.get("MOCK_DEBUGFS_FAIL_PATH", "")
        fail_kind = os.environ.get("MOCK_DEBUGFS_FAIL_KIND", "missing")
        if mode == "fail_verify" and path == fail_path:
            if fail_kind == "missing":
                print(f"{path}: File not found by ext2_lookup")
                sys.exit(0)
            size = sizes.get(path, 0) + 1
            print("Inode: 12   Type: regular    Mode:  0644   Flags: 0x80000")
            print(f"User:     0   Group:     0   Project:     0   Size: {size}")
            sys.exit(0)
        if path not in sizes:
            print(f"{path}: File not found by ext2_lookup")
            sys.exit(0)
        print("Inode: 12   Type: regular    Mode:  0644   Flags: 0x80000")
        print(f"User:     0   Group:     0   Project:     0   Size: {sizes[path]}")
    sys.exit(0)
sys.exit(0)
'''

FILES = {
    "build/act_infer": b"binary-content",
    "apps/act_infer/assets/stats.json": b"{}",
    "apps/act_infer/assets/frame_000000.jpg": b"jpg0",
    "apps/act_infer/assets/frame_000227.jpg": b"jpg227",
    "apps/act_infer/models/act_fp16.rknn": b"rknn-model",
    "apps/act_infer/third_party/rknpu2/librknnrt.so": b"rknn-lib",
    "third_party/onnxruntime/lib/aarch64/libonnxruntime.so.1.31.1": b"ort-lib",
    "scripts/guest/run_guest.sh": b"#!/bin/sh\n",
    "scripts/guest/act_golden.sh": b"ACT_BACKEND=@ACT_BACKEND@\n",
}


class InjectRootfsTest(unittest.TestCase):
    def setUp(self):
        # prefix 含空格：验证 repo 路径、镜像路径与 mktemp 暂存路径带空格时命令文件仍正确
        self.tmp = tempfile.TemporaryDirectory(prefix="act inject test ")
        self.base = Path(self.tmp.name)
        self.repo = self.base / "repo with space"
        (self.repo / "scripts" / "guest").mkdir(parents=True)
        shutil.copyfile(SCRIPT, self.repo / "scripts" / "inject_rootfs.sh")
        for rel, data in FILES.items():
            path = self.repo / rel
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_bytes(data)
        self.bin_dir = self.base / "mock bin"
        self.bin_dir.mkdir()
        mock = self.bin_dir / "debugfs"
        mock.write_text(MOCK_DEBUGFS)
        mock.chmod(0o755)
        self.img = self.base / "root fs.img"
        self.img.write_bytes(b"fake-ext-image")
        self.state = self.base / "state.json"
        self.log = self.base / "debugfs.log"
        self.tmpdir = self.base / "tmp dir with space"
        self.tmpdir.mkdir()

    def tearDown(self):
        self.tmp.cleanup()

    def run_script(self, mode, fail_path="", fail_kind="missing", extra=None):
        env = os.environ.copy()
        env["PATH"] = str(self.bin_dir) + os.pathsep + env.get("PATH", "")
        env["MOCK_DEBUGFS_MODE"] = mode
        env["MOCK_DEBUGFS_STATE"] = str(self.state)
        env["MOCK_DEBUGFS_LOGFILE"] = str(self.log)
        env["MOCK_DEBUGFS_FAIL_PATH"] = fail_path
        env["MOCK_DEBUGFS_FAIL_KIND"] = fail_kind
        env["TMPDIR"] = str(self.tmpdir)
        if extra:
            env.update(extra)
        cmd = ["bash", str(self.repo / "scripts" / "inject_rootfs.sh"),
               str(self.img)]
        if extra and extra.get("ARGS"):
            cmd += extra["ARGS"].split()
        return subprocess.run(cmd, capture_output=True, text=True,
                              cwd=str(self.base), env=env, timeout=60)

    def test_write_failure_is_not_success(self):
        p = self.run_script("fail_write")
        combined = p.stdout + p.stderr
        self.assertNotEqual(p.returncode, 0)
        self.assertNotIn("完成。", combined)
        self.assertNotIn("debugfs 1.47.0", combined)
        self.assertIn("debugfs 写入失败", p.stderr)
        self.assertIn("mock write error", combined)

    def test_missing_artifact_validation_fails(self):
        p = self.run_script("fail_verify", fail_path="/opt/act/model",
                            fail_kind="missing")
        combined = p.stdout + p.stderr
        self.assertNotEqual(p.returncode, 0)
        self.assertNotIn("完成。", combined)
        self.assertIn("校验失败", p.stderr)
        self.assertIn("/opt/act/model", p.stderr)

    def test_runtime_lib_size_mismatch_fails(self):
        p = self.run_script("fail_verify",
                            fail_path="/usr/lib/librknnrt.so",
                            fail_kind="wrong_size")
        combined = p.stdout + p.stderr
        self.assertNotEqual(p.returncode, 0)
        self.assertNotIn("完成。", combined)
        self.assertIn("大小不一致", p.stderr)
        self.assertIn("/usr/lib/librknnrt.so", p.stderr)

    def test_success_with_spaces_everywhere(self):
        p = self.run_script("success")
        self.assertEqual(p.returncode, 0, p.stdout + p.stderr)
        self.assertIn("完成。", p.stdout)
        self.assertNotIn("debugfs 1.47.0", p.stdout + p.stderr)
        self.assertTrue(self.state.is_file())
        sizes = json.loads(self.state.read_text())
        expected = {
            "/opt/act/act_infer", "/opt/act/model", "/opt/act/stats.json",
            "/opt/act/run_guest.sh", "/opt/act/frame_000000.jpg",
            "/opt/act/frame_000227.jpg", "/usr/lib/librknnrt.so",
            "/usr/lib/libonnxruntime.so.1", "/etc/profile.d/act_golden.sh",
        }
        self.assertEqual(set(sizes), expected)
        for path in expected:
            self.assertIn(f"OK    {path}", p.stdout)


if __name__ == "__main__":
    unittest.main()
