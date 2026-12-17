#!/usr/bin/env python3
"""scripts/inject_rootfs.sh 失败状态、dump 校验与空格路径测试（mock/真实 debugfs）。"""
import base64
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
import base64, json, os, shlex, sys
from pathlib import Path

args = sys.argv[1:]
mode = os.environ.get("MOCK_DEBUGFS_MODE", "success")
state_path = Path(os.environ["MOCK_DEBUGFS_STATE"])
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
    files = {}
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
        files[dst] = base64.b64encode(Path(src).read_bytes()).decode("ascii")
    state_path.write_text(json.dumps(files))
    print("debugfs: wrote %d files" % len(files))
    sys.exit(0)

if "-R" in args:
    cmd = args[args.index("-R") + 1]
    print("debugfs 1.47.0 (5-Feb-2023)")
    if cmd.startswith("dump "):
        try:
            parts = shlex.split(cmd)
        except ValueError as exc:
            print(f"mock dump parse error: {exc}", file=sys.stderr)
            sys.exit(5)
        if len(parts) != 3:
            print(f"mock malformed dump command: {cmd!r}", file=sys.stderr)
            sys.exit(5)
        _, guest, dumped = parts
        files = json.loads(state_path.read_text()) if state_path.exists() else {}
        fail_path = os.environ.get("MOCK_DEBUGFS_FAIL_PATH", "")
        fail_kind = os.environ.get("MOCK_DEBUGFS_FAIL_KIND", "missing")
        if guest not in files or (mode == "fail_verify" and guest == fail_path
                                  and fail_kind == "missing"):
            print(f"{guest}: File not found by ext2_lookup")
            sys.exit(0)
        data = base64.b64decode(files[guest])
        if mode == "fail_verify" and guest == fail_path:
            if fail_kind == "corrupt_same_size":
                if data:
                    data = bytes([data[0] ^ 0xFF]) + data[1:]
                else:
                    data = b"x"
            elif fail_kind == "corrupt_other_size":
                data = data + b"extra"
        Path(dumped).write_bytes(data)
        print(f"dump {guest} -> {dumped}")
        sys.exit(0)
    sys.exit(6)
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

EXPECTED_GUESTS = {
    "/opt/act/act_infer", "/opt/act/model", "/opt/act/stats.json",
    "/opt/act/run_guest.sh", "/opt/act/frame_000000.jpg",
    "/opt/act/frame_000227.jpg", "/usr/lib/librknnrt.so",
    "/usr/lib/libonnxruntime.so.1", "/etc/profile.d/act_golden.sh",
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

    def env_for(self, mode, fail_path="", fail_kind="missing", real=False):
        env = os.environ.copy()
        if not real:
            env["PATH"] = str(self.bin_dir) + os.pathsep + env.get("PATH", "")
        env["MOCK_DEBUGFS_MODE"] = mode
        env["MOCK_DEBUGFS_STATE"] = str(self.state)
        env["MOCK_DEBUGFS_LOGFILE"] = str(self.log)
        env["MOCK_DEBUGFS_FAIL_PATH"] = fail_path
        env["MOCK_DEBUGFS_FAIL_KIND"] = fail_kind
        env["TMPDIR"] = str(self.tmpdir)
        return env

    def run_script(self, mode="success", fail_path="", fail_kind="missing",
                   real=False):
        return subprocess.run(
            ["bash", str(self.repo / "scripts" / "inject_rootfs.sh"),
             str(self.img)],
            capture_output=True, text=True, cwd=str(self.base),
            env=self.env_for(mode, fail_path, fail_kind, real=real),
            timeout=60)

    def assert_original_untouched(self):
        self.assertEqual(self.img.read_bytes(), b"fake-ext-image")
        self.assertFalse(Path(str(self.img) + ".actwork").exists())

    def test_write_failure_is_not_success(self):
        p = self.run_script("fail_write")
        combined = p.stdout + p.stderr
        self.assertNotEqual(p.returncode, 0)
        self.assertNotIn("完成。", combined)
        self.assertNotIn("debugfs 1.47.0", combined)
        self.assertIn("debugfs 写入失败", p.stderr)
        self.assertIn("mock write error", combined)
        self.assert_original_untouched()

    def test_missing_artifact_validation_fails(self):
        p = self.run_script("fail_verify", fail_path="/opt/act/model",
                            fail_kind="missing")
        combined = p.stdout + p.stderr
        self.assertNotEqual(p.returncode, 0)
        self.assertNotIn("完成。", combined)
        self.assertIn("校验失败", p.stderr)
        self.assertIn("/opt/act/model", p.stderr)
        self.assert_original_untouched()

    def test_corrupt_same_size_content_fails(self):
        p = self.run_script("fail_verify",
                            fail_path="/usr/lib/librknnrt.so",
                            fail_kind="corrupt_same_size")
        combined = p.stdout + p.stderr
        self.assertNotEqual(p.returncode, 0)
        self.assertNotIn("完成。", combined)
        self.assertIn("内容不一致", p.stderr)
        self.assertIn("SHA-256", p.stderr)
        self.assertIn("/usr/lib/librknnrt.so", p.stderr)
        self.assert_original_untouched()

    def test_corrupt_different_size_content_fails(self):
        p = self.run_script("fail_verify",
                            fail_path="/opt/act/stats.json",
                            fail_kind="corrupt_other_size")
        self.assertNotEqual(p.returncode, 0)
        self.assertIn("内容不一致", p.stderr)
        self.assert_original_untouched()

    def test_success_with_spaces_everywhere(self):
        p = self.run_script("success")
        self.assertEqual(p.returncode, 0, p.stdout + p.stderr)
        self.assertIn("完成。", p.stdout)
        self.assertNotIn("debugfs 1.47.0", p.stdout + p.stderr)
        self.assertTrue(self.state.is_file())
        files = json.loads(self.state.read_text())
        self.assertEqual(set(files), EXPECTED_GUESTS)
        for path in EXPECTED_GUESTS:
            self.assertIn(f"OK    {path}", p.stdout)
        self.assertEqual(base64.b64decode(files["/opt/act/stats.json"]), b"{}")
        self.assertEqual(base64.b64decode(files["/opt/act/frame_000227.jpg"]),
                         b"jpg227")
        # dump 内部路径若未引用，含空格的 TMPDIR 会让 mock 解析失败
        log_text = self.log.read_text()
        self.assertIn('dump "/opt/act/act_infer"', log_text)

    @unittest.skipUnless(shutil.which("debugfs") and shutil.which("mke2fs"),
                         "需要 e2fsprogs 的 debugfs/mke2fs")
    def test_real_debugfs_temp_ext4_image_with_spaces(self):
        real_img = self.base / "real ext4.img"
        subprocess.run(["mke2fs", "-q", "-t", "ext4", str(real_img), "65536"],
                       check=True, capture_output=True, timeout=60)
        init_cmds = self.base / "init.cmds"
        init_cmds.write_text("mkdir /usr\nmkdir /usr/lib\nmkdir /etc\n"
                             "mkdir /etc/profile.d\nmkdir /opt\n")
        subprocess.run(["debugfs", "-w", "-f", str(init_cmds), str(real_img)],
                       check=True, capture_output=True, timeout=60)
        self.img = real_img
        p = self.run_script("success", real=True)
        self.assertEqual(p.returncode, 0, p.stdout + p.stderr)
        self.assertIn("完成。", p.stdout)
        cat = subprocess.run(
            ["debugfs", "-R", "cat /opt/act/stats.json", str(real_img)],
            capture_output=True, text=True, timeout=60)
        self.assertIn("{}", cat.stdout)


if __name__ == "__main__":
    unittest.main()
