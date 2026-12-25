#!/usr/bin/env python3
"""scripts/deploy_board.sh 暂存组装、失败回滚与 hook 保护测试。"""
import os
import shutil
import subprocess
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
DEPLOY = ROOT / "scripts" / "deploy_board.sh"
RUN_GUEST = ROOT / "scripts" / "guest" / "run_guest.sh"
ACT_GOLDEN = ROOT / "scripts" / "guest" / "act_golden.sh"

FAKE_BIN = r'''#!/bin/sh
if [ "${DEPLOY_FAKE_MODE:-pass}" = "fail" ]; then
  echo "mock inference failed" >&2
  exit 1
fi
img=""
while [ $# -gt 0 ]; do
  case "$1" in
    --image) img="$2"; shift 2 ;;
    *) shift ;;
  esac
done
case "$img" in
  *frame_000000*) echo "direction=left" ;;
  *frame_000227*) echo "direction=right" ;;
  *) echo "direction=left" ;;
esac
exit 0
'''

FILES = {
    "apps/act_infer/assets/stats.json": b"{}",
    "apps/act_infer/assets/frame_000000.jpg": b"jpg0",
    "apps/act_infer/assets/frame_000227.jpg": b"jpg227",
    "apps/act_infer/models/act_fp16.rknn": b"model",
    "apps/act_infer/third_party/rknpu2/librknnrt.so": b"rknn-lib",
    "third_party/onnxruntime/lib/aarch64/libonnxruntime.so.1.31.1": b"ort-lib",
}


class DeployBoardTest(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory(prefix="deploy board test ")
        self.base = Path(self.tmp.name)
        self.repo = self.base / "repo with space"
        (self.repo / "scripts" / "guest").mkdir(parents=True)
        (self.repo / "build").mkdir()
        shutil.copyfile(DEPLOY, self.repo / "scripts" / "deploy_board.sh")
        shutil.copyfile(RUN_GUEST, self.repo / "scripts" / "guest" / "run_guest.sh")
        shutil.copyfile(ACT_GOLDEN, self.repo / "scripts" / "guest" / "act_golden.sh")
        fake_bin = self.repo / "build" / "act_infer"
        fake_bin.write_text(FAKE_BIN)
        fake_bin.chmod(0o755)
        for rel, data in FILES.items():
            path = self.repo / rel
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_bytes(data)
        self.dest = self.base / "install dir" / "act"
        self.dest.mkdir(parents=True)
        self.sentinel = self.dest / "old_sentinel.txt"
        self.sentinel.write_text("old-version")
        self.hook_dir = self.base / "hook dir"
        self.hook_dir.mkdir()
        self.hook = self.hook_dir / "act_golden.sh"
        self.hook.write_text("OLD_HOOK\n")

    def tearDown(self):
        self.tmp.cleanup()

    def run_deploy(self, env_extra=None, path_prefix=None, extra_args=None):
        env = os.environ.copy()
        env["DEST"] = str(self.dest)
        env["ACT_GOLDEN_HOOK"] = str(self.hook)
        env["TMPDIR"] = str(self.base / "tmp dir")
        Path(env["TMPDIR"]).mkdir(exist_ok=True)
        if path_prefix:
            env["PATH"] = str(path_prefix) + os.pathsep + env.get("PATH", "")
        if env_extra:
            env.update(env_extra)
        cmd = ["bash", str(self.repo / "scripts" / "deploy_board.sh")]
        if extra_args:
            cmd.extend(extra_args)
        return subprocess.run(
            cmd, cwd=str(self.base), env=env, capture_output=True, text=True,
            timeout=60)

    def assert_old_install_preserved(self):
        self.assertEqual(self.sentinel.read_text(), "old-version")
        self.assertEqual(sorted(p.name for p in self.dest.iterdir()),
                         ["old_sentinel.txt"])
        self.assertEqual(self.hook.read_text(), "OLD_HOOK\n")
        self.assertEqual(list(self.dest.parent.glob(".act_stage.*")), [])
        self.assertEqual(list(self.dest.parent.glob("*.backup.*")), [])

    def test_selfcheck_failure_preserves_old_install_and_hook(self):
        p = self.run_deploy({"DEPLOY_FAKE_MODE": "fail"})
        self.assertNotEqual(p.returncode, 0, p.stdout + p.stderr)
        self.assertIn("本机自检未通过", p.stderr)
        self.assert_old_install_preserved()

    def test_copy_failure_preserves_old_install_and_hook(self):
        mock_bin = self.base / "mock bin"
        mock_bin.mkdir()
        install_wrap = mock_bin / "install"
        install_wrap.write_text(
            "#!/bin/sh\n"
            "for a in \"$@\"; do\n"
            "  case \"$a\" in *stats.json) echo 'mock install failure' >&2; exit 1;; esac\n"
            "done\n"
            "exec /usr/bin/install \"$@\"\n")
        install_wrap.chmod(0o755)
        p = self.run_deploy(path_prefix=mock_bin)
        self.assertNotEqual(p.returncode, 0, p.stdout + p.stderr)
        self.assertIn("mock install failure", p.stderr)
        self.assert_old_install_preserved()

    def test_hook_failure_rolls_back_installed_directory(self):
        # hook 指向已存在目录，切换安装目录后写 hook 必然失败，必须回滚旧版本
        hook_as_dir = self.base / "hook-is-dir"
        hook_as_dir.mkdir()
        p = self.run_deploy({"ACT_GOLDEN_HOOK": str(hook_as_dir)})
        self.assertNotEqual(p.returncode, 0, p.stdout + p.stderr)
        self.assertIn("hook 路径是目录", p.stderr)
        self.assert_old_install_preserved()
        self.assertTrue(hook_as_dir.is_dir())

    def test_success_switches_install_and_hook(self):
        p = self.run_deploy({"DEPLOY_FAKE_MODE": "pass"})
        self.assertEqual(p.returncode, 0, p.stdout + p.stderr)
        self.assertIn("部署完成", p.stdout)
        self.assertFalse(self.sentinel.exists())
        for rel in ("act_infer", "model", "stats.json", "run_guest.sh",
                    "frame_000000.jpg", "frame_000227.jpg",
                    "lib/librknnrt.so", "lib/libonnxruntime.so.1"):
            self.assertTrue((self.dest / rel).is_file(), rel)
        hook_text = self.hook.read_text()
        self.assertIn("ACT_BACKEND=rknn", hook_text)
        self.assertIn(str(self.dest), hook_text)
        self.assertNotIn("OLD_HOOK", hook_text)
        self.assertEqual(list(self.dest.parent.glob(".act_stage.*")), [])
        self.assertEqual(list(self.dest.parent.glob("*.backup.*")), [])

    def test_custom_model_override_deploys_candidate_without_touching_formal(self):
        candidate = self.repo / "build" / "candidate model.rknn"
        candidate.write_bytes(b"candidate-model-bytes")
        formal = self.repo / "apps" / "act_infer" / "models" / "act_fp16.rknn"
        p = self.run_deploy(extra_args=["--backend", "rknn", "--model", str(candidate)])
        self.assertEqual(p.returncode, 0, p.stdout + p.stderr)
        self.assertEqual((self.dest / "model").read_bytes(), b"candidate-model-bytes")
        self.assertEqual(formal.read_bytes(), b"model")

    def test_missing_custom_model_preserves_old_install(self):
        p = self.run_deploy(extra_args=[
            "--backend", "rknn", "--model", str(self.base / "missing.rknn")])
        self.assertNotEqual(p.returncode, 0)
        self.assertIn("缺少", p.stderr)
        self.assert_old_install_preserved()


if __name__ == "__main__":
    unittest.main()
