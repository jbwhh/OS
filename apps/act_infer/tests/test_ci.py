#!/usr/bin/env python3
"""CI 报告校验器与 scripts/ci.sh 实际 shell 流程测试。"""
import json
import os
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
CI = ROOT / "scripts" / "ci.sh"
VALIDATOR = ROOT / "tools" / "validate_regress_report.py"


def make_report(total=666, ok=666, mismatched=0, errors=0,
                mismatch_frames=None, error_frames=None):
    return {
        "backend": "rknn",
        "model": "apps/act_infer/models/act_fp16.rknn",
        "total": total,
        "ok": ok,
        "mismatched": mismatched,
        "errors": errors,
        "accuracy": round(ok / max(1, total), 6),
        "inference_ms": {"mean": None, "min": None, "max": None},
        "preprocess_ms": {"mean": None},
        "mismatch_frames": mismatch_frames or [],
        "error_frames": error_frames or [],
    }


FAKE_CI_REGRESS = r'''#!/usr/bin/env python3
import argparse, json, os, sys
from pathlib import Path

ap = argparse.ArgumentParser(add_help=False)
ap.add_argument("--out", default="")
args, _ = ap.parse_known_args()
mode = os.environ["CI_FAKE_MODE"]


def write_report(total=666, ok=666, mismatched=0, errors=0,
                 mismatch_frames=None, error_frames=None):
    report = {
        "backend": "rknn",
        "model": "apps/act_infer/models/act_fp16.rknn",
        "total": total,
        "ok": ok,
        "mismatched": mismatched,
        "errors": errors,
        "accuracy": round(ok / max(1, total), 6),
        "inference_ms": {"mean": None, "min": None, "max": None},
        "preprocess_ms": {"mean": None},
        "mismatch_frames": mismatch_frames or [],
        "error_frames": error_frames or [],
    }
    Path(args.out).write_text(json.dumps(report))


if mode == "no_report":
    sys.exit(1)
if mode == "pass_known_mismatch":
    write_report(666, 665, 1, 0,
                 mismatch_frames=[{"frame": "frame_000008.jpg",
                                   "expected": "right", "got": "left",
                                   "first_step": [0, 0, 0]}])
    sys.exit(1)
if mode == "new_mismatch":
    write_report(666, 665, 1, 0,
                 mismatch_frames=[{"frame": "frame_000001.jpg",
                                   "expected": "left", "got": "right",
                                   "first_step": [0, 0, 0]}])
    sys.exit(1)
if mode == "errors":
    write_report(666, 665, 0, 1,
                 error_frames=[{"frame": "frame_000099.jpg",
                                "expected": "left", "error": "boom"}])
    sys.exit(1)
if mode == "inconsistent":
    write_report(666, 665, 0, 0)
    sys.exit(0)
if mode == "bad_rc":
    write_report()
    sys.exit(2)
if mode == "pass_zero":
    write_report()
    sys.exit(0)
sys.exit(3)
'''


class ValidatorTest(unittest.TestCase):
    def run_validator(self, report, base=None, regress_rc=0):
        with tempfile.TemporaryDirectory() as td:
            p = Path(td) / "report.json"
            p.write_text(json.dumps(report))
            cmd = [sys.executable, str(VALIDATOR), str(p),
                   "--require-full", "--regress-rc", str(regress_rc)]
            if base is not None:
                b = Path(td) / "base.json"
                b.write_text(json.dumps(base))
                cmd += ["--base", str(b)]
            return subprocess.run(cmd, capture_output=True, text=True,
                                  timeout=30)

    def test_known_mismatch_passes_with_exit_code_1(self):
        report = make_report(666, 665, 1, 0, mismatch_frames=[{
            "frame": "frame_000008.jpg", "expected": "right", "got": "left",
            "first_step": [0, 0, 0]}])
        base = {"mismatch_frames": [{"frame": "frame_000008.jpg"}]}
        p = self.run_validator(report, base, regress_rc=1)
        self.assertEqual(p.returncode, 0, p.stderr)

    def test_stripped_frame_names_are_canonical(self):
        # regress.py 写报告时统一去掉 .jpg 后缀（frame.replace(".jpg", "")），
        # 校验器必须接受这种真实输出的帧名，且与带后缀基线视为同一帧。
        report = make_report(666, 665, 1, 0, mismatch_frames=[{
            "frame": "frame_000008", "expected": "right", "got": "left",
            "first_step": [0, 0, 0]}])
        base = {"mismatch_frames": [{"frame": "frame_000008.jpg"}]}
        p = self.run_validator(report, base, regress_rc=1)
        self.assertEqual(p.returncode, 0, p.stderr)

    def test_new_mismatch_fails(self):
        report = make_report(666, 665, 1, 0, mismatch_frames=[{
            "frame": "frame_000001.jpg", "expected": "left", "got": "right",
            "first_step": [0, 0, 0]}])
        base = {"mismatch_frames": [{"frame": "frame_000008.jpg"}]}
        p = self.run_validator(report, base, regress_rc=1)
        self.assertNotEqual(p.returncode, 0)
        self.assertIn("新增 mismatch", p.stderr)

    def test_errors_and_inconsistent_reports_fail(self):
        base = {"mismatch_frames": []}
        cases = [
            ("errors", make_report(666, 665, 0, 1, error_frames=[{
                "frame": "frame_000099.jpg", "expected": "left", "error": "boom"}]),
             1, "推理出错"),
            ("sum", make_report(666, 665, 0, 0), 0, "汇总不一致"),
            ("mismatch_list", make_report(666, 665, 1, 0), 1, "mismatch_frames"),
            ("error_list", make_report(666, 665, 0, 1), 1, "error_frames"),
            ("bad_rc", make_report(), 2, "退出码"),
            ("rc_vs_report", make_report(), 1, "退出码"),
        ]
        for label, report, rc, needle in cases:
            with self.subTest(label=label):
                p = self.run_validator(report, base, regress_rc=rc)
                self.assertNotEqual(p.returncode, 0)
                self.assertIn(needle, p.stderr)

    def test_missing_report_fails(self):
        p = subprocess.run(
            [sys.executable, str(VALIDATOR), "/no/such/report.json",
             "--require-full"],
            capture_output=True, text=True, timeout=30)
        self.assertNotEqual(p.returncode, 0)


class CIGateTest(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.repo = Path(self.tmp.name) / "repo"
        (self.repo / "scripts").mkdir(parents=True)
        (self.repo / "tools").mkdir()
        (self.repo / "apps" / "act_infer" / "assets").mkdir(parents=True)
        (self.repo / "apps" / "act_infer" / "models").mkdir()
        (self.repo / "build").mkdir()
        (self.repo / "scripts" / "ci.sh").write_bytes(CI.read_bytes())
        (self.repo / "scripts" / "check_golden.sh").write_text(
            "#!/usr/bin/env bash\nexit 0\n")
        (self.repo / "scripts" / "check_golden.sh").chmod(0o755)
        (self.repo / "tools" / "validate_regress_report.py").write_bytes(
            VALIDATOR.read_bytes())
        (self.repo / "tools" / "regress.py").write_text(FAKE_CI_REGRESS)
        (self.repo / "tools" / "regress.py").chmod(0o755)
        (self.repo / "apps" / "act_infer" / "assets" /
         "regress_rknn_fp16.json").write_text(json.dumps({
             "mismatch_frames": [{"frame": "frame_000008.jpg"}]
         }))
        (self.repo / "apps" / "act_infer" / "models" /
         "act_fp16.rknn").write_bytes(b"model")
        self.bin = Path(self.tmp.name) / "bin"
        self.bin.mkdir()
        cmake = self.bin / "cmake"
        cmake.write_text(
            '#!/usr/bin/env bash\n'
            'if [[ "$1" == "-S" ]]; then printf "%s\\n" "$@" > configure.args; fi\n')
        cmake.chmod(0o755)

    def tearDown(self):
        self.tmp.cleanup()

    def run_ci(self, mode):
        env = os.environ.copy()
        env["CI_FAKE_MODE"] = mode
        env["PATH"] = str(self.bin) + os.pathsep + env.get("PATH", "")
        return subprocess.run(
            ["bash", str(self.repo / "scripts" / "ci.sh")],
            cwd=str(self.repo), env=env, capture_output=True, text=True,
            timeout=60)

    def test_stale_pass_report_is_not_reused(self):
        stale = self.repo / "build" / "reports" / "regress_ci.json"
        stale.parent.mkdir(parents=True)
        stale.write_text(json.dumps(make_report()))
        p = self.run_ci("no_report")
        self.assertNotEqual(p.returncode, 0)
        self.assertIn("未生成有效报告", p.stderr)
        self.assertFalse(stale.exists())
        reports_dir = self.repo / "build" / "reports"
        self.assertEqual(list(reports_dir.glob("regress_ci_run.*")), [])

    def test_known_mismatch_baseline_passes_and_writes_report(self):
        p = self.run_ci("pass_known_mismatch")
        self.assertEqual(p.returncode, 0, p.stdout + p.stderr)
        configure_args = (self.repo / "configure.args").read_text().splitlines()
        self.assertIn("-DACT_USE_LIBJPEG=OFF", configure_args)
        out = self.repo / "build" / "reports" / "regress_ci.json"
        self.assertTrue(out.is_file())
        self.assertEqual(json.loads(out.read_text())["mismatched"], 1)

    def test_new_mismatch_inconsistent_errors_bad_rc_fail(self):
        for mode, needle in [
            ("new_mismatch", "新增 mismatch"),
            ("inconsistent", "汇总不一致"),
            ("errors", "推理出错"),
            ("bad_rc", "退出码"),
        ]:
            with self.subTest(mode=mode):
                p = self.run_ci(mode)
                self.assertNotEqual(p.returncode, 0, p.stdout + p.stderr)
                self.assertIn(needle, p.stderr)
                reports_dir = self.repo / "build" / "reports"
                self.assertEqual(
                    list(reports_dir.glob("regress_ci_run.*")), [],
                    f"{mode} 失败后残留临时报告")


if __name__ == "__main__":
    unittest.main()
