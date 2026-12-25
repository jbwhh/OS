#!/usr/bin/env python3
"""scripts/build_candidate.sh 真实脚本测试（fake RKNN Python，不依赖 NPU/SDK）。"""
import os
import subprocess
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
SCRIPT = ROOT / "scripts" / "build_candidate.sh"
POLICY = ROOT / "tools" / "policies" / "backbone_tail_int8_rest_fp16.json"

FAKE_PY = r'''#!/usr/bin/env python3
import hashlib, json, sys
from pathlib import Path
args = sys.argv[1:]
if len(args) < 2 or not args[0].endswith("tools/build_rknn.py"):
    print("unexpected invocation", args, file=sys.stderr)
    sys.exit(9)
cmd = args[1]
def opt(name):
    i = args.index(name)
    return args[i + 1]
if cmd == "hybrid-step1":
    wd = Path(opt("--work-dir"))
    wd.mkdir(parents=True, exist_ok=True)
    stem = Path(opt("--onnx")).stem
    (wd / (stem + ".model")).write_bytes(b"m")
    (wd / (stem + ".data")).write_bytes(b"d")
    (wd / (stem + ".quantization.cfg")).write_text("cfg")
    (wd / "step1_report.json").write_text(json.dumps({"status": "ok"}))
    if os.environ.get("FAKE_STEP1_FAIL") == "1":
        sys.exit(4)
elif cmd == "hybrid-step2":
    out = Path(opt("--out"))
    if os.environ.get("FAKE_STEP2_FAIL") == "1":
        sys.exit(6)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_bytes(b"candidate-rknn-bytes")
    Path(opt("--applied-cfg")).write_text("applied")
    Path(opt("--report")).write_text(json.dumps({"status": "ok"}))
    # 真实 step2 日志包含 Feature Tensor Information Table 前的算子行；
    # summarize_rknn_graph.py 现在把“解析到 0 个算子”判为失败，因此
    # fake 日志必须提供至少一条可解析算子行。
    print("D RKNN: [rknn][00:00:00.000]   1  Conv  INT8  NPU  "
          "/backbone.0/conv/Conv_output_0")
    print("Feature Tensor Information Table")
else:
    sys.exit(8)
'''
# 在 fake python 中读取环境变量，需要 import os
FAKE_PY = FAKE_PY.replace("import hashlib, json, sys", "import hashlib, json, os, sys")


class BuildCandidateTest(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.base = Path(self.tmp.name)
        self.fake_py = self.base / "fake_rknn_python"
        self.fake_py.write_text(FAKE_PY)
        self.fake_py.chmod(0o755)
        self.onnx = self.base / "act_4d_lnreparam_all.onnx"
        self.onnx.write_bytes(b"onnx")
        self.calib = self.base / "dataset.txt"
        self.calib.write_text("img state\n")

    def tearDown(self):
        self.tmp.cleanup()

    def run_script(self, out_dir, extra_env=None):
        env = os.environ.copy()
        env.update({
            "RKNN_PYTHON": str(self.fake_py),
            "ONNX_REPARAM": str(self.onnx),
            "CALIB_DATASET": str(self.calib),
        })
        if extra_env:
            env.update(extra_env)
        return subprocess.run(["bash", str(SCRIPT), str(out_dir)],
                              env=env, capture_output=True, text=True, timeout=60)

    def test_builds_candidate_in_independent_dir_with_logs_and_policy(self):
        out = self.base / "candidate out"
        p = self.run_script(out)
        self.assertEqual(p.returncode, 0, p.stdout + p.stderr)
        self.assertEqual((out / "model.rknn").read_bytes(), b"candidate-rknn-bytes")
        self.assertEqual((out / "policy.json").read_bytes(), POLICY.read_bytes())
        self.assertTrue((out / "quantization.applied.cfg").is_file())
        self.assertTrue((out / "step2_report.json").is_file())
        self.assertTrue((out / "compiled_graph_summary.json").is_file())
        self.assertIn("# rc=0", (out / "step1.log").read_text())
        self.assertIn("# rc=0", (out / "step2.log").read_text())
        self.assertIn("hybrid-step1", (out / "step1.log").read_text())
        self.assertIn("hybrid-step2", (out / "step2.log").read_text())
        info = __import__("json").loads((out / "build_info.json").read_text())
        self.assertEqual(info["status"], "ok")
        self.assertEqual(info["model"]["bytes"], len(b"candidate-rknn-bytes"))
        self.assertTrue((out / "step1" / "step1_report.json").is_file())

    def test_refuses_existing_output_without_force(self):
        out = self.base / "existing"
        out.mkdir()
        p = self.run_script(out)
        self.assertNotEqual(p.returncode, 0)
        self.assertIn("输出目录已存在", p.stderr)
        self.assertFalse((out / "model.rknn").exists())

    def test_missing_inputs_and_step_failures_are_reported_and_keep_diagnostics(self):
        p = subprocess.run(
            ["bash", str(SCRIPT), str(self.base / "missing input")],
            env={**os.environ, "RKNN_PYTHON": str(self.fake_py),
                 "ONNX_REPARAM": str(self.base / "nope.onnx"),
                 "CALIB_DATASET": str(self.calib)},
            capture_output=True, text=True, timeout=60)
        self.assertNotEqual(p.returncode, 0)
        self.assertIn("缺少重参数化 ONNX", p.stderr)

        out = self.base / "step1 fail"
        p = self.run_script(out, {"FAKE_STEP1_FAIL": "1"})
        self.assertNotEqual(p.returncode, 0)
        self.assertIn("hybrid-step1 失败", p.stderr)
        self.assertTrue((out / "step1.log").is_file())
        self.assertFalse((out / "model.rknn").exists())

        out2 = self.base / "step2 fail"
        p = self.run_script(out2, {"FAKE_STEP2_FAIL": "1"})
        self.assertNotEqual(p.returncode, 0)
        self.assertIn("hybrid-step2 失败", p.stderr)
        self.assertTrue((out2 / "step2.log").is_file())
        self.assertFalse((out2 / "model.rknn").exists())


if __name__ == "__main__":
    unittest.main()
