#!/usr/bin/env python3
"""build_rknn.py 隔离工作目录、显式返回码检查与产物数量校验测试（mock RKNN SDK）。"""
import importlib.util
import os
import sys
import tempfile
import types
import unittest
from pathlib import Path
from types import SimpleNamespace

ROOT = Path(__file__).resolve().parents[3]
BUILD_RKNN = ROOT / "tools" / "build_rknn.py"


class FakeRKNN:
    instances = []
    config_ret = 0
    build_ret = 0
    step1_ret = 0
    step2_ret = 0
    step1_mode = "normal"
    step1_cfg_text = "cfg"
    last_step2_kwargs = None

    def __init__(self, verbose=True):
        self.verbose = verbose
        self.released = False
        self.loaded = False
        FakeRKNN.instances.append(self)

    def config(self, **kwargs):
        return FakeRKNN.config_ret

    def load_onnx(self, **kwargs):
        self.loaded = True
        Path("check0_test.onnx").write_bytes(b"intermediate")
        return 0

    def build(self, **kwargs):
        self.build_kwargs = kwargs
        return FakeRKNN.build_ret

    def hybrid_quantization_step1(self, **kwargs):
        if FakeRKNN.step1_ret != 0:
            return FakeRKNN.step1_ret
        cwd = Path.cwd()
        if FakeRKNN.step1_mode == "normal":
            (cwd / "fake.model").write_bytes(b"model")
            (cwd / "fake.data").write_bytes(b"data")
            (cwd / "fake.quantization.cfg").write_text(FakeRKNN.step1_cfg_text)
        elif FakeRKNN.step1_mode == "missing_model":
            (cwd / "fake.data").write_bytes(b"data")
            (cwd / "fake.quantization.cfg").write_text(FakeRKNN.step1_cfg_text)
        elif FakeRKNN.step1_mode == "multiple_models":
            (cwd / "a.model").write_bytes(b"m1")
            (cwd / "b.model").write_bytes(b"m2")
            (cwd / "fake.data").write_bytes(b"data")
            (cwd / "fake.quantization.cfg").write_text(FakeRKNN.step1_cfg_text)
        return 0

    def hybrid_quantization_step2(self, **kwargs):
        FakeRKNN.last_step2_kwargs = kwargs
        if FakeRKNN.step2_ret != 0:
            return FakeRKNN.step2_ret
        if self.loaded:
            raise RuntimeError("The model already exists")
        Path("act_hybrid.rknn").write_bytes(b"hybrid")
        return 0

    def export_rknn(self, path):
        Path(path).write_bytes(b"exported-rknn")
        return 0

    def release(self):
        self.released = True


def load_module():
    spec = importlib.util.spec_from_file_location("build_rknn_mod", BUILD_RKNN)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


class BuildRknnTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.mod = load_module()
        pkg = types.ModuleType("rknn")
        api = types.ModuleType("rknn.api")
        api.RKNN = FakeRKNN
        pkg.api = api
        sys.modules["rknn"] = pkg
        sys.modules["rknn.api"] = api

    def setUp(self):
        FakeRKNN.instances = []
        FakeRKNN.config_ret = 0
        FakeRKNN.build_ret = 0
        FakeRKNN.step1_ret = 0
        FakeRKNN.step2_ret = 0
        FakeRKNN.step1_mode = "normal"
        FakeRKNN.step1_cfg_text = "cfg"
        FakeRKNN.last_step2_kwargs = None
        self.tmp = tempfile.TemporaryDirectory()
        self.base = Path(self.tmp.name)
        self.caller = self.base / "caller dir"
        self.caller.mkdir()
        (self.caller / "model file.onnx").write_bytes(b"onnx")
        (self.caller / "calib set.txt").write_text("calib")
        self.preexisting = {}
        for name in ["keep.model", "keep.data", "keep.quantization.cfg"]:
            p = self.caller / name
            p.write_text("keep-" + name)
            self.preexisting[name] = "keep-" + name
        self.old_cwd = os.getcwd()
        os.chdir(self.caller)

    def tearDown(self):
        os.chdir(self.old_cwd)
        self.tmp.cleanup()

    def hybrid_args(self):
        return SimpleNamespace(onnx="model file.onnx", calib="calib set.txt",
                               out="out/result.rknn")

    def test_hybrid_isolated_and_preserves_caller_files(self):
        rc = self.mod.cmd_hybrid(self.hybrid_args())
        self.assertEqual(rc, 0)
        out = self.caller / "out" / "result.rknn"
        self.assertTrue(out.is_file())
        self.assertEqual(out.read_bytes(), b"exported-rknn")
        # 调用者 cwd 中的既有文件必须原地不动
        for name, content in self.preexisting.items():
            p = self.caller / name
            self.assertTrue(p.is_file(), f"{name} was moved/deleted")
            self.assertEqual(p.read_text(), content)
        # load_onnx 产生的 SDK 中间文件必须落在 run_dir，不能污染调用者 cwd
        self.assertFalse((self.caller / "check0_test.onnx").exists())
        # step1/step2 必须是两个实例，且都能 release
        self.assertEqual(len(FakeRKNN.instances), 2)
        self.assertTrue(all(inst.released for inst in FakeRKNN.instances))
        # 产物位于独立 run 目录
        run_dirs = list((self.caller / "out" / "hybrid_work").glob("run_*"))
        self.assertEqual(len(run_dirs), 1)

    def test_step1_missing_artifact_fails(self):
        FakeRKNN.step1_mode = "missing_model"
        rc = self.mod.cmd_hybrid(self.hybrid_args())
        self.assertNotEqual(rc, 0)
        self.assertFalse((self.caller / "out" / "result.rknn").exists())
        self.assertTrue(all(inst.released for inst in FakeRKNN.instances))
        for name, content in self.preexisting.items():
            self.assertEqual((self.caller / name).read_text(), content)

    def test_step1_ambiguous_artifacts_fails(self):
        FakeRKNN.step1_mode = "multiple_models"
        rc = self.mod.cmd_hybrid(self.hybrid_args())
        self.assertNotEqual(rc, 0)
        self.assertFalse((self.caller / "out" / "result.rknn").exists())

    def test_nonzero_return_is_checked_without_assert(self):
        FakeRKNN.config_ret = -5
        rc = self.mod.cmd_hybrid(self.hybrid_args())
        self.assertNotEqual(rc, 0)
        self.assertTrue(all(inst.released for inst in FakeRKNN.instances))

        FakeRKNN.instances = []
        FakeRKNN.config_ret = 0
        FakeRKNN.step1_ret = -2
        rc = self.mod.cmd_hybrid(self.hybrid_args())
        self.assertNotEqual(rc, 0)
        self.assertTrue(all(inst.released for inst in FakeRKNN.instances))

    def test_fp16_nonzero_return_is_checked_without_assert(self):
        FakeRKNN.config_ret = -1
        args = SimpleNamespace(onnx="model file.onnx", out="out/fp16.rknn")
        rc = self.mod.cmd_fp16(args)
        self.assertNotEqual(rc, 0)
        self.assertTrue(all(inst.released for inst in FakeRKNN.instances))

    def test_int8_builds_with_dataset_and_checks_return(self):
        args = SimpleNamespace(onnx="model file.onnx", calib="calib set.txt",
                               out="out/int8.rknn")
        rc = self.mod.cmd_int8(args)
        self.assertEqual(rc, 0)
        out = self.caller / "out" / "int8.rknn"
        self.assertTrue(out.is_file())
        self.assertEqual(out.read_bytes(), b"exported-rknn")
        self.assertEqual(len(FakeRKNN.instances), 1)
        # 输入路径在进入 run_dir 前解析为绝对路径（chdir 后相对路径会失效），
        # 因此断言文件名与指向，而不是原始字符串。
        dataset_arg = FakeRKNN.instances[0].build_kwargs.get("dataset")
        self.assertTrue(str(dataset_arg).endswith("calib set.txt"))
        self.assertTrue(Path(dataset_arg).is_file())
        self.assertTrue(FakeRKNN.instances[0].build_kwargs.get("do_quantization"))
        self.assertTrue(FakeRKNN.instances[0].released)

        FakeRKNN.instances = []
        FakeRKNN.build_ret = -7
        rc = self.mod.cmd_int8(SimpleNamespace(
            onnx="model file.onnx", calib="calib set.txt", out="out/int8.rknn"))
        self.assertNotEqual(rc, 0)
        self.assertTrue(all(inst.released for inst in FakeRKNN.instances))

    def test_fp16_and_int8_do_not_pollute_caller_cwd(self):
        # FakeRKNN.load_onnx 会在 cwd 写 check*.onnx；fp16/int8 与 hybrid
        # 一样必须在独立 run_dir 内执行，结束时应清理 run_dir。
        rc = self.mod.cmd_fp16(SimpleNamespace(
            onnx="model file.onnx", out="out/fp16.rknn"))
        self.assertEqual(rc, 0)
        rc = self.mod.cmd_int8(SimpleNamespace(
            onnx="model file.onnx", calib="calib set.txt", out="out/int8b.rknn"))
        self.assertEqual(rc, 0)
        self.assertFalse((self.caller / "check0_test.onnx").exists())
        self.assertFalse(list((self.caller / "out").glob("fp16_run_*")))
        self.assertFalse(list((self.caller / "out").glob("int8_run_*")))

    def _write_policy(self, data):
        p = self.caller / "policy.json"
        import json
        p.write_text(json.dumps(data))
        return str(p)

    SAMPLE_CFG = (
        "custom_quantize_layers: {}\n"
        "quantize_parameters:\n"
        "    /vision_encoder/backbone/backbone.0/Conv_output_0:\n"
        "        qtype: asym\n"
        "        dtype: int8\n"
        "    /encoder/layers.0/linear1/MatMul_output_0_mm_tp_sw:\n"
        "        qtype: asym\n"
        "        dtype: int8\n"
        "    /bad/Unsqueeze_output_0:\n"
        "        qtype: asym\n"
        "        dtype: int8\n"
        "    action-rs:\n"
        "        qtype: asym\n"
        "        dtype: int8\n"
        "    action_int8:\n"
        "        qtype: asym\n"
        "        dtype: int8\n"
        "    model.encoder.layers.0.norm1.weight:\n"
        "        qtype: asym\n"
        "        dtype: int8\n"
    )

    def test_policy_applies_matches_records_counts_and_excludes(self):
        policy_path = self._write_policy({
            "name": "backbone_only",
            "rules": [{"pattern": "^/vision_encoder/backbone/", "dtype": "int8",
                       "label": "backbone"}],
            "default_dtype": "float16",
            "exclude": ["/bad/Unsqueeze_output_0"],
        })
        policy = self.mod.load_policy(policy_path)
        applied, report = self.mod.apply_policy_to_cfg(self.SAMPLE_CFG, policy)
        self.assertIn("custom_quantize_layers:\n", applied)
        self.assertIn("    /encoder/layers.0/linear1/MatMul_output_0_mm_tp_sw: float16\n",
                      applied)
        self.assertIn("    action-rs: float16\n", applied)
        self.assertIn("    action_int8: float16\n", applied)
        self.assertNotIn("model.encoder.layers.0.norm1.weight: float16", applied)
        self.assertNotIn("/vision_encoder/backbone/backbone.0/Conv_output_0: int8", applied)
        self.assertEqual(report["rules"][0]["matched_count"], 1)
        self.assertEqual(report["default"]["matched_count"], 3)
        self.assertEqual(report["excluded"],
                         [{"tensor": "/bad/Unsqueeze_output_0",
                           "original_dtype": "int8"}])
        self.assertEqual(report["unchanged"]["count"], 1)
        self.assertEqual(report["overrides"]["float16"]["count"], 3)

    def test_policy_empty_match_and_unmatched_tensors_fail(self):
        p_empty = self.mod.load_policy(self._write_policy({
            "rules": [{"pattern": "^/does_not_exist/", "dtype": "int8"}],
            "default_dtype": "float16"}))
        with self.assertRaises(self.mod.PolicyError):
            self.mod.apply_policy_to_cfg(self.SAMPLE_CFG, p_empty)
        p_unmatched = self.mod.load_policy(self._write_policy({
            "rules": [{"pattern": "^/vision_encoder/backbone/", "dtype": "int8"}]}))
        with self.assertRaises(self.mod.PolicyError):
            self.mod.apply_policy_to_cfg(self.SAMPLE_CFG, p_unmatched)

    def test_hybrid_step1_keeps_artifacts_and_report(self):
        work = self.caller / "step1_work"
        args = SimpleNamespace(onnx="model file.onnx", calib="calib set.txt",
                               work_dir=str(work), proposal=False)
        rc = self.mod.cmd_hybrid_step1(args)
        self.assertEqual(rc, 0)
        self.assertTrue((work / "fake.model").is_file())
        self.assertTrue((work / "fake.data").is_file())
        self.assertTrue((work / "fake.quantization.cfg").is_file())
        report = __import__("json").loads((work / "step1_report.json").read_text())
        self.assertEqual(report["status"], "ok")
        self.assertTrue(all(inst.released for inst in FakeRKNN.instances))

        # 已有产物目录必须拒绝覆盖
        FakeRKNN.instances = []
        rc = self.mod.cmd_hybrid_step1(args)
        self.assertNotEqual(rc, 0)
        self.assertEqual(FakeRKNN.instances, [])

    def test_hybrid_step2_applies_policy_and_preserves_old_out_on_failure(self):
        step1 = self.caller / "step1"
        step1.mkdir()
        (step1 / "m.model").write_bytes(b"m")
        (step1 / "m.data").write_bytes(b"d")
        (step1 / "m.quantization.cfg").write_text(self.SAMPLE_CFG)
        policy = self._write_policy({
            "name": "backbone_only",
            "rules": [{"pattern": "^/vision_encoder/backbone/", "dtype": "int8"}],
            "default_dtype": "float16",
            "exclude": ["/bad/Unsqueeze_output_0"],
        })
        out = self.caller / "out" / "step2.rknn"
        report = self.caller / "out" / "step2_report.json"
        applied = self.caller / "out" / "applied.cfg"
        args = SimpleNamespace(
            model_input=str(step1 / "m.model"), data_input=str(step1 / "m.data"),
            cfg=str(step1 / "m.quantization.cfg"), out=str(out), policy=policy,
            applied_cfg=str(applied), report=str(report))
        rc = self.mod.cmd_hybrid_step2(args)
        self.assertEqual(rc, 0)
        self.assertTrue(out.is_file())
        self.assertIn("/encoder/layers.0/linear1/MatMul_output_0_mm_tp_sw: float16",
                      applied.read_text())
        rep = __import__("json").loads(report.read_text())
        self.assertEqual(rep["status"], "ok")
        self.assertEqual(rep["policy"]["matched_total"], 4)
        self.assertEqual(rep["policy"]["overrides"]["float16"]["count"], 3)
        self.assertTrue(all(inst.released for inst in FakeRKNN.instances))

        # step2 失败时旧模型保持不动，诊断报告保留
        old_bytes = out.read_bytes()
        FakeRKNN.instances = []
        FakeRKNN.step2_ret = -3
        report_fail = self.caller / "out" / "step2_fail.json"
        args.report = str(report_fail)
        rc = self.mod.cmd_hybrid_step2(args)
        self.assertNotEqual(rc, 0)
        self.assertEqual(out.read_bytes(), old_bytes)
        self.assertEqual(
            __import__("json").loads(report_fail.read_text())["status"], "failed")
        self.assertTrue(all(inst.released for inst in FakeRKNN.instances))

    def test_hybrid_step2_policy_error_returns_nonzero_without_step2(self):
        step1 = self.caller / "step1"
        step1.mkdir()
        (step1 / "m.model").write_bytes(b"m")
        (step1 / "m.data").write_bytes(b"d")
        (step1 / "m.quantization.cfg").write_text(self.SAMPLE_CFG)
        policy = self._write_policy({
            "rules": [{"pattern": "^/nope/", "dtype": "int8"}],
            "default_dtype": "float16"})
        report = self.caller / "out" / "err_report.json"
        args = SimpleNamespace(
            model_input=str(step1 / "m.model"), data_input=str(step1 / "m.data"),
            cfg=str(step1 / "m.quantization.cfg"),
            out=str(self.caller / "out" / "never.rknn"), policy=policy,
            applied_cfg=None, report=str(report))
        rc = self.mod.cmd_hybrid_step2(args)
        self.assertNotEqual(rc, 0)
        self.assertEqual(FakeRKNN.instances, [])
        self.assertFalse((self.caller / "out" / "never.rknn").exists())
        self.assertEqual(
            __import__("json").loads(report.read_text())["status"], "failed")

    def test_hybrid_combined_with_policy_keeps_cfg_and_reports(self):
        FakeRKNN.step1_cfg_text = self.SAMPLE_CFG
        policy = self._write_policy({
            "name": "backbone_only",
            "rules": [{"pattern": "^/vision_encoder/backbone/", "dtype": "int8"}],
            "default_dtype": "float16",
            "exclude": ["/bad/Unsqueeze_output_0"],
        })
        args = SimpleNamespace(onnx="model file.onnx", calib="calib set.txt",
                               out="out/result.rknn", policy=policy,
                               work_dir=None, keep_model_data=False,
                               proposal=False)
        rc = self.mod.cmd_hybrid(args)
        self.assertEqual(rc, 0)
        self.assertTrue((self.caller / "out" / "result.rknn").is_file())
        run_dirs = list((self.caller / "out" / "hybrid_work").glob("run_*"))
        self.assertEqual(len(run_dirs), 1)
        run_dir = run_dirs[0]
        self.assertTrue((run_dir / "fake.quantization.cfg").is_file())
        self.assertTrue((run_dir / "quantization.applied.cfg").is_file())
        self.assertIn("/encoder/layers.0/linear1/MatMul_output_0_mm_tp_sw: float16",
                      (run_dir / "quantization.applied.cfg").read_text())
        self.assertTrue((run_dir / "conversion_report.json").is_file())
        self.assertFalse(list(run_dir.glob("*.model")))
        self.assertFalse(list(run_dir.glob("*.data")))


if __name__ == "__main__":
    unittest.main()
