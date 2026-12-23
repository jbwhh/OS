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
    step1_mode = "normal"

    def __init__(self, verbose=True):
        self.verbose = verbose
        self.released = False
        self.loaded = False
        FakeRKNN.instances.append(self)

    def config(self, **kwargs):
        return FakeRKNN.config_ret

    def load_onnx(self, **kwargs):
        self.loaded = True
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
            (cwd / "fake.quantization.cfg").write_text("cfg")
        elif FakeRKNN.step1_mode == "missing_model":
            (cwd / "fake.data").write_bytes(b"data")
            (cwd / "fake.quantization.cfg").write_text("cfg")
        elif FakeRKNN.step1_mode == "multiple_models":
            (cwd / "a.model").write_bytes(b"m1")
            (cwd / "b.model").write_bytes(b"m2")
            (cwd / "fake.data").write_bytes(b"data")
            (cwd / "fake.quantization.cfg").write_text("cfg")
        return 0

    def hybrid_quantization_step2(self, **kwargs):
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
        FakeRKNN.step1_mode = "normal"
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
        self.assertEqual(FakeRKNN.instances[0].build_kwargs.get("dataset"),
                         "calib set.txt")
        self.assertTrue(FakeRKNN.instances[0].build_kwargs.get("do_quantization"))
        self.assertTrue(FakeRKNN.instances[0].released)

        FakeRKNN.instances = []
        FakeRKNN.build_ret = -7
        rc = self.mod.cmd_int8(SimpleNamespace(
            onnx="model file.onnx", calib="calib set.txt", out="out/int8.rknn"))
        self.assertNotEqual(rc, 0)
        self.assertTrue(all(inst.released for inst in FakeRKNN.instances))


if __name__ == "__main__":
    unittest.main()
