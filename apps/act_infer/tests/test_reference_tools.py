#!/usr/bin/env python3
"""参考生成/导出器/共享工具的回归测试（假 torch/onnx/PIL 模块，无模型依赖）。"""
import contextlib
import hashlib
import importlib
import io
import json
import os
import sys
import tempfile
import types
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest import mock

import numpy as np

ROOT = Path(__file__).resolve().parents[3]
TOOLS = ROOT / "tools"

LOAD_CALLS = []


class FakeTensor:
    def __init__(self, data=None):
        self.data = np.asarray(data if data is not None else [])

    def unsqueeze(self, dim):
        return self

    def to(self, device):
        return self

    def numpy(self):
        return self.data


FAKE_TORCH = types.ModuleType("torch")
FAKE_TORCH.__version__ = "fake-torch"


class FakeModule:
    def __init__(self):
        pass

    def eval(self):
        return self


def _fake_torch_load(*args, **kwargs):
    LOAD_CALLS.append((args, kwargs))
    impl = getattr(FAKE_TORCH, "_load_impl", None)
    if impl is None:
        raise RuntimeError("load impl not set")
    return impl(*args, **kwargs)


FAKE_TORCH.nn = SimpleNamespace(Module=FakeModule)
FAKE_TORCH.float32 = "float32"
FAKE_TORCH.load = _fake_torch_load
FAKE_TORCH.no_grad = lambda: contextlib.nullcontext()
FAKE_TORCH.tensor = lambda data, dtype=None, device=None: FakeTensor(data)
FAKE_TORCH.where = lambda cond, a, b: a
FAKE_TORCH.zeros = lambda *shape: FakeTensor(np.zeros(shape, dtype=np.float32))
FAKE_TORCH.from_numpy = lambda arr: FakeTensor(arr)


def _fake_onnx_export(wrapper, inputs, path, **kwargs):
    Path(path).write_bytes(b"fake-onnx")


FAKE_TORCH.onnx = SimpleNamespace(export=_fake_onnx_export)

FAKE_TORCHVISION = types.ModuleType("torchvision")
FAKE_TRANSFORMS = types.ModuleType("torchvision.transforms")


class FakeCompose:
    def __init__(self, ops):
        self.ops = ops

    def __call__(self, x):
        return x


FAKE_TRANSFORMS.Compose = FakeCompose
FAKE_TRANSFORMS.Resize = lambda *a, **k: None
FAKE_TRANSFORMS.ToTensor = lambda: None
FAKE_TRANSFORMS.Normalize = lambda **k: None
FAKE_TORCHVISION.transforms = FAKE_TRANSFORMS

FAKE_PIL = types.ModuleType("PIL")
FAKE_PIL_IMAGE = types.ModuleType("PIL.Image")


class FakeImageFile:
    def convert(self, *args):
        return self

    def resize(self, *args):
        return self


FAKE_PIL_IMAGE.open = lambda path: FakeImageFile()
FAKE_PIL_IMAGE.BILINEAR = 2
FAKE_PIL.Image = FAKE_PIL_IMAGE

FAKE_ACT = types.ModuleType("act")
FAKE_ACT_CONFIG = types.ModuleType("act.configuration_act")
FAKE_ACT_MODEL = types.ModuleType("act.modeling_act")


class FakeACTConfig:
    def __init__(self, **kwargs):
        self.kwargs = kwargs
        self.__dict__.update(kwargs)


class FakeACTModel:
    def __init__(self, config):
        self.config = config
        self.state_dict = None
        self.latent = None

    def load_state_dict(self, state_dict):
        self.state_dict = state_dict

    def set_inference_latent(self, mu, sigma):
        self.latent = (mu, sigma)

    def to(self, device):
        return self

    def eval(self):
        return self


FAKE_ACT_CONFIG.ACTConfig = FakeACTConfig
FAKE_ACT_MODEL.ACTModel = FakeACTModel
FAKE_ACT.configuration_act = FAKE_ACT_CONFIG
FAKE_ACT.modeling_act = FAKE_ACT_MODEL

FAKE_ONNX = types.ModuleType("onnx")


def _fake_io(name):
    return SimpleNamespace(
        name=name,
        type=SimpleNamespace(tensor_type=SimpleNamespace(
            shape=SimpleNamespace(dim=[SimpleNamespace(dim_value=1)]))),
    )


class FakeOnnxModel:
    def __init__(self):
        self.ir_version = 17
        self.opset_import = [SimpleNamespace(version=17)]
        self.graph = SimpleNamespace(input=[_fake_io("image")],
                                     output=[_fake_io("action")])


FAKE_ONNX.load = lambda path: FakeOnnxModel()
FAKE_ONNX.checker = SimpleNamespace(check_model=lambda model: None)

FAKE_ORT = types.ModuleType("onnxruntime")


class FakeOrtSession:
    def __init__(self, *args, **kwargs):
        pass

    def run(self, names, feeds):
        return [np.zeros((1, 8, 3), dtype=np.float32)]


FAKE_ORT.InferenceSession = FakeOrtSession

COMMON = FREEZE = EXPORT = EXPORT4D = None


def setUpModule():
    global COMMON, FREEZE, EXPORT, EXPORT4D
    # 假模块必须在 import tools 之前注入，避免测试环境依赖 torch/onnx/PIL
    sys.modules["torch"] = FAKE_TORCH
    sys.modules["torchvision"] = FAKE_TORCHVISION
    sys.modules["torchvision.transforms"] = FAKE_TRANSFORMS
    sys.modules["PIL"] = FAKE_PIL
    sys.modules["PIL.Image"] = FAKE_PIL_IMAGE
    sys.modules["act"] = FAKE_ACT
    sys.modules["act.configuration_act"] = FAKE_ACT_CONFIG
    sys.modules["act.modeling_act"] = FAKE_ACT_MODEL
    sys.modules["onnx"] = FAKE_ONNX
    sys.modules["onnxruntime"] = FAKE_ORT
    if str(TOOLS) not in sys.path:
        sys.path.insert(0, str(TOOLS))
    for name in ("common", "freeze_reference", "export_onnx", "export_onnx4d"):
        sys.modules.pop(name, None)
    COMMON = importlib.import_module("common")
    FREEZE = importlib.import_module("freeze_reference")
    EXPORT = importlib.import_module("export_onnx")
    EXPORT4D = importlib.import_module("export_onnx4d")


def write_stats(path: Path, q01_state=(-0.079, 0.0), q99_state=(0.2, 0.2),
                q01_action=(-0.1, 0.0, 0.0), q99_action=(0.2, 0.2, 0.0)):
    path.write_text(json.dumps({
        "observation.state": {"q01": list(q01_state), "q99": list(q99_state)},
        "action": {"q01": list(q01_action), "q99": list(q99_action)},
    }))


class LoadCheckpointTest(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.ckpt = Path(self.tmp.name) / "model.pt"
        self.ckpt.write_bytes(b"fake-checkpoint")
        self.digest = hashlib.sha256(self.ckpt.read_bytes()).hexdigest()
        self.old_env = {k: os.environ.get(k) for k in
                        ("ACT_CHECKPOINT_SHA256", "ACT_ALLOW_UNSAFE_CHECKPOINT_LOAD")}
        for k in self.old_env:
            os.environ.pop(k, None)
        LOAD_CALLS.clear()
        self.safe_fail = True
        FAKE_TORCH._load_impl = self._load_impl

    def tearDown(self):
        for k, v in self.old_env.items():
            if v is None:
                os.environ.pop(k, None)
            else:
                os.environ[k] = v
        self.tmp.cleanup()

    def _load_impl(self, path, map_location=None, weights_only=True):
        if weights_only and self.safe_fail:
            raise RuntimeError("WeightsUnpickler: unsupported global")
        return {"model_state_dict": {}, "config": {}}

    def weights_only_calls(self):
        return [kw.get("weights_only") for _, kw in LOAD_CALLS]

    def test_safe_load_failure_does_not_fallback_by_default(self):
        self.safe_fail = True
        with self.assertRaises(RuntimeError) as ctx:
            COMMON.load_checkpoint(self.ckpt)
        self.assertIn("weights_only=False", str(ctx.exception))
        self.assertEqual(self.weights_only_calls(), [True])

    def test_opt_in_without_expected_digest_refuses_unsafe_load(self):
        self.safe_fail = True
        os.environ["ACT_ALLOW_UNSAFE_CHECKPOINT_LOAD"] = "1"
        with self.assertRaises(RuntimeError) as ctx:
            COMMON.load_checkpoint(self.ckpt)
        self.assertIn("ACT_CHECKPOINT_SHA256", str(ctx.exception))
        self.assertEqual(self.weights_only_calls(), [True])

    def test_opt_in_with_digest_mismatch_refuses_load(self):
        self.safe_fail = True
        os.environ["ACT_ALLOW_UNSAFE_CHECKPOINT_LOAD"] = "1"
        os.environ["ACT_CHECKPOINT_SHA256"] = "0" * 64
        with self.assertRaises(RuntimeError):
            COMMON.load_checkpoint(self.ckpt)
        self.assertEqual(LOAD_CALLS, [])

    def test_opt_in_with_trusted_digest_allows_unsafe_load(self):
        self.safe_fail = True
        os.environ["ACT_ALLOW_UNSAFE_CHECKPOINT_LOAD"] = "1"
        os.environ["ACT_CHECKPOINT_SHA256"] = self.digest
        model, config = COMMON.load_checkpoint(self.ckpt)
        self.assertIsInstance(model, FakeACTModel)
        self.assertEqual(config, {})
        self.assertEqual(self.weights_only_calls(), [True, False])

    def test_normal_safe_load(self):
        self.safe_fail = False
        model, _ = COMMON.load_checkpoint(self.ckpt)
        self.assertIsInstance(model, FakeACTModel)
        self.assertEqual(self.weights_only_calls(), [True])


class StatsAndFramesTest(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.base = Path(self.tmp.name)
        self.old_dataset = COMMON.DATASET_DIR
        self.old_build = COMMON.BUILD_DIR
        self.old_delivered = COMMON.DELIVERED_ASSETS
        self.old_default_ref = COMMON.DEFAULT_REFERENCE_ALL
        COMMON.DATASET_DIR = self.base / "official" / "dataset"
        COMMON.BUILD_DIR = self.base / "build"
        COMMON.DELIVERED_ASSETS = self.base / "delivered"

    def tearDown(self):
        COMMON.DATASET_DIR = self.old_dataset
        COMMON.BUILD_DIR = self.old_build
        COMMON.DELIVERED_ASSETS = self.old_delivered
        COMMON.DEFAULT_REFERENCE_ALL = self.old_default_ref
        self.tmp.cleanup()

    def test_explicit_stats_missing_empty_corrupt_wrong_shape_fail(self):
        default_stats = COMMON.DATASET_DIR / "meta" / "stats.json"
        default_stats.parent.mkdir(parents=True)
        write_stats(default_stats)  # 即使默认 stats 存在，显式坏路径也不能回退

        missing = self.base / "missing.json"
        with self.assertRaises(FileNotFoundError):
            COMMON.load_stats(missing)

        empty = self.base / "empty.json"
        empty.write_text("")
        with self.assertRaises(ValueError):
            COMMON.load_stats(empty)

        corrupt = self.base / "corrupt.json"
        corrupt.write_text("{broken")
        with self.assertRaises(ValueError):
            COMMON.load_stats(corrupt)

        wrong = self.base / "wrong.json"
        write_stats(wrong, q01_state=(0.0,))
        with self.assertRaises(ValueError):
            COMMON.load_stats(wrong)

        valid = self.base / "valid.json"
        write_stats(valid)
        got = COMMON.load_stats(valid)
        self.assertEqual(got["state_q01"], [-0.079, 0.0])
        # 未显式指定才走默认候选
        self.assertEqual(COMMON.load_stats()["action_q99"], [0.2, 0.2, 0.0])

    def test_frames_dir_resolution_candidates(self):
        delivered = COMMON.DELIVERED_ASSETS
        delivered.mkdir(parents=True)
        official = COMMON.DATASET_DIR / "videos" / "observation.images.fpv" / "chunk-000"

        # 仅下载默认目录存在
        self.assertEqual(COMMON.resolve_frames_dir(), delivered)
        # 官方目录存在时优先官方目录
        official.mkdir(parents=True)
        self.assertEqual(COMMON.resolve_frames_dir(), official)
        # 显式目录优先，且空目录原样返回由上层拒绝
        empty = self.base / "empty dir"
        empty.mkdir()
        self.assertEqual(COMMON.resolve_frames_dir(empty), empty)
        # 显式不存在报错
        with self.assertRaises(FileNotFoundError):
            COMMON.resolve_frames_dir(self.base / "no-such-dir")
        # 两者都不存在时报错
        official.rmdir()
        delivered.rmdir()
        with self.assertRaises(FileNotFoundError):
            COMMON.resolve_frames_dir()


def valid_chunk(value=0.0):
    return [[value] * 3 for _ in range(8)]


def first_for_direction(direction):
    if direction == "left":
        return [-0.1, 0.1, 0.0]
    if direction == "right":
        return [0.1, -0.1, 0.0]
    return [0.0, 0.0, 0.0]


class FreezeReferenceTest(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.base = Path(self.tmp.name)
        self.frames = self.base / "frames"
        self.frames.mkdir()
        for name in COMMON.GOLDEN:
            (self.frames / name).write_bytes(b"jpg")
        self.out = self.base / "reference.json"
        self.infer_map = {}

    def tearDown(self):
        self.tmp.cleanup()

    def fake_infer(self, model, config, stats, path):
        name = Path(path).name
        item = self.infer_map.get(name, ("left", 0.0))
        direction, value = item
        return valid_chunk(value), first_for_direction(direction)

    def run_freeze(self, argv):
        with mock.patch.object(FREEZE, "load_checkpoint",
                               return_value=(object(), {"state_dim": 2, "action_dim": 3, "action_chunk_size": 8})), \
             mock.patch.object(FREEZE, "load_stats", return_value={}), \
             mock.patch.object(FREEZE, "infer", side_effect=self.fake_infer), \
             contextlib.redirect_stdout(io.StringIO()):
            return FREEZE.main(argv)

    def test_normal_2d_chunk_and_write(self):
        self.out.write_bytes(b"OLD")
        self.infer_map = {"frame_000000.jpg": ("left", 0.01),
                          "frame_000227.jpg": ("right", 0.02)}
        self.run_freeze(["--frames-dir", str(self.frames), "--out", str(self.out)])
        doc = json.loads(self.out.read_text())
        self.assertEqual(len(doc["frames"]), 2)
        self.assertEqual(len(doc["frames"][0]["action_chunk"]), 8)
        self.assertEqual(len(doc["frames"][0]["action_chunk"][0]), 3)

    def test_bad_chunk_shape_nan_inf_fail_without_replacing_old(self):
        cases = [
            ("wrong_shape", [[0.0, 0.0] for _ in range(8)]),
            ("wrong_rows", [[0.0] * 3 for _ in range(7)]),
            ("nan", [[float("nan")] * 3 for _ in range(8)]),
            ("inf", [[float("inf")] * 3 for _ in range(8)]),
        ]
        for label, chunk in cases:
            with self.subTest(label=label):
                self.out.write_bytes(b"OLD-BYTES")
                self.infer_map = {"frame_000000.jpg": ("left", chunk),
                                  "frame_000227.jpg": ("right", valid_chunk())}
                orig = self.fake_infer

                def bad_infer(model, config, stats, path, _chunk=chunk, _orig=orig):
                    if Path(path).name == "frame_000000.jpg":
                        return _chunk, first_for_direction("left")
                    return _orig(model, config, stats, path)

                with mock.patch.object(FREEZE, "load_checkpoint",
                                       return_value=(object(), {"state_dim": 2, "action_dim": 3, "action_chunk_size": 8})), \
                     mock.patch.object(FREEZE, "load_stats", return_value={}), \
                     mock.patch.object(FREEZE, "infer", side_effect=bad_infer), \
                     contextlib.redirect_stdout(io.StringIO()):
                    with self.assertRaises((ValueError, SystemExit)):
                        FREEZE.main(["--frames-dir", str(self.frames),
                                     "--out", str(self.out)])
                self.assertEqual(self.out.read_bytes(), b"OLD-BYTES")
                self.assertFalse(self.out.with_suffix(".json.part").exists())

    def test_bad_first_step_fails_without_replacing_old(self):
        self.out.write_bytes(b"OLD-BYTES")
        with mock.patch.object(FREEZE, "load_checkpoint",
                               return_value=(object(), {"state_dim": 2, "action_dim": 3, "action_chunk_size": 8})), \
             mock.patch.object(FREEZE, "load_stats", return_value={}), \
             mock.patch.object(FREEZE, "infer",
                               return_value=(valid_chunk(), [0.1, float("nan"), 0.0])), \
             contextlib.redirect_stdout(io.StringIO()):
            with self.assertRaises((ValueError, SystemExit)):
                FREEZE.main(["--frames-dir", str(self.frames), "--out", str(self.out)])
        self.assertEqual(self.out.read_bytes(), b"OLD-BYTES")

    def test_golden_mismatch_does_not_replace_old_reference(self):
        self.out.write_bytes(b"OLD-BYTES")
        self.infer_map = {"frame_000000.jpg": ("right", 0.0),  # 期望 left
                          "frame_000227.jpg": ("right", 0.0)}
        with self.assertRaises(SystemExit) as ctx:
            self.run_freeze(["--frames-dir", str(self.frames), "--out", str(self.out)])
        self.assertIn("黄金向量不一致", str(ctx.exception))
        self.assertEqual(self.out.read_bytes(), b"OLD-BYTES")

    def test_all_rejects_empty_and_incomplete_or_extra_frames(self):
        empty = self.base / "empty"
        empty.mkdir()
        self.out.write_bytes(b"OLD-BYTES")
        with self.assertRaises(SystemExit):
            self.run_freeze(["--all", "--frames-dir", str(empty), "--out", str(self.out)])
        self.assertEqual(self.out.read_bytes(), b"OLD-BYTES")

        incomplete = self.base / "incomplete"
        incomplete.mkdir()
        for name in COMMON.GOLDEN:
            (incomplete / name).write_bytes(b"jpg")
        with self.assertRaises(SystemExit):
            self.run_freeze(["--all", "--frames-dir", str(incomplete),
                             "--out", str(self.out)])
        self.assertEqual(self.out.read_bytes(), b"OLD-BYTES")

        extra = self.base / "extra"
        extra.mkdir()
        for i in range(666):
            (extra / f"frame_{i:06d}.jpg").write_bytes(b"jpg")
        (extra / "frame_999999.jpg").write_bytes(b"jpg")
        with self.assertRaises(SystemExit):
            self.run_freeze(["--all", "--frames-dir", str(extra),
                             "--out", str(self.out)])
        self.assertEqual(self.out.read_bytes(), b"OLD-BYTES")

    def test_all_exact_666_succeeds_from_default_downloaded_dir(self):
        old_dataset = COMMON.DATASET_DIR
        old_delivered = COMMON.DELIVERED_ASSETS
        old_ref = COMMON.DEFAULT_REFERENCE_ALL
        old_freeze_ref = FREEZE.DEFAULT_REFERENCE_ALL
        try:
            delivered = self.base / "delivered assets"
            delivered.mkdir()
            for i in range(666):
                (delivered / f"frame_{i:06d}.jpg").write_bytes(b"jpg")
            COMMON.DATASET_DIR = self.base / "no-official" / "dataset"
            COMMON.DELIVERED_ASSETS = delivered
            ref_all = self.base / "out assets" / "reference_all.json"
            COMMON.DEFAULT_REFERENCE_ALL = ref_all
            FREEZE.DEFAULT_REFERENCE_ALL = ref_all

            def infer_for_all(model, config, stats, path):
                name = Path(path).name
                direction = {"frame_000000.jpg": "left",
                             "frame_000227.jpg": "right"}.get(name, "straight")
                return valid_chunk(0.0), first_for_direction(direction)

            with mock.patch.object(FREEZE, "load_checkpoint",
                                   return_value=(object(), {"state_dim": 2, "action_dim": 3, "action_chunk_size": 8})), \
                 mock.patch.object(FREEZE, "load_stats", return_value={}), \
                 mock.patch.object(FREEZE, "infer", side_effect=infer_for_all), \
                 contextlib.redirect_stdout(io.StringIO()):
                FREEZE.main(["--all"])
            doc = json.loads(ref_all.read_text())
            self.assertEqual(len(doc["frames"]), 666)
            self.assertEqual({f["frame"] for f in doc["frames"]},
                             set(COMMON.EXPECTED_FRAME_NAMES))
        finally:
            COMMON.DATASET_DIR = old_dataset
            COMMON.DELIVERED_ASSETS = old_delivered
            COMMON.DEFAULT_REFERENCE_ALL = old_ref
            FREEZE.DEFAULT_REFERENCE_ALL = old_freeze_ref


class FakeWrappedImage:
    def __init__(self):
        self.arr = np.zeros((1, 1, 3, 224, 224), dtype=np.float32)

    def numpy(self):
        return self.arr

    def squeeze(self, dim):
        return self


class FakeChunkResult:
    def __init__(self, data):
        self.arr = data

    def numpy(self):
        return self.arr


class ExportFlowTest(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.base = Path(self.tmp.name)
        self.frames = self.base / "frames"
        self.frames.mkdir()
        for name in COMMON.GOLDEN:
            (self.frames / name).write_bytes(b"jpg")
        self.ref = self.base / "reference_all.json"
        self._write_reference(self.ref)
        self.old_default_ref = COMMON.DEFAULT_REFERENCE_ALL
        COMMON.DEFAULT_REFERENCE_ALL = self.ref
        self.old_out5 = EXPORT.OUT
        self.old_build5 = EXPORT.BUILD_DIR
        self.old_out4 = EXPORT4D.OUT
        self.old_build4 = EXPORT4D.BUILD_DIR
        EXPORT.OUT = self.base / "act.onnx"
        EXPORT.BUILD_DIR = self.base / "build"
        EXPORT4D.OUT = self.base / "act_4d.onnx"
        EXPORT4D.BUILD_DIR = self.base / "build"

    def tearDown(self):
        COMMON.DEFAULT_REFERENCE_ALL = self.old_default_ref
        EXPORT.OUT = self.old_out5
        EXPORT.BUILD_DIR = self.old_build5
        EXPORT4D.OUT = self.old_out4
        EXPORT4D.BUILD_DIR = self.old_build4
        self.tmp.cleanup()

    def _write_reference(self, path):
        frames = []
        for name, direction in COMMON.GOLDEN.items():
            frames.append({
                "frame": name,
                "first_step": first_for_direction(direction),
                "action_chunk": valid_chunk(0.0),
                "direction": direction,
                "expected": direction,
            })
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps({
            "torch": "fake", "checkpoint": "fake", "infer_cvae": False,
            "stats": {}, "frames": frames,
        }))

    def run_export(self, mod, argv):
        with mock.patch.object(mod, "load_checkpoint",
                               return_value=(FakeModule(), {"state_dim": 2, "action_dim": 3, "action_chunk_size": 8})), \
             mock.patch.object(mod, "load_stats", return_value={}), \
             mock.patch.object(mod, "process_image",
                               side_effect=lambda path, device="cpu": FakeWrappedImage()), \
             mock.patch.object(mod, "normalize_state",
                               side_effect=lambda state, stats: FakeWrappedImage()), \
             mock.patch.object(mod, "denormalize_action",
                               side_effect=lambda action, stats: FakeChunkResult(
                                   np.zeros((8, 3), dtype=np.float32))), \
             contextlib.redirect_stdout(io.StringIO()):
            mod.main(argv)

    def test_export_onnx_uses_reference_all_without_build_reference(self):
        self.assertFalse((ROOT / "build" / "reference.json").exists())
        self.run_export(EXPORT, ["--frames-dir", str(self.frames)])
        self.assertTrue(EXPORT.OUT.is_file())
        self.assertFalse((ROOT / "build" / "reference.json").exists())

    def test_export_onnx4d_uses_reference_all_without_build_reference(self):
        self.run_export(EXPORT4D, ["--frames-dir", str(self.frames)])
        self.assertTrue(EXPORT4D.OUT.is_file())

    def test_export_missing_reference_fails_with_actionable_error(self):
        COMMON.DEFAULT_REFERENCE_ALL = self.base / "no-such-reference.json"
        with self.assertRaises(FileNotFoundError) as ctx:
            self.run_export(EXPORT, ["--frames-dir", str(self.frames)])
        self.assertIn("freeze_reference.py --all", str(ctx.exception))


if __name__ == "__main__":
    unittest.main()
