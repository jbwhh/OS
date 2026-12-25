#!/usr/bin/env python3
"""tools/make_calib_dataset.py 的真实状态匹配、dataset.txt 格式与错误拒绝测试。

使用轻量 stub 替代 torch/torchvision/pyarrow，保证不装重型依赖的主机也能跑单测。
"""
import importlib.util
import sys
import tempfile
import types
import unittest
from pathlib import Path
from types import SimpleNamespace

import numpy as np

ROOT = Path(__file__).resolve().parents[3]
TOOL = ROOT / "tools" / "make_calib_dataset.py"


class FakeTensor:
    def __init__(self, arr):
        self.arr = np.asarray(arr, dtype=np.float32)

    def squeeze(self, dim=None):
        return FakeTensor(np.squeeze(self.arr, axis=dim) if dim is not None else np.squeeze(self.arr))

    def reshape(self, *shape):
        return FakeTensor(self.arr.reshape(*shape))

    def numpy(self):
        return self.arr


def load_module(state_map=None, strict_common=False):
    """以 stub common 加载 make_calib_dataset.py，返回模块句柄。"""
    saved = sys.modules.get("common")
    fake_common = types.ModuleType("common")
    fake_common.DATASET_DIR = Path("/nonexistent-dataset")
    fake_common.load_stats = lambda: {
        "state_q01": [-0.079, 0.0], "state_q99": [0.2, 0.2],
        "action_q01": [-0.1, 0.0, 0.0], "action_q99": [0.2, 0.2, 0.0],
    }
    fake_common.normalize_state = lambda st, stats: FakeTensor(np.asarray(st, dtype=np.float32).reshape(1, -1))
    fake_common.process_image = lambda p: FakeTensor(np.zeros((1, 1, 3, 224, 224), dtype=np.float32))
    fake_common.frame_path = lambda name, d: Path(d) / name
    fake_common.resolve_frames_dir = lambda: Path("/nonexistent-frames")

    sys.modules["common"] = fake_common
    try:
        spec = importlib.util.spec_from_file_location("make_calib_dataset_under_test", TOOL)
        mod = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(mod)
    finally:
        if saved is not None:
            sys.modules["common"] = saved
        else:
            sys.modules.pop("common", None)
    return mod


class MakeCalibDatasetTest(unittest.TestCase):
    def test_load_state_by_frame_maps_by_filename_not_row_order(self):
        mod = load_module()
        fake_pq = types.ModuleType("pyarrow.parquet")

        rows_by_file = {
            "/fake/data/b.parquet": [
                {"observation.image": "videos/chunk-000/frame_000005.jpg", "observation.state": [0.1, -0.1]},
            ],
            "/fake/data/a.parquet": [
                {"observation.image": "videos/chunk-000/frame_000001.jpg", "observation.state": [0.2, 0.15]},
            ],
        }

        class FakeTable:
            def __init__(self, rows):
                self._rows = rows

            def to_pylist(self):
                return self._rows

        fake_pq.read_table = lambda path, columns=None: FakeTable(rows_by_file[str(path)])

        saved_pq_pkg = sys.modules.get("pyarrow")
        saved_pq = sys.modules.get("pyarrow.parquet")
        pkg = types.ModuleType("pyarrow")
        pkg.parquet = fake_pq
        sys.modules["pyarrow"] = pkg
        sys.modules["pyarrow.parquet"] = fake_pq
        try:
            with tempfile.TemporaryDirectory() as td:
                d = Path(td)
                (d / "b.parquet").write_bytes(b"stub")
                (d / "a.parquet").write_bytes(b"stub")
                # 文件名按字符串排序在临时目录重命名后验证映射逻辑
                orig_glob = Path.rglob
                def fake_rglob(self, pattern):
                    if str(self) == str(d):
                        return iter([Path("/fake/data/b.parquet"), Path("/fake/data/a.parquet")])
                    return orig_glob(self, pattern)
                Path.rglob = fake_rglob
                try:
                    m = mod.load_state_by_frame(d)
                finally:
                    Path.rglob = orig_glob
                self.assertEqual(m, {
                    "frame_000001.jpg": [0.2, 0.15],
                    "frame_000005.jpg": [0.1, -0.1],
                })
        finally:
            if saved_pq_pkg is not None:
                sys.modules["pyarrow"] = saved_pq_pkg
            else:
                sys.modules.pop("pyarrow", None)
            if saved_pq is not None:
                sys.modules["pyarrow.parquet"] = saved_pq
            else:
                sys.modules.pop("pyarrow.parquet", None)

    def test_main_writes_per_sample_states_and_dataset_txt(self):
        with tempfile.TemporaryDirectory() as td:
            td = Path(td)
            frames = td / "frames"
            frames.mkdir()
            # 构造 6 帧，stride=2 抽 3 帧 -> frame_000000, 000002, 000004
            for i in range(6):
                (frames / f"frame_{i:06d}.jpg").write_bytes(b"jpg")

            mod = load_module()
            mod.resolve_frames_dir = lambda: frames
            mod.load_state_by_frame = lambda d: {
                f"frame_{i:06d}.jpg": [0.05 * i, -0.02 * i] for i in range(6)
            }

            orig_argv = sys.argv
            out_dir = td / "calib_out"
            sys.argv = ["make_calib_dataset.py", "--out", str(out_dir), "--count", "3", "--stride", "2", "--data-dir", str(td)]
            try:
                rc = mod.main()
            finally:
                sys.argv = orig_argv
            self.assertEqual(rc, 0)

            lines = (out_dir / "dataset.txt").read_text().strip().splitlines()
            self.assertEqual(len(lines), 3)
            for i, line in enumerate(lines):
                parts = line.split(" ")
                self.assertEqual(len(parts), 2, f"dataset.txt 每行应两个路径: {line}")
                img = np.load(parts[0])
                st = np.load(parts[1])
                self.assertEqual(img.shape, (1, 3, 224, 224))
                self.assertEqual(st.shape, (1, 2))
                self.assertEqual(st.dtype, np.float32)
            # 三个样本 state 来自不同帧的原始值（非固定常量）
            s0 = np.load(lines[0].split(" ")[1])
            s1 = np.load(lines[1].split(" ")[1])
            self.assertFalse(np.allclose(s0, s1), f"校准状态不应全部相同: {s0} vs {s1}")

    def test_missing_frame_state_fails_loudly_without_writing_dataset_txt(self):
        with tempfile.TemporaryDirectory() as td:
            td = Path(td)
            frames = td / "frames"
            frames.mkdir()
            (frames / "frame_000000.jpg").write_bytes(b"jpg")

            mod = load_module()
            mod.resolve_frames_dir = lambda: frames
            mod.load_state_by_frame = lambda d: {"frame_000099.jpg": [0.1, 0.1]}

            out_dir = td / "calib_out"
            orig_argv = sys.argv
            sys.argv = ["make_calib_dataset.py", "--out", str(out_dir), "--count", "1", "--stride", "1"]
            try:
                with self.assertRaises(SystemExit) as cm:
                    mod.main()
            finally:
                sys.argv = orig_argv
            self.assertTrue(isinstance(cm.exception.code, str) and "找不到" in cm.exception.code)
            self.assertFalse((out_dir / "dataset.txt").exists(), "错配失败时不应留下可被误用的 dataset.txt")

    def test_legacy_constant_zero_state_requires_explicit_flag(self):
        with tempfile.TemporaryDirectory() as td:
            td = Path(td)
            frames = td / "frames"
            frames.mkdir()
            (frames / "frame_000000.jpg").write_bytes(b"jpg")

            mod = load_module()
            mod.resolve_frames_dir = lambda: frames
            # 显式 --constant-zero-state 时不应触发 parquet 读取
            def forbid_parquet(d):
                raise AssertionError("不应在显式零状态模式下读取 parquet")
            mod.load_state_by_frame = forbid_parquet

            out_dir = td / "legacy"
            orig_argv = sys.argv
            # 校准抽样不足（1 < 128）现在必须 --allow-fewer 显式放行，
            # legacy 零状态调试路径也不例外。
            sys.argv = ["make_calib_dataset.py", "--out", str(out_dir),
                        "--constant-zero-state", "--allow-fewer"]
            try:
                rc = mod.main()
            finally:
                sys.argv = orig_argv
            self.assertEqual(rc, 0)
            st = np.load(str(out_dir / "sample_000_state.npy"))
            self.assertTrue(np.allclose(st, 0.0))


if __name__ == "__main__":
    unittest.main()
