#!/usr/bin/env python3
"""LayerNorm 通道尺度重参数化数学等价性测试（不依赖 torch/onnx）。"""
import importlib.util
import unittest
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[3]
TOOL = ROOT / "tools" / "reparam_layernorm.py"


def load_module():
    spec = importlib.util.spec_from_file_location("reparam_layernorm_mod", TOOL)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


class ReparamLayerNormTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.mod = load_module()

    def test_params_are_integer_zero_point_and_positive_scale(self):
        rng = np.random.default_rng(0)
        x = rng.normal(size=(64, 16)).astype(np.float32)
        p = self.mod.params_from_range(x.min(0), x.max(0))
        self.assertIsInstance(p["target_zero_point"], int)
        self.assertTrue(np.all(p["r"] > 0))
        self.assertTrue(np.all(np.isfinite(p["r"])))
        self.assertTrue(np.all(np.isfinite(p["b"])))
        self.assertAlmostEqual(
            p["target_min"], -p["target_zero_point"] * p["target_delta"], places=5)

    def test_affine_transform_is_exact_in_fp32(self):
        rng = np.random.default_rng(1)
        hidden, out = 16, 3
        x = (rng.normal(size=(80, hidden)) * 3.0 + 1.5).astype(np.float32)
        W = rng.normal(size=(out, hidden)).astype(np.float32)
        bias = rng.normal(size=(out,)).astype(np.float32)
        p = self.mod.params_from_range(x.min(0), x.max(0))
        r, b = p["r"], p["b"]
        y = x / r - b
        W_new = W * r[None, :]
        bias_new = bias + W_new @ b
        np.testing.assert_allclose(y @ W_new.T + bias_new, x @ W.T + bias,
                                   rtol=1e-5, atol=2e-5)

    def test_reparam_layerwise_quant_matches_per_channel_quant(self):
        rng = np.random.default_rng(2)
        hidden, out = 8, 4
        # 各通道尺度差异明显，确保重参数化有实际效果
        scales = np.array([0.1, 0.2, 0.5, 1.0, 2.0, 0.3, 5.0, 0.7], dtype=np.float32)
        x = (rng.normal(size=(128, hidden)).astype(np.float32) * scales
             + np.linspace(-2, 3, hidden, dtype=np.float32))
        W = rng.normal(size=(out, hidden)).astype(np.float32)
        bias = rng.normal(size=(out,)).astype(np.float32)
        p = self.mod.params_from_range(x.min(0), x.max(0))
        r, b = p["r"], p["b"]
        W_new = W * r[None, :]
        bias_new = bias + W_new @ b

        def quant(v, delta, zp):
            q = np.clip(np.round(v / delta) + zp, 0, 255)
            return (q - zp) * delta

        out_pc = quant(x, p["delta"], p["zero_point"]) @ W.T + bias
        y_new = x / r - b
        out_reparam = (quant(y_new, p["target_delta"], p["target_zero_point"])
                       @ W_new.T + bias_new)
        # 同一量化网格；浮点除法可能使极少量边界点差 1 个量化步长
        np.testing.assert_allclose(out_reparam, out_pc, rtol=0, atol=5e-3)

    def test_rejects_bad_input(self):
        with self.assertRaises(ValueError):
            self.mod.params_from_range(np.array([0.0]), np.array([1.0, 2.0]))
        with self.assertRaises(ValueError):
            self.mod.params_from_range(np.array([np.nan]), np.array([1.0]))
        with self.assertRaises(ValueError):
            self.mod.layer_norm_scale_params(np.zeros((0, 4), dtype=np.float32))


if __name__ == "__main__":
    unittest.main()
