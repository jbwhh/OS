#!/usr/bin/env python3
"""eval_rknn_mixed.py 基础数学/口径测试（不依赖 RKNNLite/NPU）。"""
import importlib.util
import unittest
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[3]
TOOL = ROOT / "tools" / "eval_rknn_mixed.py"
STATS = {
    "state_q01": [-0.079, 0.0],
    "state_q99": [0.2, 0.2],
    "action_q01": [-0.1, 0.0, 0.0],
    "action_q99": [0.2, 0.2, 0.0],
}


def load_module():
    spec = importlib.util.spec_from_file_location("eval_rknn_mixed_mod", TOOL)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


class EvalRknnMixedTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.mod = load_module()

    def test_direction_rule_and_straight_deadzone(self):
        self.assertEqual(self.mod.direction_of(-0.1, 0.0), "left")
        self.assertEqual(self.mod.direction_of(0.1, 0.0), "right")
        self.assertEqual(self.mod.direction_of(0.0, 0.0), "straight")
        self.assertEqual(self.mod.direction_of(5e-7, 0.0), "straight")
        self.assertEqual(self.mod.direction_of(2e-6, 0.0), "right")

    def test_direction_of_non_finite_returns_unknown(self):
        # 模型输出 NaN/Inf 时不得静默判成 "left"（abs(NaN)<eps 与 NaN>right
        # 同为假），必须显式返回 "unknown" 并由统计按方向不一致计入。
        self.assertEqual(self.mod.direction_of(float("nan"), 0.0), "unknown")
        self.assertEqual(self.mod.direction_of(0.0, float("inf")), "unknown")
        self.assertEqual(self.mod.direction_of(float("nan"), float("nan")),
                         "unknown")

    def test_normalize_state_and_denormalize_action(self):
        st = self.mod.normalize_state([0.0, 0.0], STATS)
        q01 = np.asarray(STATS["state_q01"], dtype=np.float32)
        q99 = np.asarray(STATS["state_q99"], dtype=np.float32)
        expected = 2.0 * (np.zeros(2, dtype=np.float32) - q01) / (q99 - q01) - 1.0
        np.testing.assert_allclose(st.reshape(-1), expected, rtol=1e-6, atol=1e-6)
        self.assertEqual(st.shape, (1, 2))

        action = np.array([[[-1.0, 1.0, -1.0]]], dtype=np.float32)
        den = self.mod.denormalize_action(action, STATS)
        self.assertAlmostEqual(float(den[0, 0, 0]), -0.1, places=6)
        self.assertAlmostEqual(float(den[0, 0, 1]), 0.2, places=6)
        # 零宽度维度使用 1e-8 防除零，结果有限
        self.assertTrue(np.isfinite(den[0, 0, 2]))

    def test_subset_metrics_counts_critical_and_noncritical(self):
        # 4 frames: 第 1 帧临界翻转，第 2 帧非临界翻转，其余方向一致
        ref_first = np.array([[0.001, 0.0, 0.0], [0.0001, 0.0, 0.0],
                              [0.002, 0.0, 0.0], [0.001, 0.0, 0.0]],
                             dtype=np.float32)
        cand_first = np.array([[0.001, 0.0, 0.0], [0.0, 0.0001, 0.0],
                               [0.0, 0.002, 0.0], [0.001, 0.0, 0.0]],
                              dtype=np.float32)
        ref_den = np.zeros((4, 8, 3), dtype=np.float32)
        cand_den = ref_den.copy()
        ref_den[:, 0, 0] = ref_first[:, 0]
        ref_den[:, 0, 1] = ref_first[:, 1]
        cand_den[:, 0, 0] = cand_first[:, 0]
        cand_den[:, 0, 1] = cand_first[:, 1]
        cand_norm = np.zeros_like(cand_den)
        ref_norm = np.zeros_like(cand_den)
        cand_norm[:, 0, 0] = 0.1
        ref_norm[:, 0, 0] = 0.05
        m = self.mod._subset_metrics(list(range(4)), cand_norm, cand_den,
                                     ref_norm, ref_den, STATS,
                                     ref_first, cand_first)
        self.assertEqual(m["frames"], 4)
        self.assertEqual(m["critical_frames"], 1)
        self.assertEqual(m["noncritical_frames"], 3)
        self.assertEqual(m["critical_errors"], 1)
        self.assertEqual(m["noncritical_errors"], 1)
        self.assertEqual(m["direction_errors"], 2)
        expected_den_mae = float(np.abs(cand_den - ref_den).mean())
        self.assertAlmostEqual(m["action_denormalized"]["mae"], expected_den_mae,
                               places=7)
        self.assertAlmostEqual(m["action_normalized"]["mae"], 0.05 * 4 / (4 * 8 * 3),
                               places=6)
        self.assertAlmostEqual(m["cosine_similarity"]["mean"], 1.0, places=6)


if __name__ == "__main__":
    unittest.main()
