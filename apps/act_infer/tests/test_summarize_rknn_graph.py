#!/usr/bin/env python3
"""summarize_rknn_graph.py 日志解析与量化边界检查（不依赖 SDK）。"""
import importlib.util
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
TOOL = ROOT / "tools" / "summarize_rknn_graph.py"
SAMPLE = r'''
W hybrid_quantization_step2: The default input dtype of 'image' is changed from 'float32' to 'float16' in rknn model for performance!
W hybrid_quantization_step2: The default output dtype of 'action' is changed from 'float32' to 'float16' in rknn model for performance!
I RKNN: [12:00:00.000] Meet hybrid type, dtype: float16, tensor: /encoder/x
D RKNN: [12:00:00.000] 1 ConvRelu INT8 NPU (1,256,14,14),(512,256,3,3) 12 Conv:/vision_encoder/backbone/backbone.6/backbone.6.1/conv1/Conv
D RKNN: [12:00:00.000] 2 Conv FLOAT16 NPU (1,256,14,14),(512,256,3,3) 12 Conv:/vision_encoder/encoder_img_feat_input_proj/Conv
D RKNN: [12:00:00.000] 3 exDataConvert INT8 NPU (1,256,14,14) 0 exDataConvert:/vision_encoder/backbone/backbone.6/backbone.6.1/relu_1/Relu_output_0__cvt_int8_float16
D RKNN: [12:00:00.000] 4 Reshape FLOAT16 CPU (1,8,1,3) 0 Reshape:action-rs
D RKNN: [12:00:00.000] 5 OutputOperator FLOAT16 CPU (1,8,3) 0 OutputOperator:action
D RKNN: [12:00:00.000] Feature Tensor Information Table
D RKNN: [12:00:00.000] 99 Conv image INT8 NC1HWC2 (1,3,224,224)
'''


def load_module():
    spec = importlib.util.spec_from_file_location("summarize_rknn_graph_mod", TOOL)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


class SummarizeRknnGraphTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.mod = load_module()

    def test_summary_counts_and_boundaries(self):
        r = self.mod.summarize_log(SAMPLE)
        self.assertEqual(r["io_dtype_changes"]["input:image"]["to"], "float16")
        self.assertEqual(r["io_dtype_changes"]["output:action"]["to"], "float16")
        self.assertEqual(r["compiled_dtype_counts"], {"INT8": 2, "FLOAT16": 3})
        self.assertEqual(r["compiled_target_counts"], {"NPU": 3, "CPU": 2})
        self.assertEqual(len(r["int8_ops"]), 2)
        self.assertEqual(r["int8_ops"][0]["name"],
                         "Conv:/vision_encoder/backbone/backbone.6/backbone.6.1/conv1/Conv")
        self.assertEqual(len(r["boundary_converts"]), 1)
        self.assertIn("float16", r["hybrid_override_dtypes"])
        self.assertNotIn("invalid", str(r))


if __name__ == "__main__":
    unittest.main()
