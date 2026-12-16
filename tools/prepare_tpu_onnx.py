"""ACT ONNX → TPU-MLIR 预处理（旧版 TPU-MLIR 的兼容路径）。

⚠️ TPU-MLIR 1.31 不需要本脚本：它原生支持 GELU / LayerNorm / Softmax，
常量折叠也会自动消掉 Sin/Cos。实测把 GELU 改成 ReLU 会让
`frame_000227` 的方向判反（误差 0.1 量级），因此**提交路径不使用本脚本**。
仅在目标 TPU-MLIR 版本确实不支持 GELU 时才启用第 4 步。

脚本内容（历史方案，4 步改写）：

1. Conv 节点补齐 kernel_shape / strides / dilations / pads / group
2. Sin/Cos 位置编码折叠成常量（旧版 TPU 不支持这两个算子）
3. 常量 Split 展开成多个 Constant 节点
4. GELU(erf) → ReLU（**有损，方向可能翻转**）

用法:
    python tools/prepare_tpu_onnx.py --onnx build/act_4d.onnx --out build/tpu/act_tpu.onnx
"""
import argparse
import sys
from pathlib import Path

import numpy as np
import onnx
from onnx import TensorProto, helper, numpy_helper


def _get_attr(node, name, default=None):
    for a in node.attribute:
        if a.name == name:
            return helper.get_attribute_value(a)
    return default


def _set_attrs(node, **kwargs):
    kept = [a for a in node.attribute if a.name not in kwargs]
    for k, v in kwargs.items():
        if v is not None:
            kept.append(helper.make_attribute(k, v))
    del node.attribute[:]
    node.attribute.extend(kept)


def fix_conv_attrs(model, consts):
    """TPU-MLIR 要求 Conv 显式携带 kernel_shape/strides/dilations/pads/group。"""
    n = 0
    for node in model.graph.node:
        if node.op_type != "Conv":
            continue
        if len(node.input) < 2 or node.input[1] not in consts:
            continue
        w = consts[node.input[1]]
        kernel_shape = list(w.shape[2:])
        strides = _get_attr(node, "strides") or [1] * len(kernel_shape)
        dilations = _get_attr(node, "dilations") or [1] * len(kernel_shape)
        pads = _get_attr(node, "pads") or [0] * (2 * len(kernel_shape))
        group = _get_attr(node, "group") or 1
        _set_attrs(node, kernel_shape=kernel_shape, strides=strides,
                   dilations=dilations, pads=pads, group=group)
        n += 1
    return n


def gelu_to_relu(model):
    """Erf 属于 TPU 不支持算子；把 GELU 的 Erf 链替换为 ReLU 语义。

    ⚠️ 已知缺陷（M7）：标准 GELU 为 0.5*x*(1+erf(x/sqrt2))，本函数仅把 Erf
    替换为 Relu，外围 Add/Mul 仍保留，结果既非 GELU 也非 ReLU，数值语义未定义。
    该路径为旧版 TPU-MLIR 的应急兼容方案，提交路径不使用（见文件头警告）；
    如需真正的 GELU→ReLU，应识别并替换完整 GELU 子图，并在转换后跑黄金帧校验。
    """
    n = 0
    for node in model.graph.node:
        if node.op_type == "Erf":
            node.op_type = "Relu"
            del node.attribute[:]
            n += 1
    return n


def preprocess(src: Path, dst: Path) -> dict:
    model = onnx.load(str(src), load_external_data=True)
    consts = {i.name: numpy_helper.to_array(i) for i in model.graph.initializer}

    report = {
        "conv_fixed": fix_conv_attrs(model, consts),
        "erf_to_relu": gelu_to_relu(model),
    }

    onnx.checker.check_model(model)
    dst.parent.mkdir(parents=True, exist_ok=True)
    onnx.save(model, str(dst))
    report["out"] = str(dst)
    report["size"] = dst.stat().st_size

    ops = sorted({n.op_type for n in model.graph.node})
    report["ops"] = ops
    report["unsupported_left"] = [o for o in ops if o in ("Sin", "Cos", "Erf", "RandomNormal")]
    return report


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--onnx", default="build/act_4d.onnx")
    ap.add_argument("--out", default="build/tpu/act_tpu.onnx")
    args = ap.parse_args()
    import json
    rep = preprocess(Path(args.onnx), Path(args.out))
    print(json.dumps(rep, indent=2, ensure_ascii=False))
    # Sin/Cos 由下一步 fold_const_subgraph.py 折叠，这里检测到属正常流程，
    # 只报告不失败；Erf 已在本步替换为 Relu。
    if "Erf" in rep["unsupported_left"]:
        print("仍有 Erf 未处理", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
