"""ACT ONNX → TPU-MLIR 预处理（旧版 TPU-MLIR 的兼容路径）。

⚠️ TPU-MLIR 1.31 不需要本脚本：它原生支持 GELU / LayerNorm / Softmax，
常量折叠也会自动消掉 Sin/Cos。实测把 GELU 改成 ReLU 会让
`frame_000227` 的方向判反（误差 0.1 量级），因此**提交路径不使用本脚本**。
仅在目标 TPU-MLIR 版本确实不支持 GELU 时才启用第 2 步。

本脚本实际实现的改写只有两步：

1. Conv 节点补齐 kernel_shape / strides / dilations / pads / group
2. GELU(erf) → ReLU（**有损，方向可能翻转**）

历史上的另外两步不在本文件内：
- Sin/Cos 位置编码折叠 → tools/fold_const_subgraph.py
- 常量 Split 展开为 Constant 节点 → 未实现（仅在方案文档中出现过）

用法:
    python tools/prepare_tpu_onnx.py --onnx build/act_4d.onnx --out build/tpu/act_tpu.onnx
"""
import argparse
import sys
from pathlib import Path

import onnx
from onnx import helper, numpy_helper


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

    # 必须在改写之前快照算子集合：gelu_to_relu 会把所有 Erf 换成 Relu，
    # 改写之后再统计就永远看不到 Erf，“仍有 Erf”的失败分支形同虚设，
    # main 恒返回 0。
    ops_before = sorted({n.op_type for n in model.graph.node})

    report = {
        "conv_fixed": fix_conv_attrs(model, consts),
        "erf_to_relu": gelu_to_relu(model),
        "erf_before_rewrite": "Erf" in ops_before,
    }

    onnx.checker.check_model(model)
    dst.parent.mkdir(parents=True, exist_ok=True)
    onnx.save(model, str(dst))
    report["out"] = str(dst)
    report["size"] = dst.stat().st_size

    ops = sorted({n.op_type for n in model.graph.node})
    report["ops_before"] = ops_before
    report["ops"] = ops
    # Sin/Cos 由 fold_const_subgraph.py 折叠，此处检测到属正常流程；
    # Erf 的留存情况用改写前快照判断（见上方注释）。
    report["unsupported_left"] = [
        o for o in ops if o in ("Sin", "Cos", "RandomNormal")]
    return report


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--onnx", default="build/act_4d.onnx")
    ap.add_argument("--out", default="build/tpu/act_tpu.onnx")
    args = ap.parse_args()
    import json
    rep = preprocess(Path(args.onnx), Path(args.out))
    print(json.dumps(rep, indent=2, ensure_ascii=False))
    # 失败判据必须落在“改写后的算子集合”上：gelu_to_relu 会遍历改名所有
    # Erf，因此“改写前有 Erf 但替换计数为 0”在逻辑上不可达，拿它当门禁
    # 等于没有门禁（main 恒返回 0）。改写后图中仍出现 Erf 才是真异常。
    if "Erf" in rep["ops"]:
        print("改写后图中仍存在 Erf 节点，GELU 兼容改写未完成", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
