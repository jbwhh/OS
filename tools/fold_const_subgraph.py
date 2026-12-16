"""把 ONNX 中完全由常量驱动的子图折叠成常量（TPU-MLIR 前置处理）。

典型场景：ACT 的 `encoder_cam_feat_pos_embed` 用 CumSum/Slice/Sin/Cos 生成
固定的位置编码表。TPU-MLIR 不支持 `Sin`/`Cos`，而这段子图与输入无关、
每次推理结果相同，因此可以整段求值后替换为常量。

做法：
1. 从「所有输入都是 initializer / Constant」的节点出发，求传递闭包得到
   一个纯常量驱动的节点集合；
2. 把该子图的输出张量用 onnxruntime 求值；
3. 用 Constant 节点替换整个子图，并清理不再被引用的 initializer。

用法:
    python tools/fold_const_subgraph.py --onnx in.onnx --out out.onnx \
        --match encoder_cam_feat_pos_embed
"""
import argparse
import os
from pathlib import Path

import numpy as np
import onnx
from onnx import helper, numpy_helper


# 非确定算子：无输入但输出不可预测，不应被当作"常量驱动"（M8）
NON_DETERMINISTIC = {"RandomNormal", "RandomUniform", "RandomNormalLike",
                     "RandomUniformLike", "Dropout"}


def const_names(graph) -> set:
    names = {i.name for i in graph.initializer}
    names |= {n.output[0] for n in graph.node if n.op_type == "Constant"}
    return names


def constant_closure(graph, match: str):
    """返回（属于纯常量驱动子图且名字含 match 的节点集合，以及该子图输出）。"""
    produced_by = {o: n for n in graph.node for o in n.output}
    consts = const_names(graph)

    # 所有输入均为常量（或常量驱动子图产出）的节点
    driven = set(consts)
    changed = True
    while changed:
        changed = False
        for node in graph.node:
            if node.op_type == "Constant":
                continue
            if node.op_type in NON_DETERMINISTIC:
                continue  # 非确定算子不纳入常量驱动闭包（M8）
            if all(i in driven for i in node.input if i):
                if any(o not in driven for o in node.output):
                    driven.update(node.output)
                    changed = True

    sub = [n for n in graph.node
           if n.op_type != "Constant"
           and n.op_type not in NON_DETERMINISTIC
           and match in (n.name or "") + "".join(n.output)
           and all(i in const_names(graph) or i in driven for i in n.input if i)]
    # 只保留真正全部输入可用的
    sub = [n for n in sub if all(i in driven for i in n.input if i)]
    if not sub:
        return [], []

    sub_out = {o for n in sub for o in n.output}
    sub_ids = {id(n) for n in sub}
    # 只取「被子图之外的节点消费」的输出；子图内部的中间张量不需要求值
    escaping = set()
    for n in graph.node:
        if id(n) in sub_ids:
            continue
        for i in n.input:
            if i in sub_out:
                escaping.add(i)
    # 以及图本身的输出（若落在子图内）
    escaping |= set(graph.output[i].name for i in range(len(graph.output))
                    if graph.output[i].name in sub_out)
    return sub, sorted(escaping)


def evaluate_subgraph(graph, nodes, tails):
    """构造只含该子图的临时模型，用 onnxruntime 求值 tails。

    输出 dtype 从已知的 initializer / Constant 中推断；推断不出时逐类型尝试。
    """
    import onnxruntime as ort

    sub_names = {o for n in nodes for o in n.output}
    needed_inputs = {i for n in nodes for i in n.input if i and i not in sub_names}
    inits = [i for i in graph.initializer if i.name in needed_inputs]
    const_nodes = [n for n in graph.node
                   if n.op_type == "Constant" and n.output[0] in needed_inputs]

    def guess(dtype):
        outs = [helper.make_tensor_value_info(t, dtype, None) for t in tails]
        tmp = helper.make_model(
            helper.make_graph(nodes=list(const_nodes) + list(nodes),
                              name="sub", inputs=[], outputs=outs,
                              initializer=inits),
            opset_imports=[helper.make_opsetid("", 17)],
            ir_version=8,
        )
        sess = ort.InferenceSession(tmp.SerializeToString(),
                                    providers=["CPUExecutionProvider"])
        return {t: sess.run([t], {})[0] for t in tails}

    for dtype in (onnx.TensorProto.FLOAT, onnx.TensorProto.DOUBLE,
                  onnx.TensorProto.FLOAT16):
        try:
            return guess(dtype)
        except Exception as e:  # noqa: BLE001
            last = e
    raise RuntimeError(f"子图求值失败: {last}")


def fold(src: Path, dst: Path, match: str) -> dict:
    model = onnx.load(str(src), load_external_data=True)
    graph = model.graph
    nodes, tails = constant_closure(graph, match)
    if not nodes:
        return {"status": "no_match", "match": match}

    values = evaluate_subgraph(graph, nodes, tails)

    # 用 Constant 替换：Constant 必须排在最前面，否则拓扑校验失败
    sub_ids = {id(n) for n in nodes}
    folded_nodes = [helper.make_node(
        "Constant", [], [t],
        name=f"folded_{t.split('/')[-1]}",
        value=numpy_helper.from_array(np.asarray(arr)))
        for t, arr in values.items()]
    # 只删除不再被存活节点引用的 Constant，避免误删共享生产者（M9）
    remaining = [n for n in graph.node if id(n) not in sub_ids]
    live_inputs = {i for n in remaining for i in n.input}
    new_nodes = folded_nodes + [
        n for n in remaining
        if n.op_type != "Constant" or n.output[0] in live_inputs]

    # 移除悬空 initializer
    live = {i for n in new_nodes for i in n.input}
    kept_init = [i for i in graph.initializer if i.name in live]

    del graph.node[:]
    graph.node.extend(new_nodes)
    del graph.initializer[:]
    graph.initializer.extend(kept_init)

    # 先内存校验，再写临时文件并原子替换，避免失败时留下损坏输出（M9）
    onnx.checker.check_model(model)
    dst.parent.mkdir(parents=True, exist_ok=True)
    tmp = dst.with_name(dst.name + ".part")
    onnx.save(model, str(tmp))
    os.replace(tmp, dst)

    ops = sorted({n.op_type for n in graph.node})
    return {
        "status": "ok",
        "match": match,
        "folded_nodes": len(nodes),
        "folded_outputs": tails,
        "folded_shapes": {t: list(np.asarray(v).shape) for t, v in values.items()},
        "out": str(dst),
        "size": dst.stat().st_size,
        "ops": ops,
        "unsupported_left": [o for o in ops if o in ("Sin", "Cos", "Erf", "RandomNormal")],
    }


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--onnx", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--match", default="encoder_cam_feat_pos_embed",
                    help="要折叠的子图名字前缀")
    args = ap.parse_args()
    import json
    rep = fold(Path(args.onnx), Path(args.out), args.match)
    print(json.dumps(rep, indent=2, ensure_ascii=False))
    return 0 if rep.get("unsupported_left") == [] else 1


if __name__ == "__main__":
    raise SystemExit(main())
