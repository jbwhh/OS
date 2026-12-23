"""把 post-LayerNorm 通道尺度重参数化折叠进后续 Linear 的 ONNX。

方法来自 I&S-ViT / RepQ-ViT 的 post-LayerNorm scale reparameterization：
给每个 LayerNorm 输出通道估计 8-bit 量化尺度 (delta_c, zero_point_c)，取统一的
layer-wise 尺度 (target_delta, target_zero_point)，把通道差异通过等价仿射变换吸收
到 LayerNorm 的 affine 参数与后续 Linear/MHA 投影的权重、偏置（以及位置编码
Add 常量）中：

    r = delta_c / target_delta
    b = (-zero_point_c * delta_c) / r - target_min
    LN.weight' = LN.weight / r
    LN.bias'   = LN.bias / r - b
    W' = W * r            (输入通道维)
    bias' = bias + W' @ b
    pos' = pos / r        (LayerNorm 输出若先与位置编码相加再进投影)

变换在 fp32 下严格等价（仅浮点舍入），不改变模型结构、不需重训。
之后 per-tensor 激活量化与原先的 per-channel 量化具有相同量化网格。

支持范围（--scope）：
  all    全部 LayerNormalization（含注意力 q/k/v、交叉注意力与 MLP 投影）
  final  仅 decoder.norm -> action_head（离线探针用）

用法:
  python3 tools/reparam_layernorm.py \
      --onnx build/act_4d.onnx --out build/act_4d_lnreparam.onnx \
      --report build/reports/ln_reparam.json
默认用与 build/rknn/calib 相同的 128 帧（stride=5）和固定 state=0,0 估计通道范围。
"""

import argparse
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))


def params_from_range(x_min: np.ndarray, x_max: np.ndarray) -> dict:
    """由逐通道 [C] 范围估计 8-bit 量化参数并返回重参数化仿射量。"""
    x_min = np.asarray(x_min, dtype=np.float32)
    x_max = np.asarray(x_max, dtype=np.float32)
    if x_min.shape != x_max.shape or x_min.ndim != 1:
        raise ValueError(f"通道范围形状不合法: min={x_min.shape} max={x_max.shape}")
    if not (np.all(np.isfinite(x_min)) and np.all(np.isfinite(x_max))):
        raise ValueError("通道范围含 NaN/Inf")
    delta = (x_max - x_min) / 255.0
    # 常量通道给一个非零尺度，避免除零；后续 r/b 仍为有限值
    delta = np.where(delta > 1e-8, delta, 1e-8).astype(np.float32)
    zero_point = np.round(-x_min / delta).astype(np.float32)

    target_delta = float(delta.mean())
    # RKNN 非对称激活量化的 zero_point 为整数；取整后重参数化与 per-channel
    # 量化网格严格一致（否则 q=round(x/delta)+zp 会因 zp 小数产生半格偏移）。
    target_zero_point = int(round(float(zero_point.mean())))
    target_min = -target_zero_point * target_delta
    if not np.isfinite(target_delta) or target_delta <= 0:
        raise ValueError(f"非法 target_delta={target_delta}")

    r = (delta / target_delta).astype(np.float32)
    b = ((-zero_point * delta) / r - target_min).astype(np.float32)
    if not (np.all(np.isfinite(r)) and np.all(np.isfinite(b)) and np.all(r > 0)):
        raise ValueError("重参数化参数含 NaN/Inf 或非正尺度")

    return {
        "r": r,
        "b": b,
        "delta": delta,
        "zero_point": zero_point,
        "target_delta": target_delta,
        "target_zero_point": target_zero_point,
        "target_min": float(target_min),
        "x_min": x_min,
        "x_max": x_max,
    }


def layer_norm_scale_params(activations: np.ndarray) -> dict:
    """从 [-1, H] 激活估计 per-channel 8-bit 量化参数并返回重参数化仿射量。"""
    act = np.asarray(activations, dtype=np.float32)
    if act.ndim < 2:
        raise ValueError(f"激活至少应为二维 [N, C]，实际 shape={act.shape}")
    act = act.reshape(-1, act.shape[-1])
    if act.shape[0] == 0 or not np.all(np.isfinite(act)):
        raise ValueError("校准激活为空或含 NaN/Inf")
    return params_from_range(act.min(axis=0), act.max(axis=0))


def _module_name_from_scale(scale_name: str) -> str:
    name = scale_name
    if name.startswith("model."):
        name = name[len("model."):]
    if not name.endswith(".weight"):
        raise RuntimeError(f"无法从 initializer 名推导 LayerNorm 模块名: {scale_name}")
    return name[:-len(".weight")]


def _initializer_by_name(graph, name: str):
    from onnx import numpy_helper

    for init in graph.initializer:
        if init.name == name:
            return init
    raise RuntimeError(f"找不到 initializer: {name}")


def _set_initializer(graph, name: str, array: np.ndarray) -> None:
    from onnx import numpy_helper

    new_init = numpy_helper.from_array(np.asarray(array, dtype=np.float32), name)
    for idx, init in enumerate(graph.initializer):
        if init.name == name:
            graph.initializer[idx].CopyFrom(new_init)
            return
    raise RuntimeError(f"找不到要更新的 initializer: {name}")


def _materialize_constant(model, name: str, feeds_list):
    """取 initializer/Constant 的数值；非常量图节点用 ORT 求值并验证与样本无关。"""
    import onnx
    from onnx import helper, numpy_helper

    graph = model.graph
    try:
        init = _initializer_by_name(graph, name)
        return numpy_helper.to_array(init).astype(np.float32)
    except RuntimeError:
        pass
    for node in graph.node:
        if node.op_type == "Constant" and name in node.output:
            return numpy_helper.to_array(node.attribute[0].t).astype(np.float32)

    import onnxruntime as ort

    tmp = onnx.ModelProto()
    tmp.CopyFrom(model)
    tmp.graph.output.append(
        helper.make_tensor_value_info(name, onnx.TensorProto.FLOAT, None))
    sess = ort.InferenceSession(tmp.SerializeToString(),
                                providers=["CPUExecutionProvider"])
    vals = [np.asarray(sess.run([name], feeds)[0], dtype=np.float32)
            for feeds in feeds_list]
    if len(vals) > 1 and any(not np.array_equal(vals[0], v) for v in vals[1:]):
        raise RuntimeError(f"{name} 依赖输入数据，不能按常量缩放位置编码")
    return vals[0]


def _find_ln_targets(graph, scope: str,
                     ln_node_pattern: str = "decoder/norm/LayerNormalization") -> dict:
    """返回 {ln_node_name: {module, scale, bias, projections, pos_adds}}。"""
    inits = {init.name for init in graph.initializer}
    consumers = {}
    for node in graph.node:
        for inp in node.input:
            if inp:
                consumers.setdefault(inp, []).append(node)

    ln_nodes = [n for n in graph.node if n.op_type == "LayerNormalization"]
    if scope == "final":
        ln_nodes = [n for n in ln_nodes
                    if ln_node_pattern in (n.name or "")]
    if not ln_nodes:
        raise RuntimeError(f"scope={scope} 未找到 LayerNormalization 节点")

    targets = {}
    for ln in ln_nodes:
        if len(ln.input) < 3:
            raise RuntimeError(f"{ln.name} 缺少 scale/bias 输入: {list(ln.input)}")
        scale_name, bias_name = ln.input[1], ln.input[2]
        if scale_name not in inits or bias_name not in inits:
            raise RuntimeError(f"{ln.name} 的 scale/bias 不是 initializer")
        module = _module_name_from_scale(scale_name)
        projections = []
        pos_adds = []
        seen_nodes = set()

        def walk(tensor: str):
            for node in consumers.get(tensor, []):
                if id(node) in seen_nodes:
                    continue
                seen_nodes.add(id(node))
                if node.op_type == "Transpose":
                    walk(node.output[0])
                elif node.op_type == "Add":
                    others = [i for i in node.input if i != tensor]
                    if len(others) != 1:
                        raise RuntimeError(f"无法确定 {node.name} 的位置编码输入: {list(node.input)}")
                    pos_adds.append((node, others[0]))
                    walk(node.output[0])
                elif node.op_type in ("MatMul", "Gemm"):
                    if len(node.input) < 2 or node.input[1] not in inits:
                        raise RuntimeError(f"{node.name} 不是权重为 initializer 的 Linear")
                    projections.append(node)
                else:
                    raise RuntimeError(
                        f"LayerNorm {ln.name} 出现未支持的消费者: "
                        f"{node.op_type} {node.name} {list(node.input)}")

        walk(ln.output[0])
        if not projections:
            raise RuntimeError(f"{ln.name} 未找到后续 Linear 投影")
        targets[ln.name] = {
            "node": ln, "module": module,
            "scale_name": scale_name, "bias_name": bias_name,
            "projections": projections, "pos_adds": pos_adds,
        }
    return targets


def _projection_bias_name(graph, linear_node) -> str:
    if linear_node.op_type == "Gemm" and len(linear_node.input) >= 3:
        return linear_node.input[2]
    consumers = [n for n in graph.node
                 if n.op_type == "Add" and linear_node.output[0] in n.input]
    if len(consumers) != 1:
        raise RuntimeError(
            f"{linear_node.name} 期望恰好 1 个 bias Add，实际 {len(consumers)}")
    other = [i for i in consumers[0].input if i != linear_node.output[0]]
    if len(other) != 1:
        raise RuntimeError(f"{consumers[0].name} 无法确定 bias 输入")
    return other[0]


def _collect_calib_ranges(args, stats):
    import torch

    from common import (frame_path, load_checkpoint, normalize_state,
                        process_image, resolve_frames_dir)

    model, _ = load_checkpoint(args.checkpoint)
    frames_dir = resolve_frames_dir(args.frames_dir)
    names = sorted(p.name for p in frames_dir.glob("frame_*.jpg"))
    if not names:
        raise RuntimeError(f"帧目录没有 frame_*.jpg: {frames_dir}")
    picked = names[:: args.calib_stride][: args.calib_count]
    if not picked:
        raise RuntimeError("校准帧抽样为空")

    # 仅对全模型 scope 需要的 LayerNorm 注册 hook；final 模式只挂 decoder.norm
    ranges = {}
    handles = []
    if args.scope == "final":
        modules = [("decoder.norm", model.decoder.norm)]
    else:
        modules = []
        for name, module in model.named_modules():
            if isinstance(module, torch.nn.LayerNorm):
                modules.append((name, module))
    if not modules:
        raise RuntimeError("没有可挂 hook 的 LayerNorm 模块")

    def make_hook(key):
        def hook(_module, _inputs, output):
            y = output.detach().to(torch.float32).reshape(-1, output.shape[-1])
            cur_min = y.min(dim=0).values.cpu().numpy()
            cur_max = y.max(dim=0).values.cpu().numpy()
            if key not in ranges:
                ranges[key] = {"min": cur_min, "max": cur_max, "rows": int(y.shape[0])}
            else:
                ranges[key]["min"] = np.minimum(ranges[key]["min"], cur_min)
                ranges[key]["max"] = np.maximum(ranges[key]["max"], cur_max)
                ranges[key]["rows"] += int(y.shape[0])
        return hook

    for name, module in modules:
        handles.append(module.register_forward_hook(make_hook(name)))
    try:
        state = normalize_state(args.state, stats)
        with torch.no_grad():
            batch_size = max(1, args.calib_batch)
            for start in range(0, len(picked), batch_size):
                batch_names = picked[start:start + batch_size]
                imgs = [process_image(frame_path(n, frames_dir)).squeeze(0).squeeze(0)
                        for n in batch_names]
                batch = torch.stack(imgs).unsqueeze(1)  # [B,1,3,224,224]
                model(batch, state.expand(batch.shape[0], -1),
                      action_target=None, infer_cvae=False)
    finally:
        for handle in handles:
            handle.remove()
    return ranges, picked, frames_dir


def transform_onnx(src: Path, dst: Path, scope: str, params_by_module: dict,
                   ln_node_pattern: str = "decoder/norm/LayerNormalization",
                   feeds_list=None) -> dict:
    import onnx
    from onnx import numpy_helper

    model = onnx.load(str(src), load_external_data=True)
    graph = model.graph
    targets = _find_ln_targets(graph, scope, ln_node_pattern)
    if feeds_list is None:
        feeds_list = []

    const_cache = {}

    def materialize(name):
        if name not in const_cache:
            const_cache[name] = _materialize_constant(model, name, feeds_list)
        return const_cache[name]

    scaled_pos_counter = 0
    used_weights = set()
    used_biases = set()
    graph_info = []
    for ln_name, target in targets.items():
        module = target["module"]
        if module not in params_by_module:
            raise RuntimeError(f"缺少 LayerNorm {module} 的校准统计")
        params = params_by_module[module]
        r, b = params["r"], params["b"]
        hidden = r.shape[0]

        scale = numpy_helper.to_array(
            _initializer_by_name(graph, target["scale_name"])).astype(np.float32)
        bias = numpy_helper.to_array(
            _initializer_by_name(graph, target["bias_name"])).astype(np.float32)
        if scale.shape != (hidden,) or bias.shape != (hidden,):
            raise RuntimeError(f"{module} LN 参数形状不符: {scale.shape}/{bias.shape}")
        _set_initializer(graph, target["scale_name"], (scale / r).astype(np.float32))
        _set_initializer(graph, target["bias_name"], (bias / r - b).astype(np.float32))

        proj_info = []
        for linear_node in target["projections"]:
            weight_name = linear_node.input[1]
            bias_name = _projection_bias_name(graph, linear_node)
            if weight_name in used_weights or bias_name in used_biases:
                raise RuntimeError(f"投影权重/偏置被多个 LayerNorm 共享: {weight_name}")
            used_weights.add(weight_name)
            used_biases.add(bias_name)
            weight = numpy_helper.to_array(
                _initializer_by_name(graph, weight_name)).astype(np.float32)
            out_bias = numpy_helper.to_array(
                _initializer_by_name(graph, bias_name)).astype(np.float32)
            if weight.ndim != 2 or weight.shape[0] != hidden:
                raise RuntimeError(
                    f"{module} -> {linear_node.name} 权重形状不符: {weight.shape}")
            if out_bias.shape != (weight.shape[1],):
                raise RuntimeError(
                    f"{module} -> {linear_node.name} 偏置形状不符: {out_bias.shape}")
            new_weight = (weight * r[:, None]).astype(np.float32)
            new_bias = (out_bias + b @ new_weight).astype(np.float32)
            _set_initializer(graph, weight_name, new_weight)
            _set_initializer(graph, bias_name, new_bias)
            proj_info.append({"node": linear_node.name,
                              "weight": weight_name, "bias": bias_name,
                              "out_features": int(weight.shape[1])})

        pos_info = []
        for add_node, pos_name in target["pos_adds"]:
            pos_val = materialize(pos_name)
            if pos_val.shape[-1] != hidden:
                raise RuntimeError(
                    f"{add_node.name} 位置编码末维 {pos_val.shape[-1]} != {hidden}")
            scaled = (pos_val / r).astype(np.float32)
            scaled_pos_counter += 1
            new_name = f"lnreparam_pos_{scaled_pos_counter}"
            base = new_name
            n = 0
            while any(i.name == new_name for i in graph.initializer):
                n += 1
                new_name = f"{base}_{n}"
            graph.initializer.append(numpy_helper.from_array(scaled, new_name))
            # 仅替换位置编码输入，保留 LayerNorm 分支的输入位置
            for idx, inp in enumerate(add_node.input):
                if inp == pos_name:
                    add_node.input[idx] = new_name
            pos_info.append({"node": add_node.name, "old": pos_name,
                             "new": new_name, "shape": list(scaled.shape)})

        graph_info.append({
            "ln_node": ln_name, "module": module,
            "ln_scale": target["scale_name"], "ln_bias": target["bias_name"],
            "projections": proj_info, "pos_adds": pos_info,
            "quant_params": {
                "target_delta": params["target_delta"],
                "target_zero_point": params["target_zero_point"],
                "target_min": params["target_min"],
                "delta_min": float(params["delta"].min()),
                "delta_max": float(params["delta"].max()),
                "r_min": float(r.min()), "r_max": float(r.max()),
                "b_min": float(b.min()), "b_max": float(b.max()),
            },
        })

    if not graph_info:
        raise RuntimeError("没有任何 LayerNorm 被重参数化")
    onnx.checker.check_model(model)
    dst.parent.mkdir(parents=True, exist_ok=True)
    tmp = dst.with_name(dst.name + ".part")
    onnx.save_model(model, str(tmp))
    tmp.replace(dst)
    return {"scope": scope, "layers": graph_info,
            "n_layers": len(graph_info),
            "n_projections": sum(len(x["projections"]) for x in graph_info),
            "n_pos_adds": sum(len(x["pos_adds"]) for x in graph_info)}


def _run_ort(onnx_path: Path, stats, frames_dir: Path, frames, state_raw):
    import onnxruntime as ort

    from common import frame_path, normalize_state, process_image

    sess = ort.InferenceSession(str(onnx_path), providers=["CPUExecutionProvider"])
    state = normalize_state(state_raw, stats).numpy().astype(np.float32).reshape(1, 2)
    outputs = []
    for name in frames:
        image = process_image(frame_path(name, frames_dir)).squeeze(1).numpy().astype(np.float32)
        out = sess.run(["action"], {"image": image, "state": state})[0]
        outputs.append(np.asarray(out, dtype=np.float32).reshape(-1))
    return outputs


def verify_equivalence(src: Path, dst: Path, stats, frames_dir: Path,
                       frames, state_raw) -> dict:
    orig = _run_ort(src, stats, frames_dir, frames, state_raw)
    new = _run_ort(dst, stats, frames_dir, frames, state_raw)
    per_frame = {}
    for name, a, b in zip(frames, orig, new):
        per_frame[name] = float(np.max(np.abs(a - b)))
    return {"frames": per_frame, "max_abs_diff": max(per_frame.values())}


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--onnx", default="build/act_4d.onnx")
    ap.add_argument("--out", default="build/act_4d_lnreparam.onnx")
    ap.add_argument("--checkpoint", default="official_assets/train/model.pt")
    ap.add_argument("--frames-dir", default="")
    ap.add_argument("--scope", choices=("all", "final"), default="all",
                    help="all=所有 LayerNorm；final=仅 decoder.norm -> action_head")
    ap.add_argument("--calib-stride", type=int, default=5)
    ap.add_argument("--calib-count", type=int, default=128)
    ap.add_argument("--calib-batch", type=int, default=16)
    ap.add_argument("--state", type=float, nargs=2, default=[0.0, 0.0],
                    metavar=("L", "R"), help="固定机器人原始 state，默认 0,0")
    ap.add_argument("--ln-node", default="decoder/norm/LayerNormalization")
    ap.add_argument("--report", default="build/reports/ln_reparam.json")
    ap.add_argument("--verify-all", action="store_true",
                    help="额外对全部帧比较改写前后 ONNX 输出（较慢）")
    ap.add_argument("--max-diff", type=float, default=1e-4)
    args = ap.parse_args(argv)
    if args.calib_stride <= 0 or args.calib_count <= 0:
        ap.error("--calib-stride/--calib-count 必须 > 0")

    from common import (GOLDEN, frame_path, load_stats, normalize_state,
                        process_image, resolve_frames_dir)

    stats = load_stats()
    ranges, calib_frames, frames_dir = _collect_calib_ranges(args, stats)
    params_by_module = {
        key: params_from_range(val["min"], val["max"])
        for key, val in ranges.items()
    }

    # 生成用于物化非常量位置编码的样本 feeds（固定输入形状，与图像内容无关）
    feeds_list = []
    for name in GOLDEN:
        img = process_image(frame_path(name, frames_dir)).squeeze(1).numpy().astype(np.float32)
        st = normalize_state(args.state, stats).numpy().astype(np.float32).reshape(1, 2)
        feeds_list.append({"image": img, "state": st})
    info = transform_onnx(Path(args.onnx), Path(args.out), args.scope,
                          params_by_module, args.ln_node, feeds_list)

    golden = list(GOLDEN)
    verify_frames = sorted(
        {p.name for p in frames_dir.glob("frame_*.jpg")}) if args.verify_all else golden
    verify = verify_equivalence(
        Path(args.onnx), Path(args.out), stats, frames_dir, verify_frames, args.state)

    report = {
        "method": "I&S-ViT/RepQ-ViT post-LayerNorm scale reparameterization",
        "input_onnx": str(args.onnx),
        "output_onnx": str(args.out),
        "scope": args.scope,
        "calib": {
            "count": len(calib_frames),
            "stride": args.calib_stride,
            "frames": calib_frames,
            "state_raw": list(args.state),
        },
        "graph": info,
        "verify": verify,
        "status": "ok" if verify["max_abs_diff"] < args.max_diff else "failed",
    }
    rep = Path(args.report)
    rep.parent.mkdir(parents=True, exist_ok=True)
    rep.write_text(json.dumps(report, indent=2, ensure_ascii=False))
    print(json.dumps(report, indent=2, ensure_ascii=False))
    return 0 if report["status"] == "ok" else 1


if __name__ == "__main__":
    raise SystemExit(main())
