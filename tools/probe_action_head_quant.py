"""动作头输入激活 8-bit 量化离线探针（I&S-ViT 重参数化前后对比）。

只模拟「decoder.norm 输出 -> action_head 输入」的 8-bit 激活量化，权重与其余
网络保持 FP32；方向以同输入下 FP32 输出的第一步左右轮速为参考。默认用均匀
分布的 16 帧估计范围，其余帧评估（与 I&S-ViT 局部实验口径一致）。

用法:
  python3 tools/probe_action_head_quant.py \
      --out build/reports/action_head_probe.json
"""

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import (denormalize_action, frame_path, load_checkpoint,  # noqa: E402
                    load_stats, normalize_state, process_image,
                    resolve_frames_dir)
from reparam_layernorm import params_from_range  # noqa: E402

CRITICAL_THRESHOLD = 5e-4


def _quant_asym(x, delta, zero_point):
    q = np.clip(np.round(x / delta) + zero_point, 0, 255)
    return (q - zero_point) * delta


def _direction_metrics(fp32_first, quant_first):
    """返回翻转统计；临界帧按 FP32 第一步 |left-right| < 5e-4 划分。"""
    denom = fp32_first[:, 0] - fp32_first[:, 1]
    qdiff = quant_first[:, 0] - quant_first[:, 1]
    ref_dir = np.where(np.abs(denom) < 1e-6, 0, np.sign(denom))
    q_dir = np.where(np.abs(qdiff) < 1e-6, 0, np.sign(qdiff))
    flips = ref_dir != q_dir
    critical = np.abs(denom) < CRITICAL_THRESHOLD
    return {
        "frames": int(len(flips)),
        "flips": int(flips.sum()),
        "critical_frames": int(critical.sum()),
        "critical_flips": int((flips & critical).sum()),
        "noncritical_frames": int((~critical).sum()),
        "noncritical_flips": int((flips & ~critical).sum()),
    }


def _evaluate(fp32_norm, ref_denorm, quant_norm, stats):
    quant_denorm = denormalize_action(
        torch.from_numpy(quant_norm.astype(np.float32)), stats).numpy()
    metrics = _direction_metrics(ref_denorm[:, 0], quant_denorm[:, 0])
    metrics["mae_normalized"] = float(np.mean(np.abs(quant_norm - fp32_norm)))
    metrics["mae_denormalized"] = float(np.mean(np.abs(quant_denorm - ref_denorm)))
    metrics["max_abs_denormalized"] = float(
        np.max(np.abs(quant_denorm - ref_denorm)))
    return metrics


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--checkpoint", default="official_assets/train/model.pt")
    ap.add_argument("--frames-dir", default="")
    ap.add_argument("--calib-count", type=int, default=16)
    ap.add_argument("--batch", type=int, default=16)
    ap.add_argument("--state", type=float, nargs=2, default=[0.0, 0.0],
                    metavar=("L", "R"), help="固定机器人原始 state，默认 0,0")
    ap.add_argument("--out", default="build/reports/action_head_probe.json")
    args = ap.parse_args(argv)
    if args.calib_count < 2:
        ap.error("--calib-count 至少为 2")

    stats = load_stats()
    model, _ = load_checkpoint(args.checkpoint)
    frames_dir = resolve_frames_dir(args.frames_dir)
    names = sorted(p.name for p in frames_dir.glob("frame_*.jpg"))
    if len(names) <= args.calib_count:
        raise RuntimeError(f"帧数 {len(names)} 必须大于校准帧数 {args.calib_count}")
    calib_indices = sorted(set(
        int(round(i)) for i in np.linspace(0, len(names) - 1, args.calib_count)))
    calib_set = set(calib_indices)
    eval_indices = [i for i in range(len(names)) if i not in calib_set]
    if not eval_indices:
        raise RuntimeError("评估帧集合为空")

    captured = {}

    def hook(_module, _inputs, output):
        captured["y"] = output.detach().cpu()

    handle = model.decoder.norm.register_forward_hook(hook)
    state = normalize_state(args.state, stats)
    ys, outs = [], []
    try:
        with torch.no_grad():
            for start in range(0, len(names), args.batch):
                batch_names = names[start:start + args.batch]
                imgs = [process_image(frame_path(n, frames_dir)).squeeze(0).squeeze(0)
                        for n in batch_names]
                batch = torch.stack(imgs).unsqueeze(1)  # [B,1,3,224,224]
                out = model(batch, state.expand(batch.shape[0], -1),
                            action_target=None, infer_cvae=False)["action"]
                ys.append(captured["y"].numpy())
                outs.append(out.numpy())
    finally:
        handle.remove()

    Y = np.concatenate(ys).astype(np.float32)      # [N, 8, 512] post-LN
    A = np.concatenate(outs).astype(np.float32)    # [N, 8, 3] normalized action
    denom = denormalize_action(torch.from_numpy(A), stats).numpy()

    calib_y = Y[calib_indices].reshape(-1, Y.shape[-1])
    eval_y = Y[eval_indices]
    fp32_norm, fp32_denorm = A[eval_indices], denom[eval_indices]

    # 1) 常规 per-tensor 8-bit（校准集全局 min/max）
    gmin, gmax = float(calib_y.min()), float(calib_y.max())
    g_delta = (gmax - gmin) / 255.0
    g_zp = float(np.round(-gmin / g_delta))
    quant_tensor = _quant_asym(eval_y, g_delta, g_zp)
    W = model.action_head.weight.detach().numpy().astype(np.float32)
    bias = model.action_head.bias.detach().numpy().astype(np.float32)
    out_tensor = quant_tensor @ W.T + bias

    # 2) per-channel 量化（作为重参数化的真值参考）
    p = params_from_range(calib_y.min(axis=0), calib_y.max(axis=0))
    r, b = p["r"], p["b"]
    quant_pc = _quant_asym(eval_y, p["delta"], p["zero_point"])
    out_pc = quant_pc @ W.T + bias

    # 3) 重参数化后 layer-wise 量化（权重/LN 等价变换）
    W_new = (W * r[None, :]).astype(np.float32)
    bias_new = (bias + W_new @ b).astype(np.float32)
    y_new = eval_y / r - b
    quant_new = _quant_asym(y_new, p["target_delta"], p["target_zero_point"])
    out_reparam = quant_new @ W_new.T + bias_new
    fp32_diff = float(np.max(np.abs(y_new @ W_new.T + bias_new - eval_y @ W.T - bias)))
    grid_diff = float(np.max(np.abs(out_reparam - out_pc)))

    results = {
        "per_tensor_int8": _evaluate(fp32_norm, fp32_denorm, out_tensor, stats),
        "per_channel_int8": _evaluate(fp32_norm, fp32_denorm, out_pc, stats),
        "reparam_per_tensor_int8": _evaluate(fp32_norm, fp32_denorm, out_reparam, stats),
    }
    report = {
        "method": "action-head post-LayerNorm 8-bit activation quantization probe",
        "frames": {
            "total": len(names),
            "calib": len(calib_indices),
            "eval": len(eval_indices),
            "calib_indices": calib_indices,
            "state_raw": list(args.state),
        },
        "reparam_params": {
            "target_delta": p["target_delta"],
            "target_zero_point": p["target_zero_point"],
            "delta_min": float(p["delta"].min()),
            "delta_max": float(p["delta"].max()),
            "r_min": float(r.min()), "r_max": float(r.max()),
        },
        "reparam_fp32_max_abs_diff": fp32_diff,
        "reparam_quantized_grid_max_abs_diff": grid_diff,
        "metrics": results,
        "status": "ok",
    }
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(report, indent=2, ensure_ascii=False))
    for key, m in results.items():
        print(f"{key:24s} mae_norm={m['mae_normalized']:.6f} "
              f"flip={m['flips']}/{m['frames']} "
              f"critical={m['critical_flips']}/{m['critical_frames']} "
              f"noncritical={m['noncritical_flips']}/{m['noncritical_frames']}")
    print(f"reparam fp32 max_abs_diff={fp32_diff:.2e} "
          f"quant-grid max_abs_diff={grid_diff:.2e}")
    print(f"report -> {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
