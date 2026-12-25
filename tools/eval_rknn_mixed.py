"""在 RK3588 上用 RKNN-Toolkit-Lite2 评估 .rknn 模型（固定 PIL 输入口径）。

输出逐帧 JSON + 汇总指标：方向错误（全量/临界/非临界/校准/非校准）、
首步 d=left-right 误差、动作归一化/反归一化 MAE 与分通道指标、余弦相似度、
模型精确字节数、基准推理耗时。需在板端安装 RKNN-Toolkit-Lite2 2.5.0：

  PYTHONPATH=/path/to/rknnlite python3 tools/eval_rknn_mixed.py \
      --model model.rknn --out report.json --frames-dir official_assets/...

方向判据与项目一致：abs(d) < 1e-6 判 straight，否则 left/right。
"""

import argparse
import hashlib
import json
import math  # direction_of 的 NaN/Inf 判定
import os
import time
from pathlib import Path

import numpy as np
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
IMAGENET_MEAN = np.array([0.485, 0.456, 0.406], dtype=np.float32)
IMAGENET_STD = np.array([0.229, 0.224, 0.225], dtype=np.float32)
CRITICAL_THRESHOLD = 5e-4
STRAIGHT_THRESHOLD = 1e-6
_BILINEAR = getattr(Image, "Resampling", Image).BILINEAR


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def read_mem_kb() -> dict:
    out = {}
    try:
        for line in Path("/proc/self/status").read_text().splitlines():
            if line.startswith(("VmHWM:", "VmRSS:")):
                key = line.split(":", 1)[0].lower()
                out[key] = int(line.split()[1])
    except OSError:
        pass
    return out


def load_stats(path: Path) -> dict:
    raw = json.loads(Path(path).read_text(encoding="utf-8"))
    return {
        "state_q01": raw["observation.state"]["q01"],
        "state_q99": raw["observation.state"]["q99"],
        "action_q01": raw["action"]["q01"],
        "action_q99": raw["action"]["q99"],
    }


def normalize_state(raw_state, stats) -> np.ndarray:
    s = np.asarray(raw_state, dtype=np.float32)
    q01 = np.asarray(stats["state_q01"], dtype=np.float32)
    q99 = np.asarray(stats["state_q99"], dtype=np.float32)
    d = q99 - q01
    d = np.where(d == 0, np.float32(1e-8), d)
    return (2.0 * (s - q01) / d - 1.0).astype(np.float32).reshape(1, 2)


def denormalize_action(action: np.ndarray, stats) -> np.ndarray:
    q01 = np.asarray(stats["action_q01"], dtype=np.float32)
    q99 = np.asarray(stats["action_q99"], dtype=np.float32)
    d = q99 - q01
    d = np.where(d == 0, np.float32(1e-8), d)
    return ((action + 1.0) / 2.0 * d + q01).astype(np.float32)


def preprocess_image(path: Path) -> np.ndarray:
    img = Image.open(path).convert("RGB").resize((224, 224), _BILINEAR)
    arr = np.asarray(img, dtype=np.float32) / 255.0
    arr = (arr - IMAGENET_MEAN) / IMAGENET_STD
    return np.transpose(arr, (2, 0, 1))[None].astype(np.float32)  # [1,3,224,224]


def direction_of(left: float, right: float) -> str:
    # 判据与 common.direction_of 一致（abs(d)<1e-6 判 straight）。
    # 区别于参考实现：这里不能对 NaN/Inf 直接抛错——评估必须写完整报告并用
    # nan_count 判定整体失败；此前对 NaN 静默返回 "left"（abs(NaN)<eps 与
    # NaN>right 同为假），会把坏输出伪装成方向错误，故显式返回 "unknown"，
    # 由调用方按方向不一致计入统计。
    if not (math.isfinite(left) and math.isfinite(right)):
        return "unknown"
    if abs(left - right) < STRAIGHT_THRESHOLD:
        return "straight"
    return "right" if left > right else "left"


def resolve_frames_dir(value: str) -> Path:
    if value:
        p = Path(value)
        if not p.is_dir():
            raise SystemExit(f"帧目录不存在: {p}")
        return p
    # 候选必须是“真正包含 frame_*.jpg”的目录：
    #  - official_assets 根目录只有 dataset/train 子目录，不含帧，却常在
    #    只下过模型/parquet 时存在，会抢先命中并报“实际 0 帧”；
    #  - 个人机器绝对路径在他人环境永不可达，且会遮住仓库内候选，删除。
    candidates = [
        ROOT / "official_assets" / "dataset" / "videos" /
        "observation.images.fpv" / "chunk-000",
        ROOT / "apps" / "act_infer" / "assets",
    ]
    for c in candidates:
        if c.is_dir():
            return c
    raise SystemExit("找不到帧目录，请显式传 --frames-dir")


def _quantile(values, q):
    if len(values) == 0:
        return None
    return float(np.quantile(np.asarray(values, dtype=np.float64), q))


def _cosine(a: np.ndarray, b: np.ndarray) -> float:
    a = a.reshape(-1).astype(np.float64)
    b = b.reshape(-1).astype(np.float64)
    na, nb = np.linalg.norm(a), np.linalg.norm(b)
    if na == 0 or nb == 0:
        return 0.0
    return float(np.dot(a, b) / (na * nb))


def _subset_metrics(indices, cand_norm, cand_den, ref_norm, ref_den, stats,
                    ref_first, cand_first):
    idx = np.asarray(indices, dtype=np.int64)
    if len(idx) == 0:
        return None
    cf = cand_first[idx]
    rf = ref_first[idx]
    c_dir = np.array([direction_of(float(x[0]), float(x[1])) for x in cf])
    r_dir = np.array([direction_of(float(x[0]), float(x[1])) for x in rf])
    d_err = (cf[:, 0] - cf[:, 1]) - (rf[:, 0] - rf[:, 1])
    abs_d = np.abs(d_err)
    errors = c_dir != r_dir
    ref_abs_d = np.abs(rf[:, 0] - rf[:, 1])
    critical = ref_abs_d < CRITICAL_THRESHOLD
    cand_den_s = cand_den[idx]
    ref_den_s = ref_den[idx]
    den_diff = np.abs(cand_den_s - ref_den_s)
    out = {
        "frames": int(len(idx)),
        "direction_errors": int(errors.sum()),
        "critical_frames": int(critical.sum()),
        "critical_errors": int((errors & critical).sum()),
        "noncritical_frames": int((~critical).sum()),
        "noncritical_errors": int((errors & ~critical).sum()),
        "d_error": {
            "mean_bias": float(d_err.mean()),
            "mean_abs": float(abs_d.mean()),
            "p50_abs": _quantile(abs_d, 0.50),
            "p95_abs": _quantile(abs_d, 0.95),
            "p99_abs": _quantile(abs_d, 0.99),
            "max_abs": float(abs_d.max()),
        },
        "action_denormalized": {
            "mae": float(den_diff.mean()),
            "max_abs": float(den_diff.max()),
            "per_channel_mae": [float(x) for x in den_diff.reshape(-1, 3).mean(axis=0)],
            "per_channel_max": [float(x) for x in den_diff.reshape(-1, 3).max(axis=0)],
        },
    }
    if ref_norm is not None:
        diff_n = np.abs(cand_norm[idx] - ref_norm[idx])
        out["action_normalized"] = {
            "mae": float(diff_n.mean()),
            "max_abs": float(diff_n.max()),
            "per_channel_mae": [float(x) for x in diff_n.reshape(-1, 3).mean(axis=0)],
            "per_channel_max": [float(x) for x in diff_n.reshape(-1, 3).max(axis=0)],
        }
    else:
        out["action_normalized"] = None
    if ref_norm is not None:
        cos_vals = np.array([_cosine(cand_norm[i], ref_norm[i]) for i in idx])
    else:
        cos_vals = np.array([_cosine(cand_den[i], ref_den[i]) for i in idx])
    out["cosine_similarity"] = {
        "mean": float(cos_vals.mean()),
        "min": float(cos_vals.min()),
        "max": float(cos_vals.max()),
    }
    return out


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--frames-dir", default="")
    ap.add_argument("--reference", default=str(ROOT / "apps/act_infer/assets/reference_all.json"))
    ap.add_argument("--stats", default=str(ROOT / "apps/act_infer/assets/stats.json"))
    ap.add_argument("--reference-normalized", default="",
                    help="PyTorch 参考的归一化动作 npz（含 frames/action），用于归一化 MAE")
    ap.add_argument("--calib-stride", type=int, default=5)
    ap.add_argument("--calib-count", type=int, default=128)
    ap.add_argument("--state", type=float, nargs=2, default=[0.0, 0.0],
                    metavar=("L", "R"))
    ap.add_argument("--benchmark-warmup", type=int, default=10)
    ap.add_argument("--benchmark-iters", type=int, default=100)
    ap.add_argument("--core-mask", default="0_1_2",
                    choices=("0", "1", "2", "0_1", "0_1_2", "AUTO", "ALL"))
    args = ap.parse_args(argv)

    try:
        from rknnlite.api import RKNNLite
    except ImportError as exc:
        raise SystemExit(
            "需要 RKNN-Toolkit-Lite2：将 rknn_toolkit_lite2 aarch64 wheel 安装或加入 "
            f"PYTHONPATH 后重试: {exc}") from exc

    frames_dir = resolve_frames_dir(args.frames_dir)
    names = sorted(p.name for p in frames_dir.glob("frame_*.jpg"))
    if len(names) != 666:
        raise SystemExit(f"期望 666 帧，实际 {len(names)} 帧: {frames_dir}")
    if args.calib_stride <= 0 or args.calib_count <= 0:
        raise SystemExit("calib-stride/calib-count 必须 > 0")
    calib_set = set(names[:: args.calib_stride][: args.calib_count])
    stats = load_stats(Path(args.stats))
    ref = json.loads(Path(args.reference).read_text(encoding="utf-8"))
    ref_by_name = {f["frame"]: f for f in ref["frames"]}
    if len(ref_by_name) != 666:
        raise SystemExit(f"参考帧数不是 666: {len(ref_by_name)}")
    ref_first = np.array([ref_by_name[n]["first_step"] for n in names], dtype=np.float32)
    ref_den = np.array([ref_by_name[n]["action_chunk"] for n in names],
                       dtype=np.float32).reshape(-1, 8, 3)

    ref_norm = None
    if args.reference_normalized:
        rn = np.load(args.reference_normalized, allow_pickle=False)
        rn_names = [str(x) for x in rn["frames"]]
        if rn_names != names:
            raise SystemExit("参考归一化文件的帧顺序与当前帧目录不一致")
        ref_norm = np.asarray(rn["action"], dtype=np.float32).reshape(-1, 8, 3)
    else:
        default_rn = (ROOT / "build/rknn/mixed_experiments/_shared/"
                      "reference_pytorch_normalized.npz")
        if default_rn.is_file():
            rn = np.load(default_rn, allow_pickle=False)
            if [str(x) for x in rn["frames"]] == names:
                ref_norm = np.asarray(rn["action"], dtype=np.float32).reshape(-1, 8, 3)

    model_path = Path(args.model).resolve()
    size_bytes = model_path.stat().st_size
    model_sha = sha256_file(model_path)
    rknn = RKNNLite()
    load_start = time.perf_counter()
    if rknn.load_rknn(str(model_path)) != 0:
        raise SystemExit(f"load_rknn 失败: {model_path}")
    core_name = args.core_mask
    core_value = getattr(RKNNLite, f"NPU_CORE_{core_name}")
    if rknn.init_runtime(core_mask=core_value) != 0:
        rknn.release()
        raise SystemExit("init_runtime 失败")
    load_ms = (time.perf_counter() - load_start) * 1000.0
    try:
        sdk_version = rknn.get_sdk_version()
    except Exception:  # noqa: BLE001
        sdk_version = None

    state = normalize_state(args.state, stats)
    cand_norm_raw = []
    times = []
    try:
        for name in names:
            img = preprocess_image(frames_dir / name)
            t0 = time.perf_counter()
            outs = rknn.inference(inputs=[img, state], data_format="nchw")
            times.append((time.perf_counter() - t0) * 1000.0)
            cand_norm_raw.append(np.asarray(outs[0], dtype=np.float32).reshape(-1, 24))
        bench = None
        if args.benchmark_iters > 0:
            img0 = preprocess_image(frames_dir / names[0])
            for _ in range(max(0, args.benchmark_warmup)):
                rknn.inference(inputs=[img0, state], data_format="nchw")
            b_times = []
            for _ in range(args.benchmark_iters):
                t0 = time.perf_counter()
                rknn.inference(inputs=[img0, state], data_format="nchw")
                b_times.append((time.perf_counter() - t0) * 1000.0)
            arr = np.asarray(b_times)
            bench = {
                "warmup": args.benchmark_warmup,
                "iters": args.benchmark_iters,
                "frame": names[0],
                "median_ms": float(np.median(arr)),
                "p95_ms": float(np.quantile(arr, 0.95)),
                "min_ms": float(arr.min()),
                "max_ms": float(arr.max()),
                "mean_ms": float(arr.mean()),
            }
    finally:
        rknn.release()

    cand_norm = np.asarray(cand_norm_raw, dtype=np.float32).reshape(-1, 8, 3)
    cand_den = denormalize_action(cand_norm, stats)
    cand_first = cand_den[:, 0]
    nan_count = int((~np.isfinite(cand_norm)).sum())
    calib_indices = [i for i, n in enumerate(names) if n in calib_set]
    noncalib_indices = [i for i, n in enumerate(names) if n not in calib_set]
    all_indices = list(range(len(names)))

    per_frame = []
    for i, name in enumerate(names):
        rf = ref_by_name[name]
        cf = cand_first[i]
        c_dir = direction_of(float(cf[0]), float(cf[1]))
        r_dir = rf.get("direction") or direction_of(
            float(rf["first_step"][0]), float(rf["first_step"][1]))
        expected = rf.get("expected")
        c_den = cand_den[i]
        r_den = ref_den[i]
        rec = {
            "frame": name,
            "calib": name in calib_set,
            "direction": c_dir,
            "ref_direction": r_dir,
            "expected": expected,
            "ok_ref": c_dir == r_dir,
            # 仅两个黄金帧带 expected（见 freeze_reference.py），其余 664 帧为
            # null；此前直接 c_dir == rf.get("expected") 恒为 False，报告会把
            # 664 帧全记成“预期未通过”。expected 缺失时输出 null，仅对带
            # 期望值的帧做比较。
            "ok_expected": (c_dir == expected) if expected is not None else None,
            "first_step": [float(x) for x in cf],
            "ref_first_step": [float(x) for x in rf["first_step"]],
            "d_first_step": float((cf[0] - cf[1]) - (rf["first_step"][0] - rf["first_step"][1])),
            "action_chunk": [float(x) for x in c_den.reshape(-1)],
            "action_chunk_normalized": [float(x) for x in cand_norm[i].reshape(-1)],
            "action_mae_denormalized": float(np.abs(c_den - r_den).mean()),
        }
        if ref_norm is not None:
            rec["action_mae_normalized"] = float(np.abs(cand_norm[i] - ref_norm[i]).mean())
        per_frame.append(rec)

    metrics = {
        "all": _subset_metrics(all_indices, cand_norm, cand_den, ref_norm, ref_den,
                               stats, ref_first, cand_first),
        "noncalib": _subset_metrics(noncalib_indices, cand_norm, cand_den, ref_norm,
                                    ref_den, stats, ref_first, cand_first),
        "calib": _subset_metrics(calib_indices, cand_norm, cand_den, ref_norm, ref_den,
                                 stats, ref_first, cand_first),
    }
    report = {
        "status": "ok" if nan_count == 0 else "failed",
        "model": {
            "path": str(model_path),
            "bytes": size_bytes,
            "sha256": model_sha,
        },
        "environment": {
            "sdk_version": sdk_version,
            # 取不到 SDK 版本时输出 unknown，绝不凭空填固定版本号——
            # 本报告用途是环境审计可复核，伪造信息与该目的相悖。
            "rknnlite": sdk_version if sdk_version is not None else "unknown",
            "core_mask": core_name,
            "load_and_init_ms": load_ms,
            "memory_kb_after": read_mem_kb(),
        },
        "inputs": {
            "frames_dir": str(frames_dir.resolve()),
            "frames": len(names),
            "preprocessing": "PIL RGB resize(224,224,bilinear)+ImageNet normalize "
                             "(bit-identical to torchvision process_image)",
            "state_raw": list(args.state),
            "calibration": {
                "stride": args.calib_stride,
                "count": args.calib_count,
                "frames": sorted(calib_set),
                "overlap": f"{len(calib_set)} 帧参与校准，"
                           f"{len(noncalib_indices)} 帧未参与校准",
            },
            "reference": {
                "path": str(Path(args.reference).resolve()),
                "sha256": sha256_file(Path(args.reference)),
            },
            "reference_normalized": args.reference_normalized or (
                "auto" if ref_norm is not None else None),
        },
        "metrics": metrics,
        "timing": {
            "scope": "RKNN-Lite2 Python inference(inputs=[img,state], data_format='nchw'); "
                     "包含 Python/API 与内部 NHWC 转换开销，不等价于 C 后端 rknn_run 口径",
            "accuracy_pass_ms": {
                "median": float(np.median(times)),
                "p95": float(np.quantile(times, 0.95)),
            },
            "benchmark": bench,
        },
        "nan_inf_count": nan_count,
        "frames": per_frame,
    }
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    tmp = out.with_name(out.name + ".part")
    tmp.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
    os.replace(tmp, out)
    m = metrics["all"]
    print(json.dumps({
        "status": report["status"], "model_bytes": size_bytes,
        "direction_errors": f"{m['direction_errors']}/{m['frames']}",
        "critical": f"{m['critical_errors']}/{m['critical_frames']}",
        "noncritical": f"{m['noncritical_errors']}/{m['noncritical_frames']}",
        "mae_denormalized": m["action_denormalized"]["mae"],
        "out": str(out),
    }, indent=2))
    return 0 if nan_count == 0 else 1


if __name__ == "__main__":
    raise SystemExit(main())
