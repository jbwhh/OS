#!/usr/bin/env python3
"""全量回归：对全部 666 帧比较板端程序输出与 PyTorch 参考的方向。

用法：
  regress.py --binary build/act_infer --backend rknn --model build/rknn/act_fp16.rknn \
             --jobs 4 --out build/reports/regress_rknn_fp16.json

参考方向由 reference_all.json 提供（tools/freeze_reference.py --all 生成）。
默认每帧调用一次 act_infer --json；--batch 时每个 worker 用 --image-list
一次进程处理多帧（模型只加载一次）。解析 direction 与 first_step。
"""
import argparse
import json
import math
import os
import subprocess
import sys
import tempfile
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


FIRST_STEP_DIM = 3
EXPECTED_FRAME_NAMES = tuple(f"frame_{i:06d}.jpg" for i in range(666))
# 批量模式单进程处理多帧：单帧超时乘以帧数在 222 帧、300 s 下会放大到 18.5 h，
# 给整批设置合理上限（显式调大单帧 --timeout 时仍尊重用户设置）。
BATCH_TIMEOUT_CAP_S = 900


def _frame_error(frame: str, expected: str, message: str):
    return {"frame": frame, "expected": expected, "error": message}


def _is_finite_number(value) -> bool:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        return False
    try:
        return math.isfinite(float(value))
    except (OverflowError, ValueError):
        return False


def _run_one(args, frame: str, expected: str):
    cmd = [
        args.binary,
        "--model", args.model,
        "--stats", str(args.stats),
        "--image", str(args.frames_dir / f"{frame}.jpg"),
        "--backend", args.backend,
        "--iters", "1",
        "--json",
    ]
    if args.core:
        cmd += ["--core", str(args.core)]
    env = dict(os.environ)
    if args.ld_path:
        env["LD_LIBRARY_PATH"] = args.ld_path
    try:
        p = subprocess.run(cmd, capture_output=True, text=True,
                           timeout=args.timeout, env=env)
    except subprocess.TimeoutExpired:
        return _frame_error(frame, expected, "timeout")
    except OSError as exc:
        return _frame_error(frame, expected, f"run failed: {exc}")
    if p.returncode != 0:
        msg = p.stderr.strip()[-400:] or f"exit status {p.returncode}"
        return _frame_error(frame, expected, msg)

    # --json 输出混在 stderr 的框架日志之后，取最后一个 { 开头的行
    payload = None
    decode_error = None
    for line in p.stdout.splitlines()[::-1]:
        line = line.strip()
        if line.startswith("{"):
            try:
                payload = json.loads(line)
            except json.JSONDecodeError as exc:
                decode_error = (f"invalid json: {exc.msg} "
                                f"(line {exc.lineno} col {exc.colno})")
            break
    if decode_error is not None:
        return _frame_error(frame, expected, decode_error)
    if payload is None:
        return _frame_error(frame, expected, "no json output")
    if not isinstance(payload, dict):
        return _frame_error(frame, expected, "json output is not an object")
    return _result_from_payload(frame, expected, payload)


def _result_from_payload(frame: str, expected: str, payload: dict):
    missing = [key for key in ("direction", "first_step") if key not in payload]
    if missing:
        return _frame_error(frame, expected,
                            "missing field(s): " + ", ".join(missing))
    got = payload["direction"]
    if not isinstance(got, str):
        return _frame_error(frame, expected,
                            f"invalid direction type: {type(got).__name__}")
    first_step = payload["first_step"]
    if not isinstance(first_step, list):
        return _frame_error(frame, expected,
                            f"invalid first_step type: {type(first_step).__name__}")
    if len(first_step) != FIRST_STEP_DIM:
        return _frame_error(
            frame, expected,
            f"invalid first_step length: expected {FIRST_STEP_DIM}, "
            f"got {len(first_step)}")
    for idx, value in enumerate(first_step):
        if not _is_finite_number(value):
            return _frame_error(
                frame, expected,
                f"invalid first_step[{idx}]: expected finite number, "
                f"got {value!r}")
    for key in ("inference_ms", "preprocess_ms"):
        if key in payload and not _is_finite_number(payload[key]):
            return _frame_error(
                frame, expected,
                f"invalid {key}: expected finite number, got {payload[key]!r}")
    return {
        "frame": frame,
        "expected": expected,
        "got": got,
        "ok": got == expected,
        "first_step": first_step,
        "inference_ms": payload.get("inference_ms"),
        "preprocess_ms": payload.get("preprocess_ms"),
        "vmhwm_kb": payload.get("vmhwm_kb"),
    }


def run_one(args, frame: str, expected: str):
    """单帧执行入口：任何异常都转为该帧的错误结果，不中断整批回归。"""
    try:
        return _run_one(args, frame, expected)
    except Exception as exc:  # noqa: BLE001 - 单帧异常必须落入报告
        return _frame_error(frame, expected,
                            f"{type(exc).__name__}: {exc}")


def _run_batch(args, frames):
    """一次进程处理多帧（act_infer --image-list），避免每帧重载模型。"""
    if not frames:
        return []
    ordered = [(f["frame"].replace(".jpg", ""), f["direction"], f["frame"])
               for f in frames]
    path_map = {}
    for frame_name, expected, ref_name in ordered:
        path = str(args.frames_dir / ref_name)
        path_map[path] = (frame_name, expected)
    tmp_name = None
    try:
        with tempfile.NamedTemporaryFile(
                "w", suffix=".frames.txt", delete=False, encoding="utf-8") as tf:
            tmp_name = tf.name
            for _, _, ref_name in ordered:
                tf.write(str(args.frames_dir / ref_name) + "\n")
        cmd = [
            args.binary,
            "--model", args.model,
            "--stats", str(args.stats),
            "--image-list", tmp_name,
            "--backend", args.backend,
            "--iters", "1",
            "--json",
        ]
        if args.core:
            cmd += ["--core", str(args.core)]
        env = dict(os.environ)
        if args.ld_path:
            env["LD_LIBRARY_PATH"] = args.ld_path
        try:
            p = subprocess.run(cmd, capture_output=True, text=True,
                               timeout=min(
                                   args.timeout * max(1, len(frames)),
                                   max(args.timeout, BATCH_TIMEOUT_CAP_S)),
                               env=env)
        except subprocess.TimeoutExpired:
            return [_frame_error(fn, exp, "timeout")
                    for fn, exp, _ in ordered]
        except OSError as exc:
            return [_frame_error(fn, exp, f"run failed: {exc}")
                    for fn, exp, _ in ordered]
        results = {}
        for line in p.stdout.splitlines():
            line = line.strip()
            if not line.startswith("{"):
                continue
            try:
                payload = json.loads(line)
            except json.JSONDecodeError:
                continue
            if not isinstance(payload, dict):
                continue
            img = payload.get("image")
            if not isinstance(img, str):
                continue
            info = path_map.get(img)
            if info is None:
                info = path_map.get(os.path.normpath(img))
            if info is None:
                continue
            frame_name, expected = info
            if "error" in payload:
                results[frame_name] = _frame_error(
                    frame_name, expected, str(payload["error"]))
            else:
                results[frame_name] = _result_from_payload(
                    frame_name, expected, payload)
        stderr_tail = p.stderr.strip()[-400:]
        fallback = stderr_tail or (f"exit status {p.returncode}"
                                   if p.returncode != 0 else "no json output")
        if p.returncode != 0:
            # 进程非零退出时，已输出的成功结果也不能视为整批可信完成；
            # 保留已有的显式错误，其余转成带退出码/ stderr 的错误帧。
            for frame_name, expected, _ in ordered:
                if frame_name in results and "error" not in results[frame_name]:
                    results[frame_name] = _frame_error(
                        frame_name, expected,
                        f"batch exit status {p.returncode}: {fallback}")
        out = []
        for frame_name, expected, _ in ordered:
            if frame_name in results:
                out.append(results[frame_name])
            else:
                out.append(_frame_error(frame_name, expected, fallback))
        return out
    finally:
        if tmp_name:
            try:
                os.unlink(tmp_name)
            except OSError:
                pass


def run_batch(args, frames):
    try:
        return _run_batch(args, frames)
    except Exception as exc:  # noqa: BLE001
        return [_frame_error(f["frame"].replace(".jpg", ""), f["direction"],
                             f"{type(exc).__name__}: {exc}") for f in frames]


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--binary", default=str(ROOT / "build/act_infer"))
    ap.add_argument("--model", required=True)
    ap.add_argument("--backend", default="ort", choices=["ort", "rknn"])
    ap.add_argument("--stats", default=str(ROOT / "apps/act_infer/assets/stats.json"))
    ap.add_argument("--frames-dir", default="",
                    help="JPEG 目录；留空则自动选择 official_assets/... 或 apps/act_infer/assets/")
    ap.add_argument("--reference", default=str(ROOT / "apps/act_infer/assets/reference_all.json"))
    ap.add_argument("--jobs", type=int, default=4)
    ap.add_argument("--core", type=int, default=0)
    ap.add_argument("--timeout", type=int, default=300)
    ap.add_argument("--ld-path", default="")
    ap.add_argument("--out", default=str(ROOT / "build/reports/regress.json"))
    ap.add_argument("--limit", type=int, default=0, help="只跑前 N 帧（调试用）")
    ap.add_argument("--require-full", action="store_true",
                    help="要求参考恰为 666 帧全集（CI 全量门禁用）")
    ap.add_argument("--batch", action="store_true",
                    help="每个进程用 --image-list 处理多帧（模型只加载一次，显著加速）")
    args = ap.parse_args()

    if args.jobs <= 0:
        ap.error("--jobs 必须 > 0")
    if args.timeout <= 0:
        ap.error("--timeout 必须 > 0")
    if args.limit < 0:
        ap.error("--limit 必须 >= 0")
    if args.require_full and args.limit != 0:
        ap.error("--require-full 不能与 --limit 同时使用（会截断全量帧）")

    if args.frames_dir:
        args.frames_dir = Path(args.frames_dir)
    else:
        candidates = [
            ROOT / "official_assets/dataset/videos/observation.images.fpv/chunk-000",
            ROOT / "apps/act_infer/assets",
        ]
        args.frames_dir = next((c for c in candidates if c.is_dir()), candidates[-1])

    ref = json.loads(Path(args.reference).read_text())
    frames = ref["frames"]

    # 门禁前置校验：拒绝空集 / 重复帧名 / 非法 direction，避免"空集或子集假绿"。
    # 666 帧完整性由 --require-full 单独强制，便于 test_regress 等用小参考集。
    if not frames:
        print("参考帧集合为空，无法构成回归（空集会误判为通过）", file=sys.stderr)
        return 2
    names = [f.get("frame") for f in frames]
    if any(not isinstance(n, str) or not n for n in names):
        print("参考中存在缺失或非法的帧名", file=sys.stderr)
        return 2
    if len(set(names)) != len(names):
        print("参考中存在重复帧名，回归结果不可信", file=sys.stderr)
        return 2
    valid_dirs = {"left", "right", "straight"}
    bad_dir = [f.get("frame") for f in frames if f.get("direction") not in valid_dirs]
    if bad_dir:
        print(f"参考中存在非法 direction（例如 {bad_dir[0]}），期望 left/right/straight",
              file=sys.stderr)
        return 2
    if args.require_full:
        expected = set(EXPECTED_FRAME_NAMES)
        actual = set(names)
        missing_frames = sorted(expected - actual)
        extra_frames = sorted(actual - expected)
        if missing_frames or extra_frames:
            details = []
            if missing_frames:
                details.append(f"缺少 {len(missing_frames)} 帧（例如 {missing_frames[0]}）")
            if extra_frames:
                details.append(f"多出 {len(extra_frames)} 帧（例如 {extra_frames[0]}）")
            print("--require-full：参考必须精确包含 frame_000000.jpg..frame_000665.jpg，"
                  + "，".join(details), file=sys.stderr)
            return 2

    if args.limit:
        frames = frames[: args.limit]

    missing = [f["frame"] for f in frames
               if not (args.frames_dir / f["frame"]).exists()]
    if missing:
        print(f"缺少 {len(missing)}/{len(frames)} 张 JPEG（例如 {missing[0]}）",
              file=sys.stderr)
        print(f"图片目录: {args.frames_dir}", file=sys.stderr)
        print("先拉取数据集全部 666 帧：", file=sys.stderr)
        print("  bash scripts/fetch_assets.sh", file=sys.stderr)
        print("  # 或仅图片：bash tools/fetch_frames.sh", file=sys.stderr)
        return 2

    if args.batch:
        chunk_count = max(1, min(args.jobs, len(frames)))
        chunks = [[] for _ in range(chunk_count)]
        for idx, item in enumerate(frames):
            chunks[idx % chunk_count].append(item)
        with ThreadPoolExecutor(max_workers=chunk_count) as ex:
            nested = list(ex.map(lambda ch: run_batch(args, ch), chunks))
        by_frame = {}
        for group in nested:
            for r in group:
                by_frame[r["frame"]] = r
        results = []
        for item in frames:
            name = item["frame"].replace(".jpg", "")
            results.append(by_frame.get(
                name, _frame_error(name, item["direction"], "missing result")))
    else:
        with ThreadPoolExecutor(max_workers=args.jobs) as ex:
            futures = [ex.submit(run_one, args, f["frame"].replace(".jpg", ""),
                                 f["direction"]) for f in frames]
            results = [f.result() for f in futures]

    ok = sum(1 for r in results if r.get("ok"))
    errors = [r for r in results if "error" in r]
    mismatched = [r for r in results if "ok" in r and not r["ok"]]
    ms = [r["inference_ms"] for r in results if r.get("inference_ms")]
    pre = [r["preprocess_ms"] for r in results if r.get("preprocess_ms")]

    report = {
        "backend": args.backend,
        "model": str(args.model),
        "total": len(results),
        "ok": ok,
        "mismatched": len(mismatched),
        "errors": len(errors),
        "accuracy": round(ok / max(1, len(results)), 6),
        "inference_ms": {
            "mean": round(sum(ms) / len(ms), 2) if ms else None,
            "min": round(min(ms), 2) if ms else None,
            "max": round(max(ms), 2) if ms else None,
        },
        "preprocess_ms": {
            "mean": round(sum(pre) / len(pre), 3) if pre else None,
        },
        "mismatch_frames": [
            {"frame": r["frame"], "expected": r["expected"], "got": r.get("got"),
             "first_step": r.get("first_step")}
            for r in mismatched
        ],
        "error_frames": errors[:20],
    }
    # 报告内部一致性自检：总数/错误数/逐帧列表与汇总必须互相吻合
    if report["ok"] + report["mismatched"] + report["errors"] != report["total"]:
        print("回归报告汇总不一致（ok+mismatched+errors != total）", file=sys.stderr)
        return 2
    if len(report["mismatch_frames"]) != report["mismatched"]:
        print("回归报告 mismatch_frames 与 mismatched 数量不一致", file=sys.stderr)
        return 2
    if len(errors) <= 20:
        if len(report["error_frames"]) != len(errors):
            print("回归报告 error_frames 与 errors 数量不一致", file=sys.stderr)
            return 2
    elif len(report["error_frames"]) != 20:
        print("回归报告 error_frames 截断数量异常", file=sys.stderr)
        return 2
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(report, indent=2, ensure_ascii=False))
    print(json.dumps({k: v for k, v in report.items()
                      if k not in ("mismatch_frames", "error_frames")}, indent=2,
                     ensure_ascii=False))
    return 0 if report["mismatched"] == 0 and report["errors"] == 0 else 1


if __name__ == "__main__":
    raise SystemExit(main())
