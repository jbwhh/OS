#!/usr/bin/env python3
"""校验一次回归运行生成的报告，并与已知临界帧基线比较。

供 scripts/ci.sh 调用：报告必须来自本次运行（独立路径），退出码需与报告一致，
汇总字段、逐帧 mismatch/error 列表需互相一致；只有新增 mismatch 或 error 才失败。
"""
import argparse
import json
import sys
from pathlib import Path

# 帧名口径：tools/regress.py 写入报告时统一去掉 ".jpg" 后缀
# （见其 _frame_error/_run_one：item["frame"].replace(".jpg", "")），
# 因此期望集合也不带后缀；对收到的帧名先归一化，兼容未来带后缀的写入方。
EXPECTED_FRAME_NAMES = {f"frame_{i:06d}" for i in range(666)}
VALID_DIRECTIONS = {"left", "right", "straight"}


def normalize_frame_name(frame: str) -> str:
    """去掉可能的 ".jpg" 后缀，与 regress.py 报告口径对齐。"""
    return frame[:-4] if frame.endswith(".jpg") else frame


def fail(msg: str) -> int:
    print(f"CI 失败：{msg}", file=sys.stderr)
    return 1


def validate_report(report, require_full: bool) -> list[str]:
    errors: list[str] = []
    if not isinstance(report, dict):
        return ["报告顶层不是 JSON 对象"]
    required = ("total", "ok", "mismatched", "errors", "mismatch_frames",
                "error_frames")
    missing = [k for k in required if k not in report]
    if missing:
        return [f"报告缺少字段: {', '.join(missing)}"]
    for key in ("total", "ok", "mismatched", "errors"):
        value = report[key]
        if isinstance(value, bool) or not isinstance(value, int) or value < 0:
            errors.append(f"字段 {key} 必须是非负整数")
    if errors:
        return errors
    total, ok, mismatched, err_count = (
        report["total"], report["ok"], report["mismatched"], report["errors"])
    if ok + mismatched + err_count != total:
        errors.append(
            f"汇总不一致: ok({ok})+mismatched({mismatched})+errors({err_count}) != total({total})")
    if require_full and total != 666:
        errors.append(f"--require-full 要求 total=666，实际 {total}")
    if "accuracy" in report:
        expected_acc = round(ok / max(1, total), 6)
        if report["accuracy"] != expected_acc:
            errors.append(
                f"accuracy 不一致: 报告 {report['accuracy']!r} != 计算 {expected_acc}")

    mismatch_frames = report["mismatch_frames"]
    if not isinstance(mismatch_frames, list):
        errors.append("mismatch_frames 必须是数组")
    else:
        if len(mismatch_frames) != mismatched:
            errors.append(
                f"mismatch_frames 数量 {len(mismatch_frames)} != mismatched {mismatched}")
        seen = set()
        for idx, entry in enumerate(mismatch_frames):
            if not isinstance(entry, dict):
                errors.append(f"mismatch_frames[{idx}] 不是对象")
                continue
            frame = entry.get("frame")
            if not isinstance(frame, str) or not frame:
                errors.append(f"mismatch_frames[{idx}] 缺少 frame")
                continue
            frame = normalize_frame_name(frame)
            if frame in seen:
                errors.append(f"mismatch_frames 存在重复帧 {frame}")
            seen.add(frame)
            if require_full and frame not in EXPECTED_FRAME_NAMES:
                errors.append(f"mismatch_frames 含非法帧名 {frame}")
            expected = entry.get("expected")
            got = entry.get("got")
            if expected not in VALID_DIRECTIONS or got not in VALID_DIRECTIONS:
                errors.append(f"mismatch_frames[{idx}] 方向字段非法")
            elif expected == got:
                errors.append(f"mismatch_frames[{idx}] expected==got")

    error_frames = report["error_frames"]
    if not isinstance(error_frames, list):
        errors.append("error_frames 必须是数组")
    else:
        expected_len = min(err_count, 20)
        if len(error_frames) != expected_len:
            errors.append(
                f"error_frames 数量 {len(error_frames)} != min(errors,20)={expected_len}")
        seen_err = set()
        for idx, entry in enumerate(error_frames):
            if not isinstance(entry, dict):
                errors.append(f"error_frames[{idx}] 不是对象")
                continue
            frame = entry.get("frame")
            if not isinstance(frame, str) or not frame:
                errors.append(f"error_frames[{idx}] 缺少 frame")
                continue
            frame = normalize_frame_name(frame)
            if frame in seen_err:
                errors.append(f"error_frames 存在重复帧 {frame}")
            seen_err.add(frame)
            if require_full and frame not in EXPECTED_FRAME_NAMES:
                errors.append(f"error_frames 含非法帧名 {frame}")
            msg = entry.get("error")
            if not isinstance(msg, str) or not msg.strip():
                errors.append(f"error_frames[{idx}] 缺少 error 描述")
        if isinstance(mismatch_frames, list):
            # overlap 两侧必须同样归一化：seen_err 存的是去后缀帧名，
            # 直接取原始 frame 字符串相交，带 .jpg 写入方时永远不相交，
            # “同一帧同时出现在 mismatch 与 error”的检查会失效。
            overlap = seen_err & {normalize_frame_name(e["frame"])
                                  for e in mismatch_frames
                                  if isinstance(e, dict)
                                  and isinstance(e.get("frame"), str)}
            if overlap:
                errors.append(f"同一帧同时出现在 mismatch 与 error: {sorted(overlap)[:3]}")
    return errors


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("report")
    ap.add_argument("--require-full", action="store_true")
    ap.add_argument("--regress-rc", type=int, default=None)
    ap.add_argument("--base", default="",
                    help="已知临界帧基线报告；仅新增 mismatch 判定失败")
    args = ap.parse_args(argv)

    try:
        report = json.loads(Path(args.report).read_text())
    except Exception as exc:
        return fail(f"无法读取本次回归报告 {args.report}: {exc}")
    problems = validate_report(report, args.require_full)
    if problems:
        for p in problems:
            print(f"CI 失败：{p}", file=sys.stderr)
        return 1

    expected_rc = 0 if (report["mismatched"] == 0 and report["errors"] == 0) else 1
    if args.regress_rc is not None:
        if args.regress_rc not in (0, 1):
            return fail(f"回归退出码异常: {args.regress_rc}")
        if args.regress_rc != expected_rc:
            return fail(
                f"回归退出码 {args.regress_rc} 与报告汇总不一致（期望 {expected_rc}）")
    if report["errors"]:
        return fail(f"{report['errors']} 帧推理出错")

    base_mismatch = set()
    if args.base:
        base_path = Path(args.base)
        if not base_path.is_file():
            return fail(f"找不到基线报告: {base_path}")
        try:
            base = json.loads(base_path.read_text())
            # 基线与本次报告两侧都归一化帧名，避免一侧带 .jpg 后缀时
            # 同一帧被误判为“新增 mismatch”。
            base_mismatch = {normalize_frame_name(f["frame"])
                             for f in base.get("mismatch_frames", [])
                             if isinstance(f, dict) and isinstance(f.get("frame"), str)}
        except Exception as exc:
            return fail(f"无法读取基线报告 {base_path}: {exc}")
    cur_mismatch = {normalize_frame_name(f["frame"])
                    for f in report["mismatch_frames"]
                    if isinstance(f, dict) and isinstance(f.get("frame"), str)}
    new = cur_mismatch - base_mismatch
    if new:
        return fail(f"新增 mismatch 帧 {sorted(new)[:10]}")
    print(f"回归通过：{report['ok']}/{report['total']}，无新增 mismatch"
          f"（已知 {len(base_mismatch)} 帧临界差异）")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
