"""从 RKNN hybrid step2 日志提取实际编译图 dtype 与量化边界。

不依赖 RKNN SDK；只解析文本日志和 step2_report.json，便于独立构建后复核。
用法：
  python3 tools/summarize_rknn_graph.py \
      --log build/rknn/candidates/backbone_tail_int8/step2.log \
      --out build/rknn/candidates/backbone_tail_int8/compiled_graph_summary.json \
      [--step2-report build/rknn/candidates/backbone_tail_int8/step2_report.json]
"""
import argparse
import json
import os
import re
from pathlib import Path

_OP_RE = re.compile(
    r"D RKNN: .*?\]\s+\d+\s+(\S+)\s+(INT8|FLOAT16|INT32|FLOAT)\s+(NPU|CPU)\s+")
_IO_RE = re.compile(
    r"The default (input|output) dtype of '([^']+)' is changed from '([^']+)' to '([^']+)'")
_MEET_RE = re.compile(r"Meet hybrid type, dtype: (\w+), tensor: (\S+)")


def summarize_log(text: str) -> dict:
    head = text.split("Feature Tensor Information Table")[0]
    ops = []
    for line in head.splitlines():
        match = _OP_RE.search(line)
        if match:
            ops.append({"op_type": match.group(1), "dtype": match.group(2),
                        "target": match.group(3), "name": line.rsplit(None, 1)[-1]})

    dtypes = {}
    targets = {}
    for op in ops:
        dtypes[op["dtype"]] = dtypes.get(op["dtype"], 0) + 1
        targets[op["target"]] = targets.get(op["target"], 0) + 1
    io_changes = {}
    for match in _IO_RE.finditer(text):
        kind, name, old, new = match.groups()
        io_changes[f"{kind}:{name}"] = {"from": old, "to": new}
    meet = set()
    for match in _MEET_RE.finditer(text):
        meet.add(match.group(1))
    return {
        "io_dtype_changes": io_changes,
        "hybrid_override_dtypes": sorted(meet),
        "compiled_op_count": len(ops),
        "compiled_dtype_counts": dtypes,
        "compiled_target_counts": targets,
        "int8_ops": [op for op in ops if op["dtype"] == "INT8"],
        "boundary_converts": [op for op in ops if op["op_type"] == "exDataConvert"],
        "sdk_error_lines": [line.strip() for line in text.splitlines()
                             if "Unkown op target" in line or "Invalid operands" in line][:5],
    }


def load_policy_report(path: str) -> dict:
    if not path:
        return {}
    raw = json.loads(Path(path).read_text(encoding="utf-8"))
    pol = raw.get("policy") or {}
    return {
        "matched_total": pol.get("matched_total"),
        "rules": [{"label": r.get("label"), "dtype": r.get("dtype"),
                   "matched_count": r.get("matched_count"),
                   "matched_tensors": r.get("matched_tensors")}
                  for r in pol.get("rules", [])],
        "default": {"dtype": pol.get("default", {}).get("dtype"),
                    "matched_count": pol.get("default", {}).get("matched_count")},
        "overrides": {k: v["count"] for k, v in pol.get("overrides", {}).items()},
        "excluded": [x["tensor"] for x in pol.get("excluded", [])],
    }


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--log", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--step2-report", default="")
    args = ap.parse_args(argv)
    log = Path(args.log)
    if not log.is_file():
        raise SystemExit(f"日志不存在: {log}")
    report = summarize_log(log.read_text(encoding="utf-8", errors="replace"))
    report["log"] = str(log.resolve())
    report["policy_report"] = load_policy_report(args.step2_report)
    # 解析到 0 个算子说明日志格式变化或传入了非 step2 日志——这属于“核验失败”
    # 而不是“图里没有算子”。此前静默输出 status:ok / 退出码 0，会让
    # build_candidate.sh 把“没解析到任何东西”当作策略核验通过，完全失去
    # 本工具“避免只凭模型体积判断策略生效”的作用。因此空结果必须失败。
    if report["compiled_op_count"] == 0:
        raise SystemExit(
            f"未从日志解析到任何编译算子（compiled_op_count=0）：{log}\n"
            "请确认这是 RKNN hybrid step2 的原始日志；若 RKNN 版本变更了日志"
            "格式，需要同步更新 summarize_log 的正则后再重新核验。")
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    tmp = out.with_name(out.name + ".part")
    tmp.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
    os.replace(tmp, out)
    print(json.dumps({"status": "ok", "out": str(out),
                      "compiled_dtype_counts": report["compiled_dtype_counts"],
                      "int8_ops": len(report["int8_ops"])}, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
