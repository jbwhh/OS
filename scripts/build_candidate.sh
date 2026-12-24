#!/usr/bin/env bash
# 独立构建“当前已验证候选”：重参数化 ONNX + backbone.6.1/backbone.7.1 INT8、其余 FP16。
#
# 不触碰正式 apps/act_infer/models/act_fp16.rknn 与历史报告；产物写入独立目录。
#
# 用法：
#   RKNN_PYTHON=python3 bash scripts/build_candidate.sh [OUT_DIR]
#   ONNX_REPARAM=/path/act_4d_lnreparam_all.onnx \
#   CALIB_DATASET=/path/dataset.txt \
#   RKNN_PYTHON=/path/to/rknn/python bash scripts/build_candidate.sh
#
# 默认值：
#   OUT_DIR    build/rknn/candidates/backbone_tail_int8
#   ONNX       build/act_4d_lnreparam_all.onnx（其次实验共享目录中的副本）
#   CALIB      build/rknn/calib/dataset.txt（其次实验共享目录中的副本）
#   POLICY     tools/policies/backbone_tail_int8_rest_fp16.json
#
# 前置：以上 ONNX/校准集存在，RKNN_PYTHON 对应的环境装有 rknn-toolkit2 2.5.0。
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
PYTHON="${RKNN_PYTHON:-python3}"
INFO_PYTHON="${INFO_PYTHON:-python3}"
OUT="${1:-$ROOT/build/rknn/candidates/backbone_tail_int8}"
POLICY="${POLICY_FILE:-$ROOT/tools/policies/backbone_tail_int8_rest_fp16.json}"

resolve_default() {
    local value="$1"; shift
    if [ -n "$value" ]; then printf '%s\n' "$value"; return 0; fi
    local candidate
    for candidate in "$@"; do
        if [ -e "$candidate" ]; then printf '%s\n' "$candidate"; return 0; fi
    done
    return 1
}

ONNX="$(resolve_default "${ONNX_REPARAM:-}" \
    "$ROOT/build/act_4d_lnreparam_all.onnx" \
    "$ROOT/build/rknn/mixed_experiments/_shared/models/act_4d_lnreparam_all.onnx" || true)"
CALIB="$(resolve_default "${CALIB_DATASET:-}" \
    "$ROOT/build/rknn/calib/dataset.txt" \
    "$ROOT/build/rknn/mixed_experiments/_shared/calib/dataset.txt" || true)"

fail() { echo "[build_candidate] $*" >&2; exit 1; }
[ -n "$ONNX" ] && [ -f "$ONNX" ] || fail "缺少重参数化 ONNX；先运行 tools/reparam_layernorm.py --scope all --onnx build/act_4d.onnx --out build/act_4d_lnreparam_all.onnx，或用 ONNX_REPARAM 指定"
[ -n "$CALIB" ] && [ -f "$CALIB" ] || fail "缺少校准集；先运行 tools/make_calib_dataset.py，或用 CALIB_DATASET 指定"
[ -f "$POLICY" ] || fail "缺少策略文件: $POLICY（需要 tools/policies/backbone_tail_int8_rest_fp16.json）"
command -v "$PYTHON" >/dev/null 2>&1 || fail "找不到 RKNN Python: $PYTHON（用 RKNN_PYTHON 指定）"
command -v "$INFO_PYTHON" >/dev/null 2>&1 || fail "找不到生成元数据用 Python: $INFO_PYTHON（用 INFO_PYTHON 指定）"

if [ -e "$OUT" ]; then
    if [ "${FORCE:-0}" != "1" ]; then
        fail "输出目录已存在: $OUT；换一个空目录或设置 FORCE=1"
    fi
    [ -d "$OUT" ] || fail "输出路径不是目录: $OUT"
fi
mkdir -p "$OUT"

run_logged() {
    local log="$1"; shift
    {
        printf '# cmd:'
        printf ' %q' "$@"
        printf '\n'
    } > "$log"
    set +e
    "$@" >> "$log" 2>&1
    local rc=$?
    set -e
    printf '# rc=%s\n' "$rc" >> "$log"
    return "$rc"
}

STEP1_DIR="$OUT/step1"
mkdir -p "$STEP1_DIR"
if ! run_logged "$OUT/step1.log" \
    "$PYTHON" "$ROOT/tools/build_rknn.py" hybrid-step1 \
    --onnx "$ONNX" --calib "$CALIB" --work-dir "$STEP1_DIR"; then
    tail -20 "$OUT/step1.log" >&2 || true
    fail "hybrid-step1 失败，诊断保留在 $OUT/step1.log 与 $STEP1_DIR"
fi

stem="$(basename "$ONNX" .onnx)"
MODEL_IN="$STEP1_DIR/$stem.model"
DATA_IN="$STEP1_DIR/$stem.data"
CFG_IN="$STEP1_DIR/$stem.quantization.cfg"
for f in "$MODEL_IN" "$DATA_IN" "$CFG_IN"; do
    [ -f "$f" ] || fail "step1 缺少产物: $f（见 $OUT/step1.log）"
done

if ! run_logged "$OUT/step2.log" \
    "$PYTHON" "$ROOT/tools/build_rknn.py" hybrid-step2 \
    --model-input "$MODEL_IN" --data-input "$DATA_IN" --cfg "$CFG_IN" \
    --policy "$POLICY" --out "$OUT/model.rknn" \
    --applied-cfg "$OUT/quantization.applied.cfg" \
    --report "$OUT/step2_report.json"; then
    tail -20 "$OUT/step2.log" >&2 || true
    fail "hybrid-step2 失败，诊断保留在 $OUT/step2.log 与 $OUT/step2_report.json"
fi

cp -- "$POLICY" "$OUT/policy.json"

# 从 step2 实际编译日志提取 dtype 与量化边界，避免只凭模型体积判断策略生效。
if ! "$INFO_PYTHON" "$ROOT/tools/summarize_rknn_graph.py" \
    --log "$OUT/step2.log" --out "$OUT/compiled_graph_summary.json" \
    --step2-report "$OUT/step2_report.json" > "$OUT/graph_summary.log" 2>&1; then
    tail -20 "$OUT/graph_summary.log" >&2 || true
    fail "编译图摘要生成失败（见 $OUT/graph_summary.log 与 $OUT/step2.log）"
fi

"$INFO_PYTHON" - "$OUT" "$ONNX" "$CALIB" "$POLICY" <<'PY'
import hashlib, json, sys
from pathlib import Path
out, onnx, calib, policy = (Path(x) for x in sys.argv[1:5])
def info(p):
    p = Path(p)
    return {"path": str(p.resolve()), "bytes": p.stat().st_size,
            "sha256": hashlib.sha256(p.read_bytes()).hexdigest()}
report = {
    "status": "ok",
    "description": "verified mixed candidate: reparameterized ONNX + backbone.6.1/backbone.7.1 INT8, rest FP16",
    "onnx": info(onnx),
    "calib": info(calib),
    "policy": info(policy),
    "model": info(out / "model.rknn"),
    "applied_cfg": info(out / "quantization.applied.cfg"),
    "step1_report": str(out / "step1" / "step1_report.json"),
    "step2_report": str(out / "step2_report.json"),
}
(out / "build_info.json").write_text(json.dumps(report, indent=2, ensure_ascii=False))
print(json.dumps({"status": "ok", "out": str(out / "model.rknn"),
                  "bytes": report["model"]["bytes"],
                  "sha256": report["model"]["sha256"]}, indent=2))
PY
