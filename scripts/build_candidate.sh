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
# 注意：$VAR 后紧跟全角标点（如 $OUT；）在部分 locale 下会把标点字节吞进
# 变量名触发 unbound variable；凡变量后紧跟非 ASCII 字符必须写 ${VAR}。
[ -n "$ONNX" ] && [ -f "$ONNX" ] || fail "缺少重参数化 ONNX；先运行 tools/reparam_layernorm.py --scope all --onnx build/act_4d.onnx --out build/act_4d_lnreparam_all.onnx，或用 ONNX_REPARAM 指定"
[ -n "$CALIB" ] && [ -f "$CALIB" ] || fail "缺少校准集；先运行 tools/make_calib_dataset.py，或用 CALIB_DATASET 指定"
[ -f "$POLICY" ] || fail "缺少策略文件: ${POLICY}（需要 tools/policies/backbone_tail_int8_rest_fp16.json）"
command -v "$PYTHON" >/dev/null 2>&1 || fail "找不到 RKNN Python: ${PYTHON}（用 RKNN_PYTHON 指定）"
command -v "$INFO_PYTHON" >/dev/null 2>&1 || fail "找不到生成元数据用 Python: ${INFO_PYTHON}（用 INFO_PYTHON 指定）"

if [ -e "$OUT" ]; then
    if [ "${FORCE:-0}" != "1" ]; then
        fail "输出目录已存在: ${OUT}；换一个空目录或设置 FORCE=1"
    fi
    [ -d "$OUT" ] || fail "输出路径不是目录: $OUT"
    # FORCE=1 的语义是“原地重建”：必须清空旧的 step1 产物，否则
    # tools/build_rknn.py::_check_clean_step1_dir 会因目录非空拒绝执行，
    # FORCE 反而永远失败。rm -rf 半径只允许仓库 build/ 内的输出目录：
    # ROOT_ABS 与 OUT_ABS 必须同用物理路径（pwd -P），否则经符号链接访问
    # 仓库时前缀比较失效、仓库根保护被绕过；仅比较 ROOT/“/”两个前缀
    # 拦不住 OUT=$HOME、/opt 这类误用。
    ROOT_ABS="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd -P)"
    OUT_ABS="$(cd "$OUT" && pwd -P)"
    case "$OUT_ABS" in
        "$ROOT_ABS"/build/*) ;;
        *) fail "FORCE=1 仅允许清空仓库 build/ 内的输出目录（当前: $OUT_ABS）" ;;
    esac
    echo "[build_candidate] FORCE=1：清空并重建 $OUT_ABS" >&2
    rm -rf -- "$OUT_ABS"
fi
mkdir -p "$OUT"

# 展示用安全引号：外层单引号，内部单引号拆成 '\''。
# 不用 printf %q——macOS 自带 bash 3.2 的 %q 对多字节字符转义不完整
# （高字节原样 + 尾字节八进制混合），会写出无效 UTF-8 字节流，下游
# 任何 UTF-8 读取者都会炸；本函数逐字符原样拼接，字节序与输入一致。
log_quote() {
    local out="'" c
    local -i i n=${#1}
    for ((i = 0; i < n; ++i)); do
        c=${1:i:1}
        case $c in
            "'") out+="'\\''" ;;
            *)   out+="$c" ;;
        esac
    done
    printf '%s' "$out'"
}

run_logged() {
    local log="$1"; shift
    {
        printf '# cmd:'
        local arg
        for arg in "$@"; do
            printf ' '
            log_quote "$arg"
        done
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

# step1 产物名不按 ONNX stem 硬编码：SDK 可能改变产物文件名/附加后缀，
# 硬编码会在改名后整体卡死。这里与 tools/build_rknn.py::_single_artifact
# 采用同一口径：在 step1 目录内各找“恰好一个”对应后缀的产物。
find_artifact() {
    local pattern="$1"
    local matches n
    matches="$(find "$STEP1_DIR" -maxdepth 1 -type f -name "$pattern" | sort)"
    n="$(printf '%s\n' "$matches" | grep -c . || true)"
    if [ "$n" -ne 1 ]; then
        fail "step1 目录中 '$pattern' 应恰好 1 个，实际 $n 个（见 $OUT/step1.log）"
    fi
    printf '%s\n' "$matches"
}
MODEL_IN="$(find_artifact '*.model')"
DATA_IN="$(find_artifact '*.data')"
CFG_IN="$(find_artifact '*.quantization.cfg')"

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
