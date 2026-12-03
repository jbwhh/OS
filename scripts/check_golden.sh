#!/usr/bin/env bash
# 黄金向量门禁：两帧官方标注帧的转向必须与参考一致，否则退出码非 0。
#
# 用法:
#   scripts/check_golden.sh <act_infer 路径> <backend> <model 路径>
# 例:
#   scripts/check_golden.sh ./build_ort/act_infer  ort build/act.onnx
#   scripts/check_golden.sh ./build_rknn/act_infer rknn models/act_fp16.rknn
#
# 环境变量:
#   STATS      官方 stats.json（默认 assets/stats.json）
#   ASSETS     黄金帧目录（默认 assets）
#   CORE       RKNN 核掩码（默认 3，即三核）
#   ITERS      每帧重复次数（默认 3）
set -u

ROOT="$(cd "$(dirname "$0")/.." && pwd)"
BIN="${1:?用法: check_golden.sh <bin> <backend> <model>}"
BACKEND="${2:-ort}"
MODEL="${3:?缺少 model 路径}"
STATS="${STATS:-$ROOT/assets/stats.json}"
ASSETS="${ASSETS:-$ROOT/assets}"
CORE="${CORE:-3}"
ITERS="${ITERS:-3}"

pass=0
fail=0

check() {
    frame="$1"
    expected="$2"
    out="$("$BIN" --backend "$BACKEND" --model "$MODEL" --stats "$STATS" \
        --image "$ASSETS/${frame}.jpg" --core "$CORE" --iters "$ITERS" 2>&1)"
    rc=$?
    dir="$(printf '%s\n' "$out" | sed -n 's/^direction=//p' | head -1)"
    first="$(printf '%s\n' "$out" | sed -n 's/^first_step //p' | head -1)"
    ms="$(printf '%s\n' "$out" | sed -n 's/^inference_ms=//p' | head -1)"
    if [ $rc -ne 0 ]; then
        echo "FAIL $frame: 推理程序退出码 $rc"
        printf '%s\n' "$out" | tail -8
        fail=$((fail + 1))
    elif [ "$dir" = "$expected" ]; then
        echo "PASS $frame: $first -> $dir  ($ms)"
        pass=$((pass + 1))
    else
        echo "FAIL $frame: $first -> $dir (expected $expected)"
        fail=$((fail + 1))
    fi
}

check frame_000000 left
check frame_000227 right

echo "----------------------------------------"
if [ "$fail" -eq 0 ]; then
    echo "GOLDEN PASS ($pass/2) backend=$BACKEND"
    exit 0
else
    echo "GOLDEN FAIL ($pass pass, $fail fail) backend=$BACKEND"
    exit 1
fi
