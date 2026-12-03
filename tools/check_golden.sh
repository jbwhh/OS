#!/usr/bin/env bash
# 黄金向量门禁：两个官方标注帧的转向必须一致，否则退出码非 0。
#
# 用法: check_golden.sh [act_infer 路径]
# 环境变量: MODEL, INPUT_DIR
set -u

ROOT="$(cd "$(dirname "$0")/.." && pwd)"
BIN="${1:-$ROOT/build/act_infer}"
MODEL="${MODEL:-$ROOT/build/act.onnx}"
INPUT_DIR="${INPUT_DIR:-$ROOT/build/board_inputs}"

pass=0
fail=0

check() {
    frame="$1"
    expected="$2"
    out="$("$BIN" --model "$MODEL" \
        --image "$INPUT_DIR/${frame}_image.bin" \
        --state "$INPUT_DIR/${frame}_state.bin" 2>&1)"
    rc=$?
    dir="$(printf '%s\n' "$out" | sed -n 's/^direction=//p' | head -1)"
    first="$(printf '%s\n' "$out" | sed -n 's/^first_step //p' | head -1)"
    if [ $rc -ne 0 ]; then
        echo "FAIL $frame: 推理程序退出码 $rc"
        printf '%s\n' "$out" | tail -5
        fail=$((fail + 1))
    elif [ "$dir" = "$expected" ]; then
        echo "PASS $frame: $first -> $dir"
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
    echo "GOLDEN PASS ($pass/2)"
    exit 0
else
    echo "GOLDEN FAIL ($pass pass, $fail fail)"
    exit 1
fi
