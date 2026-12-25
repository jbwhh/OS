#!/usr/bin/env bash
# 将分块模型无损拼接为完整文件并校验 SHA-256。
# 用法: bash scripts/assemble_model.sh <model-path>
# 若同目录不存在 <model-path>.sha256（例如 ONNX 或旧布局模型），直接返回 0。
set -euo pipefail
export LC_ALL=C

MODEL="${1:?用法: assemble_model.sh <model-path>}"
SHA_FILE="${MODEL}.sha256"

if [ ! -f "$SHA_FILE" ]; then
    exit 0
fi

expected="$(awk 'NR==1 {print $1}' "$SHA_FILE")"
if ! printf '%s' "$expected" | grep -Eq '^[0-9a-fA-F]{64}$'; then
    echo "assemble_model: 无效的 SHA-256 文件: $SHA_FILE" >&2
    exit 1
fi
# sha256sum 输出恒为小写；.sha256 侧车文件若写的是大写摘要，正则放行后
# 大小写敏感比较会永远判“SHA-256 不匹配”。校验格式后统一转小写。
expected="$(printf '%s' "$expected" | tr '[:upper:]' '[:lower:]')"

model_hash() {
    sha256sum -- "$1" 2>/dev/null | awk '{print $1}'
}

if [ -f "$MODEL" ] && [ "$(model_hash "$MODEL")" = "$expected" ]; then
    exit 0
fi

shopt -s nullglob
parts=("${MODEL}".part-*)
if [ "${#parts[@]}" -eq 0 ]; then
    echo "assemble_model: 缺少模型文件 $MODEL 且没有分块 ${MODEL}.part-*" >&2
    exit 1
fi

tmp="${MODEL}.assemble.$$"
trap 'rm -f -- "$tmp"' EXIT
LC_ALL=C cat -- "${parts[@]}" > "$tmp"
got="$(model_hash "$tmp")"
if [ "$got" != "$expected" ]; then
    echo "assemble_model: 拼接后 SHA-256 不匹配（实际 ${got}，预期 ${expected}）" >&2
    exit 1
fi
mv -f -- "$tmp" "$MODEL"
trap - EXIT
echo "assemble_model: 已拼接并校验 $MODEL"
