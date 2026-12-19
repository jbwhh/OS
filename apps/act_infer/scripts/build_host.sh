#!/usr/bin/env bash
# 在宿主机或 aarch64 板端构建 act_infer（默认双后端）
set -euo pipefail

APP_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
REPO_ROOT="$(cd "$APP_DIR/../.." && pwd)"
BUILD_DIR="${BUILD_DIR:-$REPO_ROOT/build}"

JOBS="$(nproc 2>/dev/null || sysctl -n hw.ncpu 2>/dev/null || echo 4)"

cmake -S "$APP_DIR" -B "$BUILD_DIR" \
  -DACT_BACKEND_ORT="${ACT_BACKEND_ORT:-ON}" \
  -DACT_BACKEND_RKNN="${ACT_BACKEND_RKNN:-ON}"
cmake --build "$BUILD_DIR" -j"$JOBS"

bash "$REPO_ROOT/scripts/assemble_model.sh" "$APP_DIR/models/act_fp16.rknn"

echo "构建完成：$BUILD_DIR/act_infer"
