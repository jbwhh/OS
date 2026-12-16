#!/usr/bin/env bash
# 一键复现：构建 -> 黄金向量门禁 -> 全量回归。
# 需要已在目标板（RK3588）上，且已拉取 666 帧（bash scripts/fetch_assets.sh --frames）。
set -euo pipefail
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
cd "$ROOT"
export LD_LIBRARY_PATH="$ROOT/third_party/onnxruntime/lib/aarch64:$ROOT/apps/act_infer/third_party/rknpu2:${LD_LIBRARY_PATH:-}"

echo "=== [1/3] 构建 ==="
cmake -S apps/act_infer -B build -DACT_BACKEND_ORT=ON -DACT_BACKEND_RKNN=ON
cmake --build build -j"$(nproc)"

echo "=== [2/3] 黄金向量门禁 ==="
bash scripts/check_golden.sh ./build/act_infer rknn apps/act_infer/models/act_fp16.rknn

echo "=== [3/3] 全量 666 帧回归 ==="
python3 tools/regress.py --binary ./build/act_infer --backend rknn \
  --model apps/act_infer/models/act_fp16.rknn --core 3 --jobs 2 \
  --out build/reports/regress_ci.json

echo
echo "全部通过。报告: build/reports/regress_ci.json"
