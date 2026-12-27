#!/usr/bin/env bash
# 一键复现：构建 -> 黄金向量门禁 -> 全量回归。
# 需要已在目标板（RK3588）上，且已拉取 666 帧（bash scripts/fetch_assets.sh --frames）。
set -euo pipefail
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
cd "$ROOT"
export LD_LIBRARY_PATH="$ROOT/third_party/onnxruntime/lib/aarch64:$ROOT/apps/act_infer/third_party/rknpu2:${LD_LIBRARY_PATH:-}"

echo "=== [1/3] 构建 ==="
# regress_rknn_fp16.json 记录的是 stb_image + FP16 的 658/666（见 docs/regression.md:28-34）。
# 显式覆盖 CMake 缓存，避免装有 libjpeg 的板子用另一组差异帧与此基线比较。
cmake -S apps/act_infer -B build -DACT_BACKEND_ORT=ON -DACT_BACKEND_RKNN=ON -DACT_USE_LIBJPEG=OFF
NCPU="$(nproc 2>/dev/null || sysctl -n hw.ncpu 2>/dev/null || echo 2)"
cmake --build build -j"$NCPU"

echo "=== [2/3] 黄金向量门禁 ==="
bash scripts/check_golden.sh ./build/act_infer rknn apps/act_infer/models/act_fp16.rknn

echo "=== [3/3] 全量 666 帧回归（--require-full）==="
REPORT_DIR="$ROOT/build/reports"
mkdir -p "$REPORT_DIR"
# 每次运行使用独立报告路径并清除旧稳定报告，绝不读取上一次遗留结果。
RUN_REPORT="$(mktemp "$REPORT_DIR/regress_ci_run.XXXXXXXX")"
trap 'rm -f "$RUN_REPORT"' EXIT
rm -f "$REPORT_DIR/regress_ci.json"

set +e
python3 tools/regress.py --binary ./build/act_infer --backend rknn \
  --model apps/act_infer/models/act_fp16.rknn --core 3 --jobs 3 \
  --require-full --batch \
  --out "$RUN_REPORT"
regress_rc=$?
set -e
if [ ! -s "$RUN_REPORT" ]; then
    echo "本次回归未生成有效报告（regress_rc=${regress_rc}），CI 判失败" >&2
    exit 1
fi

# 校验本次报告内部一致性、退出码一致性，并与已知临界帧基线比较；
# 已知 mismatch 会导致 regress 返回 1，validator 会结合报告接受该退出码。
python3 tools/validate_regress_report.py "$RUN_REPORT" \
  --require-full --regress-rc "$regress_rc" \
  --base apps/act_infer/assets/regress_rknn_fp16.json

cp -- "$RUN_REPORT" "$REPORT_DIR/regress_ci.json"
rm -f "$RUN_REPORT"
echo
echo "全部通过。报告: build/reports/regress_ci.json"
