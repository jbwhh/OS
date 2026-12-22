#!/usr/bin/env bash
# 拉取赛题官方资产：checkpoint、数据集元数据、parquet、666 帧 JPEG。
#
# 仓库不包含 model.pt 与 act.onnx；本脚本拉取 model.pt 等资产，ONNX 由 tools/export_onnx*.py 导出。
# HF 直连在国内不可用，默认走 hf-mirror，可用 HF_MIRROR 覆盖。
#
# 用法：
#   bash scripts/fetch_assets.sh              # 全部
#   bash scripts/fetch_assets.sh --frames     # 只拉 666 帧（回归够用）
set -euo pipefail
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
MIRROR="${HF_MIRROR:-https://hf-mirror.com}"

echo "== 666 帧 JPEG -> $ROOT/apps/act_infer/assets"
bash "$ROOT/tools/fetch_frames.sh" "$ROOT/apps/act_infer/assets"

if [ "${1:-}" = "--frames" ]; then
    echo "跳过 checkpoint 与 parquet（--frames）"
    exit 0
fi

echo "== checkpoint"
mkdir -p "$ROOT/official_assets/train"
# --fail 拒绝 HTTP 错误页；先写 .part 再原子替换，避免半截文件被当作有效资产
curl -fL --show-error --retry 3 -C - -o "$ROOT/official_assets/train/model.pt.part" \
  "$MIRROR/bobodai/proj57_model/resolve/main/model.pt"
mv "$ROOT/official_assets/train/model.pt.part" "$ROOT/official_assets/train/model.pt"

echo "== dataset meta"
mkdir -p "$ROOT/official_assets/dataset/meta"
for f in meta/stats.json meta/info.json; do
  curl -fsSL --show-error --retry 5 --retry-delay 3 -m 60 \
    -o "$ROOT/official_assets/dataset/$f.part" \
    "$MIRROR/datasets/bobodai/proj57_dataset/resolve/main/$f"
  mv "$ROOT/official_assets/dataset/$f.part" "$ROOT/official_assets/dataset/$f"
done

echo "== parquet（LeRobot 原始数据；当前校准脚本尚未读取其 state，见 docs/metrics.md §4）"
mkdir -p "$ROOT/official_assets/dataset/data/chunk-000"
for i in 000 001 002 003 004 005 006; do
  curl -fsSL --show-error -m 60 \
    -o "$ROOT/official_assets/dataset/data/chunk-000/file-$i.parquet.part" \
    "$MIRROR/datasets/bobodai/proj57_dataset/resolve/main/data/chunk-000/file-$i.parquet"
  mv "$ROOT/official_assets/dataset/data/chunk-000/file-$i.parquet.part" \
     "$ROOT/official_assets/dataset/data/chunk-000/file-$i.parquet"
done

ls -lh "$ROOT/official_assets/train/model.pt"
