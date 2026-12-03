#!/usr/bin/env bash
# 拉取赛题官方资产（checkpoint 与数据集元数据）。
# 仓库不包含 193 MB 的 model.pt 与 act.onnx，按本脚本生成。
#
# HF 直连在国内不可用，走 hf-mirror。
set -euo pipefail
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
MIRROR="${HF_MIRROR:-https://hf-mirror.com}"
mkdir -p "$ROOT/official_assets/train" "$ROOT/official_assets/dataset/meta"

echo "== checkpoint"
curl -L --retry 3 -C - -o "$ROOT/official_assets/train/model.pt" \
  "$MIRROR/bobodai/proj57_model/resolve/main/model.pt"

echo "== dataset meta"
for f in meta/stats.json meta/info.json; do
  curl -sSL --retry 5 --retry-delay 3 -m 60 -o "$ROOT/official_assets/dataset/$f" \
    "$MIRROR/datasets/bobodai/proj57_dataset/resolve/main/$f"
done

echo "== parquet"
mkdir -p "$ROOT/official_assets/dataset/data/chunk-000"
for i in 000 001 002 003 004 005 006; do
  curl -sSL -m 60 -o "$ROOT/official_assets/dataset/data/chunk-000/file-$i.parquet" \
    "$MIRROR/datasets/bobodai/proj57_dataset/resolve/main/data/chunk-000/file-$i.parquet"
done

echo "== frames (666)"
bash "$ROOT/tools/fetch_frames.sh"

ls -lh "$ROOT/official_assets/train/model.pt"
