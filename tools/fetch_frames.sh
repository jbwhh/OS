#!/bin/bash
# 并行下载全部 666 张数据集 JPEG（hf-mirror，约 2 KB/张）。
# 已存在且非空的文件跳过，可重复执行。
set -u
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
DST="$ROOT/official_assets/dataset/videos/observation.images.fpv/chunk-000"
BASE="https://hf-mirror.com/datasets/bobodai/proj57_dataset/resolve/main/videos/observation.images.fpv/chunk-000"
mkdir -p "$DST"
cd "$DST" || exit 1

get_one() {
  n=$1
  f=$(printf 'frame_%06d.jpg' "$n")
  [ -s "$f" ] && return 0
  curl -sSL --retry 3 --retry-delay 1 -m 60 -o "$f.part" "$BASE/$f" && mv -f "$f.part" "$f"
}
export -f get_one
export BASE
seq 0 665 | xargs -P "${JOBS:-24}" -I{} bash -c 'get_one {}'

ok=$(ls -l frame_*.jpg 2>/dev/null | awk '$5>0' | wc -l)
echo "frames=$ok/666"
du -sh .
