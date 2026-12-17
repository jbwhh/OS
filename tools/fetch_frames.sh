#!/bin/bash
# 并行下载全部 666 张数据集 JPEG（hf-mirror，约 2 KB/张）。
# 已存在且可解码的 JPEG 缓存跳过；损坏缓存会重新下载，HTTP 错误/坏 JPEG 非零退出。
#
# 输出目录优先级：
#   1) $1 或 $ACT_FRAMES_DIR
#   2) 仓库内 apps/act_infer/assets/（门禁与回归的默认目录）
# 这样在交付仓库里直接跑 `bash tools/fetch_frames.sh` 即可。
set -uo pipefail
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
DST="${1:-${ACT_FRAMES_DIR:-$ROOT/apps/act_infer/assets}}"
BASE="${FRAMES_BASE_URL:-https://hf-mirror.com/datasets/bobodai/proj57_dataset/resolve/main/videos/observation.images.fpv/chunk-000}"
JOBS="${JOBS:-24}"
mkdir -p "$DST"
cd "$DST" || exit 1

jpeg_ok() {
  python3 -c '
import sys
from PIL import Image
try:
    with Image.open(sys.argv[1]) as im:
        if im.format != "JPEG":
            raise ValueError("not a JPEG")
        im.load()
except Exception:
    sys.exit(1)
' "$1" >/dev/null 2>&1
}

get_one() {
  n=$1
  f=$(printf 'frame_%06d.jpg' "$n")
  tmp="${f}.part.$$"
  if [ -f "$f" ]; then
    if [ -s "$f" ] && jpeg_ok "$f"; then
      return 0
    fi
    echo "缓存损坏，重新下载: $f" >&2
    rm -f -- "$f"
  fi
  rm -f -- "$tmp"
  if ! curl -fsSL --retry 3 --retry-delay 1 -m 60 -o "$tmp" "$BASE/$f"; then
    echo "下载失败: $f" >&2
    rm -f -- "$tmp"
    return 1
  fi
  if [ ! -s "$tmp" ] || ! jpeg_ok "$tmp"; then
    echo "JPEG 校验失败: $f" >&2
    rm -f -- "$tmp"
    return 1
  fi
  mv -f -- "$tmp" "$f"
}

export -f get_one jpeg_ok
export BASE

if ! seq 0 665 | xargs -P "$JOBS" -I{} bash -c 'get_one {}'; then
  echo "存在下载或 JPEG 校验失败的任务，停止发布" >&2
  exit 1
fi

ok=$(ls -l frame_*.jpg 2>/dev/null | awk '$5>0' | wc -l)
echo "frames=$ok/666 in $DST"
# 校验 0-665 文件名齐全，缺帧则非零退出，避免不完整数据集被当作全集
missing=0
for n in $(seq 0 665); do
  f=$(printf 'frame_%06d.jpg' "$n")
  [ -s "$f" ] || { echo "缺帧: $f" >&2; missing=$((missing+1)); }
done
if [ "$missing" -gt 0 ]; then
  echo "共缺 $missing 帧，下载不完整" >&2
  exit 1
fi
du -sh .
