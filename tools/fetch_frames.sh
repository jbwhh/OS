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
# DST 可能是相对路径（如 `bash tools/fetch_frames.sh frames`）：先切进目录，
# 再把 DST 覆写为绝对路径。否则后面把 "$DST" 作为参数传给 python3 时，
# 相对路径会在新 cwd 下解析成 DST/DST，批量校验必然全部 MISSING。
cd "$DST" || exit 1
DST="$(pwd)"

# 单进程批量校验 JPEG（比逐帧启动 python 快很多）；无参数时检查 0..665 全部帧。
PYCHECK="$(cat <<'PY'
import sys
from pathlib import Path
from PIL import Image

root = Path(sys.argv[1])
idxs = [int(x) for x in sys.argv[2:]]
if not idxs:
    idxs = range(666)
for n in idxs:
    f = root / f"frame_{n:06d}.jpg"
    part = root / f"frame_{n:06d}.jpg.part"
    if f.is_file() and f.stat().st_size > 0:
        src, kind = f, "cache"
    elif part.is_file() and part.stat().st_size > 0:
        src, kind = part, "temp"
    else:
        print(f"MISSING {n}")
        continue
    try:
        with Image.open(src) as im:
            if im.format != "JPEG":
                raise ValueError("not a JPEG")
            im.load()
    except Exception:
        print(f"BAD {kind} {n}")
PY
)"

fetch_one() {
  n=$1
  f=$(printf 'frame_%06d.jpg' "$n")
  [ -s "$f" ] && return 0
  tmp="${f}.part"
  rm -f -- "$tmp"
  if ! curl -fsSL --retry 3 --retry-delay 1 -m 60 -o "$tmp" "$BASE/$f"; then
    echo "下载失败: $f" >&2
    rm -f -- "$tmp"
    return 1
  fi
  if [ ! -s "$tmp" ]; then
    echo "JPEG 校验失败: $f" >&2
    rm -f -- "$tmp"
    return 1
  fi
}
export -f fetch_one
export BASE

cleanup_parts() {
  rm -f -- frame_*.jpg.part
}

# 读取校验输出，分类到 bad_temp / bad_cache / missing_idx 数组
parse_validation() {
  local out="$1"
  bad_temp=()
  bad_cache=()
  missing_idx=()
  local line kind rest where num
  while IFS= read -r line; do
    [ -z "$line" ] && continue
    kind=${line%% *}
    rest=${line#* }
    if [ "$kind" = "MISSING" ]; then
      missing_idx+=("$rest")
    elif [ "$kind" = "BAD" ]; then
      where=${rest%% *}
      num=${rest#* }
      if [ "$where" = "temp" ]; then
        bad_temp+=("$num")
      else
        bad_cache+=("$num")
      fi
    fi
  done <<< "$out"
}

report_bad() {
  local label="$1"; shift
  local n shown=0
  for n in "$@"; do
    if [ "$shown" -lt 5 ]; then
      printf '%s: frame_%06d.jpg\n' "$label" "$n" >&2
      shown=$((shown + 1))
    fi
  done
  if [ "$#" -gt 5 ]; then
    printf '%s: ... 共 %d 帧\n' "$label" "$#" >&2
  fi
}

rm -f -- frame_*.jpg.part

if ! seq 0 665 | xargs -P "$JOBS" -I{} bash -c 'fetch_one {}'; then
  cleanup_parts
  echo "存在下载或 JPEG 校验失败的任务，停止发布" >&2
  exit 1
fi

val_out="$(python3 -c "$PYCHECK" "$DST")"
val_rc=$?
if [ "$val_rc" -ne 0 ]; then
  cleanup_parts
  echo "JPEG 批量校验进程失败（退出码 ${val_rc}）" >&2
  exit 1
fi
parse_validation "$val_out"

if [ "${#missing_idx[@]}" -gt 0 ]; then
  report_bad "缺帧" "${missing_idx[@]}"
  cleanup_parts
  exit 1
fi
if [ "${#bad_temp[@]}" -gt 0 ]; then
  report_bad "JPEG 校验失败" "${bad_temp[@]}"
  cleanup_parts
  exit 1
fi

if [ "${#bad_cache[@]}" -gt 0 ]; then
  for n in "${bad_cache[@]}"; do
    f=$(printf 'frame_%06d.jpg' "$n")
    echo "缓存损坏，重新下载: $f" >&2
    rm -f -- "$f"
  done
  if ! printf '%s\n' "${bad_cache[@]}" |
       xargs -P "$JOBS" -I{} bash -c 'fetch_one {}'; then
    cleanup_parts
    echo "损坏缓存重新下载失败，停止发布" >&2
    exit 1
  fi
  retry_out="$(python3 -c "$PYCHECK" "$DST" "${bad_cache[@]}")"
  retry_rc=$?
  if [ "$retry_rc" -ne 0 ]; then
    cleanup_parts
    echo "JPEG 批量校验进程失败（退出码 ${retry_rc}）" >&2
    exit 1
  fi
  parse_validation "$retry_out"
  if [ "${#missing_idx[@]}" -gt 0 ]; then
    report_bad "缺帧" "${missing_idx[@]}"
    cleanup_parts
    exit 1
  fi
  if [ "${#bad_temp[@]}" -gt 0 ] || [ "${#bad_cache[@]}" -gt 0 ]; then
    if [ "${#bad_temp[@]}" -gt 0 ]; then
      report_bad "JPEG 校验失败" "${bad_temp[@]}"
    fi
    if [ "${#bad_cache[@]}" -gt 0 ]; then
      report_bad "JPEG 校验失败" "${bad_cache[@]}"
    fi
    cleanup_parts
    exit 1
  fi
fi

# 所有临时下载文件在整批校验通过后才原子发布
for n in $(seq 0 665); do
  f=$(printf 'frame_%06d.jpg' "$n")
  if [ -f "$f.part" ]; then
    mv -f -- "$f.part" "$f"
  fi
done

ok=$(ls -l frame_*.jpg 2>/dev/null | awk '$5>0' | wc -l | tr -d '[:space:]')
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
