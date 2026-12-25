#!/usr/bin/env bash
# 拉取赛题官方资产：checkpoint、数据集元数据、parquet、666 帧 JPEG。
#
# 仓库不包含 model.pt 与 act.onnx；本脚本拉取 model.pt 等资产，ONNX 由 tools/export_onnx*.py 导出。
# HF 直连在国内不可用，默认走 hf-mirror，可用 HF_MIRROR 覆盖（并透传给帧下载）。
#
# 用法：
#   bash scripts/fetch_assets.sh              # 全部
#   bash scripts/fetch_assets.sh --frames     # 只拉 666 帧（回归够用）
set -euo pipefail
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
MIRROR="${HF_MIRROR:-https://hf-mirror.com}"

# HF_MIRROR 覆盖必须透传给 fetch_frames.sh（它只认 FRAMES_BASE_URL），
# 否则镜像设置只影响 model.pt/parquet，666 帧仍从默认源拉取。
if [ -n "${HF_MIRROR:-}" ] && [ -z "${FRAMES_BASE_URL:-}" ]; then
    export FRAMES_BASE_URL="$MIRROR/datasets/bobodai/proj57_dataset/resolve/main/videos/observation.images.fpv/chunk-000"
fi

echo "== 666 帧 JPEG -> $ROOT/apps/act_infer/assets"
bash "$ROOT/tools/fetch_frames.sh" "$ROOT/apps/act_infer/assets"

if [ "${1:-}" = "--frames" ]; then
    echo "跳过 checkpoint 与 parquet（--frames）"
    exit 0
fi

# 带断点续传的单文件下载：
#   -f        拒绝 HTTP 错误页；先写 .part 再原子替换，避免半截文件被当作有效资产
#   -C -      断点续传。注意它与 -f 组合在“上次已下载完成但未 mv”时，服务器返回
#             416 Range Not Satisfiable，curl 以失败退出——因此先比较远端大小：
#             .part 已等长即视为完成；续传失败则清空残件整段重下一次。
download_file() {
    local url="$1" dst="$2"
    local part="${dst}.part"
    if [ -s "$dst" ]; then
        echo "已存在，跳过: $dst"
        return 0
    fi
    local remote_size
    remote_size="$(curl -fsSLI "$url" | tr -d '\r' \
        | awk 'tolower($1)=="content-length:" {print $2}' | tail -n1 || true)"
    if [ -n "$remote_size" ] && [ -f "$part" ] \
            && [ "$(wc -c < "$part" | tr -d '[:space:]')" = "$remote_size" ]; then
        echo ".part 已完整（${remote_size} 字节），无需续传: $part"
    else
        set +e
        curl -fL --show-error --retry 3 -C - -o "$part" "$url"
        rc=$?
        set -e
        if [ "$rc" -eq 0 ]; then
            :
        elif [ "$rc" -eq 22 ] || [ "$rc" -eq 33 ]; then
            # 22: HTTP >=400（典型 416 Range Not Satisfiable）
            # 33: 服务端不支持/拒绝 Range——只有这两种才是“残件不可续传”，
            #     清空整段重下；其余（18/28/56 等网络错误）保留 .part，
            #     本次失败退出，下次运行从断点继续，避免重下几百 MB。
            echo "续传被服务端拒绝（rc=$rc），清空残件整段重下: $part" >&2
            rm -f -- "$part"
            curl -fL --show-error --retry 3 -o "$part" "$url"
        else
            echo "下载失败（rc=$rc），保留 .part 待下次续传: $part" >&2
            exit "$rc"
        fi
    fi
    mv -- "$part" "$dst"
}

echo "== checkpoint"
mkdir -p "$ROOT/official_assets/train"
download_file "$MIRROR/bobodai/proj57_model/resolve/main/model.pt" \
    "$ROOT/official_assets/train/model.pt"
# 供应链：下载完成即打印 SHA-256。与 tools/common.py::load_checkpoint 的
# ACT_CHECKPOINT_SHA256 强制校验形成闭环；该摘要应与官方渠道核对。
if command -v sha256sum >/dev/null 2>&1; then
    sha256sum "$ROOT/official_assets/train/model.pt"
else
    shasum -a 256 "$ROOT/official_assets/train/model.pt"
fi

echo "== dataset meta"
mkdir -p "$ROOT/official_assets/dataset/meta"
# info.json 是硬要求（成功路径必需），失败按 set -e 中止。
curl -fsSL --show-error --retry 5 --retry-delay 3 -m 60 \
    -o "$ROOT/official_assets/dataset/meta/info.json.part" \
    "$MIRROR/datasets/bobodai/proj57_dataset/resolve/main/meta/info.json"
mv "$ROOT/official_assets/dataset/meta/info.json.part" \
   "$ROOT/official_assets/dataset/meta/info.json"
# 上游不提供 meta/stats.json（见 tools/make_stats.py 头注释：镜像上取不到时
# 用该脚本从 parquet 重建）。此前它作为硬要求出现在循环里，404 会让整个
# 脚本在 parquet 下载前中止。现降级为告警跳过，校准统计仍可重建。
if curl -fsSL --show-error --retry 5 --retry-delay 3 -m 60 \
        -o "$ROOT/official_assets/dataset/meta/stats.json.part" \
        "$MIRROR/datasets/bobodai/proj57_dataset/resolve/main/meta/stats.json"; then
    mv "$ROOT/official_assets/dataset/meta/stats.json.part" \
       "$ROOT/official_assets/dataset/meta/stats.json"
else
    echo "警告：上游没有 meta/stats.json（404 或网络失败）；" \
         "校准统计将依赖 tools/make_stats.py 从 parquet 重建" >&2
    rm -f "$ROOT/official_assets/dataset/meta/stats.json.part"
fi

echo "== parquet（LeRobot 原始数据；校准状态即来自这里的 observation.state）"
mkdir -p "$ROOT/official_assets/dataset/data/chunk-000"
# 分片名目前固定 000..006；每个分片远大于 meta/*.json，此前循环无 --retry
# 且共用 -m 60，慢镜像必然超时中断。改为独立 600s 超时 + 重试，并在循环后
# 校验分片齐全（若上游分片数变化会在此显式失败，而不是静默少拉数据）。
for i in 000 001 002 003 004 005 006; do
    if [ -s "$ROOT/official_assets/dataset/data/chunk-000/file-$i.parquet" ]; then
        continue
    fi
    curl -fsSL --show-error --retry 5 --retry-delay 3 -m 600 \
        -o "$ROOT/official_assets/dataset/data/chunk-000/file-$i.parquet.part" \
        "$MIRROR/datasets/bobodai/proj57_dataset/resolve/main/data/chunk-000/file-$i.parquet"
    mv "$ROOT/official_assets/dataset/data/chunk-000/file-$i.parquet.part" \
       "$ROOT/official_assets/dataset/data/chunk-000/file-$i.parquet"
done
for i in 000 001 002 003 004 005 006; do
    f="$ROOT/official_assets/dataset/data/chunk-000/file-$i.parquet"
    [ -s "$f" ] || { echo "parquet 分片缺失或为空: $f" >&2; exit 1; }
done

ls -lh "$ROOT/official_assets/train/model.pt"
