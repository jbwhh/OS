#!/usr/bin/env bash
# 把 act_infer、模型、运行库注入 StarryOS 的 rootfs 镜像，并注册开机自检。
#
# 用法:
#   scripts/inject_rootfs.sh <rootfs.img> [--backend ort|rknn] [--force]
#
# 默认 --backend rknn（任务二：StarryOS + RKNN + rknpu 驱动）。
# --backend ort 注入 act.onnx + libonnxruntime.so（任务三的 CPU 路径）。
#
# 注入的是 JPEG 原图，预处理在板端完成（评分要求）。
set -euo pipefail

ROOT="$(cd "$(dirname "$0")/.." && pwd)"
IMG="${1:?用法: inject_rootfs.sh <rootfs.img> [--backend ort|rknn] [--force]}"
shift || true

BACKEND="rknn"
FORCE=""
while [ $# -gt 0 ]; do
    case "$1" in
        --backend) BACKEND="${2:?}"; shift 2 ;;
        --force)   FORCE=1; shift ;;
        *) echo "未知参数: $1" >&2; exit 2 ;;
    esac
done

[ -f "$IMG" ] || { echo "找不到 rootfs 镜像: $IMG" >&2; exit 1; }
command -v debugfs >/dev/null || { echo "需要 e2fsprogs 的 debugfs" >&2; exit 1; }

BIN="$ROOT/build/act_infer"
STATS="$ROOT/assets/stats.json"
GOLDEN_DIR="$ROOT/assets"
HOST_DIR="$ROOT/scripts/guest"
RKNN_LIB="$ROOT/act_infer/third_party/rknpu2/librknnrt.so"
ORT_LIB="$ROOT/third_party/onnxruntime/lib/aarch64/libonnxruntime.so.1.31.1"

need=("$BIN" "$STATS" "$GOLDEN_DIR/frame_000000.jpg" "$GOLDEN_DIR/frame_000227.jpg" \
      "$HOST_DIR/run_guest.sh" "$HOST_DIR/act_golden.sh")
case "$BACKEND" in
    rknn) MODEL="$ROOT/models/act_fp16.rknn"; need+=("$MODEL" "$RKNN_LIB" "$ORT_LIB") ;;
    ort)  MODEL="$ROOT/models/act.onnx";      need+=("$MODEL" "$RKNN_LIB" "$ORT_LIB") ;;
    *) echo "--backend 只支持 ort 或 rknn" >&2; exit 2 ;;
esac

missing=()
for f in "${need[@]}"; do [ -f "$f" ] || missing+=("$f"); done
if [ ${#missing[@]} -gt 0 ]; then
    echo "缺少以下文件：" >&2
    printf '  %s\n' "${missing[@]}" >&2
    cat >&2 <<EOF

先完成构建：
  cmake -S act_infer -B build -DACT_BACKEND_ORT=ON -DACT_BACKEND_RKNN=ON
  cmake --build build -j\$(nproc)

仓库自带 models/act_fp16.rknn，任务二用 --backend rknn 即可。
任务三的 models/act.onnx（194 MB）不入库，按 README 用
scripts/fetch_assets.sh + tools/export_onnx.py 生成。
EOF
    exit 1
fi

STAGE="$(mktemp -d)"
CMDS="$(mktemp)"
trap 'rm -rf "$STAGE" "$CMDS"' EXIT

{
    cat <<'EOF'
mkdir /opt
mkdir /opt/act
mkdir /usr/lib
EOF
    # debugfs 的 write 遇到已存在文件会静默失败（只打印 "Ext2 file already
    # exists"），因此每次注入都先无条件删除目标文件，保证内容是最新的。
    for g in /opt/act/act_infer /opt/act/model /opt/act/stats.json \
             /opt/act/run_guest.sh /opt/act/frame_000000.jpg \
             /opt/act/frame_000227.jpg /usr/lib/librknnrt.so \
             /usr/lib/libonnxruntime.so.1 /etc/profile.d/act_golden.sh; do
        echo "rm $g" >> "$CMDS"
    done
    # --force 额外清理历史版本遗留的文件
    if [ -n "$FORCE" ]; then
        { echo "rm /opt/act/act.onnx"; echo "rm /opt/act/inputs"; } >> "$CMDS"
    fi
} >> "$CMDS"

stage() {  # stage <host-path> <guest-path> [exec]
    local name
    name="$(basename "$2")"
    cp -- "$1" "$STAGE/$name"
    echo "write $STAGE/$name $2" >> "$CMDS"
    if [ "${3:-}" = "exec" ]; then
        echo "sif $2 mode 0100755" >> "$CMDS"
    else
        echo "sif $2 mode 0100644" >> "$CMDS"
    fi
}

stage "$BIN"    /opt/act/act_infer exec
stage "$MODEL"  /opt/act/model
stage "$STATS"  /opt/act/stats.json
stage "$HOST_DIR/run_guest.sh" /opt/act/run_guest.sh exec
stage "$GOLDEN_DIR/frame_000000.jpg" /opt/act/frame_000000.jpg
stage "$GOLDEN_DIR/frame_000227.jpg" /opt/act/frame_000227.jpg
# hook 的后端在安装时确定：把模板里的 @ACT_BACKEND@ 替换掉
sed "s/@ACT_BACKEND@/$BACKEND/" "$HOST_DIR/act_golden.sh" > "$STAGE/act_golden.sh"
echo "write $STAGE/act_golden.sh /etc/profile.d/act_golden.sh" >> "$CMDS"
echo "sif /etc/profile.d/act_golden.sh mode 0100755" >> "$CMDS"

# act_infer 是双后端编译，动态链接同时依赖两个库：
#   readelf -d 显示 NEEDED 含 libonnxruntime.so.1 与 librknnrt.so
# 因此无论选哪个后端，两个 .so 都必须存在，否则加载器直接报
# "error while loading shared libraries"。
stage "$RKNN_LIB" /usr/lib/librknnrt.so
stage "$ORT_LIB"  /usr/lib/libonnxruntime.so.1

echo "== 写入 $IMG（backend=$BACKEND）"
debugfs -w -f "$CMDS" "$IMG" 2>&1 | grep -viE '^debugfs [0-9]' || true

echo "== 校验 /opt/act"
debugfs -R "ls -l /opt/act" "$IMG" 2>/dev/null | sed 's/^/  /' || true

cat <<EOF

完成。在 StarryOS 串口 shell 执行：
  export LD_LIBRARY_PATH=/usr/lib
  /opt/act/run_guest.sh

或等首次登录自动触发（/etc/profile.d/act_golden.sh）。
预期输出：ACT_GOLDEN_RESULT pass=2 fail=0
EOF
