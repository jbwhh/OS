#!/usr/bin/env bash
# 把 ACT ONNX 转成 SG2002（cv181x）的 BF16 cvimodel。
#
# 用法:
#   bash scripts/tpu_convert.sh [ONNX] [输出目录]
# 默认:
#   ONNX     build/act_4d.onnx     （tools/export_onnx4d.py 生成，4D 输入）
#   输出目录 build/tpu
#
# 依赖:
#   - docker
#   - x86_64 主机；aarch64 主机需 qemu-user-static + binfmt（见 tools/tpuc/Dockerfile）
#
# 说明:
#   - 必须保留 GELU。实测把 GELU 改成 ReLU 会让 frame_000227 的方向判反，
#     TPU-MLIR 1.31 原生支持 top.GELU，不需要也不应该做这个改写。
#   - BF16 不需要校准集，转换一次约几分钟（qemu 模拟下更久）。
set -euo pipefail

ROOT="$(cd "$(dirname "$0")/.." && pwd)"
ONNX="${1:-$ROOT/build/act_4d.onnx}"
OUT_DIR="${2:-$ROOT/build/tpu}"
IMAGE="${TPUC_IMAGE:-proj57-tpuc:1.31}"
PLATFORM="${TPUC_PLATFORM:-linux/amd64}"
BASE_IMAGE="${TPUC_BASE_IMAGE:-ubuntu:22.04}"

die() { printf 'ERROR: %s\n' "$*" >&2; exit 1; }

command -v docker >/dev/null || die "docker not found"
docker info >/dev/null 2>&1 || die "docker 不可用（当前 shell 可能没有 docker 组）
执行 newgrp docker 或重新登录后重试"
[ -f "$ONNX" ] || die "ONNX not found: $ONNX
先用 tools/export_onnx4d.py 生成 4D ONNX（见 docs/task1.md）"

mkdir -p "$OUT_DIR"

# aarch64 主机需要 binfmt 才能跑 amd64 镜像
if [ "$(uname -m)" != "x86_64" ]; then
    [ -e /proc/sys/fs/binfmt_misc/qemu-x86_64 ] || die "missing binfmt qemu-x86_64
安装: sudo apt install qemu-user-static binfmt-support"
fi

if ! docker image inspect "$IMAGE" >/dev/null 2>&1; then
    echo "==> building $IMAGE (first time only)"
    docker build --platform "$PLATFORM" \
        --build-arg BASE_IMAGE="$BASE_IMAGE" \
        --build-arg PIP_INDEX_URL="${PIP_INDEX_URL:-https://pypi.tuna.tsinghua.edu.cn/simple}" \
        -t "$IMAGE" "$ROOT/tools/tpuc"
fi

# 容器只挂载仓库根，路径必须在仓库内
ONNX="$(realpath "$ONNX")"
OUT_DIR="$(realpath -m "$OUT_DIR")"
case "$ONNX" in "$ROOT"/*) ;; *) die "ONNX 必须位于仓库内（只挂载 ${ROOT}）: $ONNX" ;; esac
case "$OUT_DIR" in "$ROOT"/*) ;; *) die "输出目录必须位于仓库内（只挂载 ${ROOT}）: $OUT_DIR" ;; esac

# 容器内路径（仓库根挂到 /proj）
rel_onnx="$(python3 -c 'import os,sys; print(os.path.relpath(sys.argv[1], sys.argv[2]))' "$ONNX" "$ROOT")"
rel_out="$(python3 -c 'import os,sys; print(os.path.relpath(sys.argv[1], sys.argv[2]))' "$OUT_DIR" "$ROOT")"

# 路径通过环境变量传入，避免把 rel_onnx 直接拼进容器内 shell 源码（M17）
docker run --rm --platform "$PLATFORM" \
    -e REL_ONNX="$rel_onnx" \
    -v "$ROOT":/proj -w "/proj/$rel_out" "$IMAGE" bash -lc '
        set -e
        model_transform.py \
            --model_name act4d \
            --model_def "/proj/$REL_ONNX" \
            --input_shapes '"'"'[[1,3,224,224],[1,2]]'"'"' \
            --output_names action \
            --mlir act4d.mlir
        model_deploy.py \
            --mlir act4d.mlir \
            --quantize BF16 \
            --chip cv181x \
            --model act_bf16.cvimodel
        ls -lh act_bf16.cvimodel
    '

echo "OK: $OUT_DIR/act_bf16.cvimodel"
