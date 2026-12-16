#!/usr/bin/env bash
# 在【真板】上部署：直接在鲁班猫5 当前运行的 Linux 根分区写文件。
#
# 为什么不需要注入镜像：
#   tgoskits 的板级配置（如 board-orangepi-5-plus.toml）用
#     root=/dev/mmcblk0p2 rw init=/bin/sh
#   直接挂载板载 Linux 的根分区 —— StarryOS 与这块板上的 Linux
#   共用同一个根文件系统。因此只要文件写进本机 /opt/act，
#   从 StarryOS 一侧就能以相同路径读到（tgoskits 的 RKNN benchmark
#   也是把产物放在 /guest/... 由 Linux 侧维护）。
#
# 用法（在鲁班猫5 的 Ubuntu 里执行，需要 root）：
#   sudo bash scripts/deploy_board.sh            # 默认 rknn 后端
#   sudo bash scripts/deploy_board.sh --backend ort
#
# 前置：已构建 build/act_infer（见 README）
set -euo pipefail

ROOT="$(cd "$(dirname "$0")/.." && pwd)"
DEST="${DEST:-/opt/act}"
BACKEND="rknn"

while [ $# -gt 0 ]; do
    case "$1" in
        --backend) BACKEND="${2:?}"; shift 2 ;;
        *) echo "未知参数: $1" >&2; exit 2 ;;
    esac
done

if [ "$(id -u)" -ne 0 ]; then
    echo "需要 root（写 /opt/act 与 /usr/lib）：sudo bash $0 $*" >&2
    exit 1
fi

[ -d "$DEST" ] || mkdir -p "$DEST"

BIN="$ROOT/build/act_infer"
STATS="$ROOT/apps/act_infer/assets/stats.json"
GOLDEN="$ROOT/apps/act_infer/assets"
GUEST="$ROOT/scripts/guest"
RKNN_LIB="$ROOT/apps/act_infer/third_party/rknpu2/librknnrt.so"
ORT_LIB="$ROOT/third_party/onnxruntime/lib/aarch64/libonnxruntime.so.1.31.1"

need=("$BIN" "$STATS" "$GOLDEN/frame_000000.jpg" "$GOLDEN/frame_000227.jpg" \
      "$GUEST/run_guest.sh" "$GUEST/act_golden.sh")
case "$BACKEND" in
    rknn) MODEL="$ROOT/apps/act_infer/models/act_fp16.rknn"; need+=("$MODEL" "$RKNN_LIB" "$ORT_LIB") ;;
    ort)  MODEL="$ROOT/apps/act_infer/models/act.onnx";      need+=("$MODEL" "$RKNN_LIB" "$ORT_LIB") ;;
    *) echo "--backend 只支持 ort 或 rknn" >&2; exit 2 ;;
esac

for f in "${need[@]}"; do
    [ -f "$f" ] || { echo "缺少 $f，先按 README 构建/生成" >&2; exit 1; }
done

echo "== 部署到 $DEST（backend=$BACKEND）"
install -m 0755 "$BIN"   "$DEST/act_infer"
install -m 0644 "$MODEL" "$DEST/model"
install -m 0644 "$STATS" "$DEST/stats.json"
install -m 0755 "$GUEST/run_guest.sh" "$DEST/run_guest.sh"
install -m 0644 "$GOLDEN/frame_000000.jpg" "$DEST/frame_000000.jpg"
install -m 0644 "$GOLDEN/frame_000227.jpg" "$DEST/frame_000227.jpg"
# 渲染开机 hook 的后端与实际安装目录，兼容自定义 DEST（M16），
# 同时替换 @ACT_BACKEND@ 占位（此前直接 install 会残留占位符）。
sed "s|@ACT_BACKEND@|$BACKEND|g; s|/opt/act|$DEST|g" \
    "$GUEST/act_golden.sh" > /etc/profile.d/act_golden.sh
chmod 0755 /etc/profile.d/act_golden.sh

# act_infer 双后端编译，两个 .so 都是 NEEDED，缺一即无法启动。
# 运行库安装到应用私有目录 $DEST/lib，不覆盖 /usr/lib 全局共享库；
# 由 run_guest.sh 通过 LD_LIBRARY_PATH 加载，避免污染系统其他程序。
mkdir -p "$DEST/lib"
install -m 0644 "$RKNN_LIB" "$DEST/lib/librknnrt.so"
install -m 0644 "$ORT_LIB"  "$DEST/lib/libonnxruntime.so.1"
ldconfig 2>/dev/null || true

# 本机先自检（与 StarryOS 内跑的是同一份程序、同一批输入）
echo "== 本机 Linux 侧自检"
set +e
selfcheck_out="$("$DEST/run_guest.sh" "$BACKEND" 2>&1)"
selfcheck_rc=$?
set -e
printf '%s\n' "$selfcheck_out" | tail -8
# 不能依赖管道退出码：显式校验真实退出码与黄金判定标记
if [ "$selfcheck_rc" -ne 0 ] || ! printf '%s' "$selfcheck_out" | grep -q "ACT_GOLDEN_RESULT pass=2 fail=0"; then
    echo "本机自检未通过（退出码 $selfcheck_rc），部署中止" >&2
    exit 1
fi

cat <<EOF

部署完成。文件位于 $DEST，StarryOS 以相同路径可见（共用根分区）。

经 U-Boot 启动 StarryOS 后，在串口 shell 执行：
  export LD_LIBRARY_PATH=/usr/lib
  $DEST/run_guest.sh $BACKEND

预期：ACT_GOLDEN_RESULT pass=2 fail=0 与 STARRY_ACT_NPU_BOOT_OK
EOF
