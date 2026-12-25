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
#   sudo DEST=/opt/act_candidate bash scripts/deploy_board.sh --backend rknn \
#        --model build/rknn/candidates/backbone_tail_int8/model.rknn
#
# 前置：已构建 build/act_infer（见 README）
# 可在暂存目录完成组装与自检后再切换；失败时保留原安装目录和 hook。
set -euo pipefail

ROOT="$(cd "$(dirname "$0")/.." && pwd)"
DEST="${DEST:-/opt/act}"
HOOK="${ACT_GOLDEN_HOOK:-/etc/profile.d/act_golden.sh}"
BACKEND="rknn"
MODEL_OVERRIDE=""
# 原始参数必须在解析循环 shift 之前留底：root 提示里的 "$*" 在循环后已为空。
# 存成纯字符串而不是数组：bash 3.2 在 set -u 下对空数组做 ${arr[*]:-} 展开
# 仍会报 unbound variable（:- 不救 [*]），字符串拼接收敛这个兼容坑。
ARGS_HINT="$*"
# 完成横幅的预期标记因后端而异：run_guest.sh 对 rknn 发
# STARRY_ACT_NPU_BOOT_OK，对 ort 发 STARRY_ACT_CPU_BOOT_OK（刻意区分，
# 避免 ORT 自检被当成 NPU 通过）。横幅必须跟随实际后端。
BOOT_OK_MARKER="STARRY_ACT_NPU_BOOT_OK"

while [ $# -gt 0 ]; do
    case "$1" in
        --backend) BACKEND="${2:?}"; shift 2 ;;
        --model) MODEL_OVERRIDE="${2:?}"; shift 2 ;;
        *) echo "未知参数: $1" >&2; exit 2 ;;
    esac
done
case "$BACKEND" in
    rknn) BOOT_OK_MARKER="STARRY_ACT_NPU_BOOT_OK" ;;
    ort)  BOOT_OK_MARKER="STARRY_ACT_CPU_BOOT_OK" ;;
esac

if [ "$(id -u)" -ne 0 ] && { [ "$DEST" = "/opt/act" ] || [ "$HOOK" = "/etc/profile.d/act_golden.sh" ]; }; then
    echo "需要 root（写 /opt/act 与 /etc/profile.d）：sudo bash $0 ${ARGS_HINT:-（无参数）}" >&2
    exit 1
fi

BIN="$ROOT/build/act_infer"
STATS="$ROOT/apps/act_infer/assets/stats.json"
GOLDEN="$ROOT/apps/act_infer/assets"
GUEST="$ROOT/scripts/guest"
RKNN_LIB="$ROOT/apps/act_infer/third_party/rknpu2/librknnrt.so"
ORT_LIB="$ROOT/third_party/onnxruntime/lib/aarch64/libonnxruntime.so.1.31.1"

need=("$BIN" "$STATS" "$GOLDEN/frame_000000.jpg" "$GOLDEN/frame_000227.jpg" \
      "$GUEST/run_guest.sh" "$GUEST/act_golden.sh")
case "$BACKEND" in
    rknn) MODEL="${MODEL_OVERRIDE:-$ROOT/apps/act_infer/models/act_fp16.rknn}"; need+=("$MODEL" "$RKNN_LIB" "$ORT_LIB") ;;
    ort)  MODEL="${MODEL_OVERRIDE:-$ROOT/apps/act_infer/models/act.onnx}";      need+=("$MODEL" "$RKNN_LIB" "$ORT_LIB") ;;
    *) echo "--backend 只支持 ort 或 rknn" >&2; exit 2 ;;
esac

if [ -f "${MODEL}.sha256" ]; then
    bash "$ROOT/scripts/assemble_model.sh" "$MODEL" || {
        echo "模型分块拼接/校验失败: $MODEL" >&2; exit 1; }
fi

for f in "${need[@]}"; do
    [ -f "$f" ] || { echo "缺少 ${f}，先按 README 构建/生成" >&2; exit 1; }
done

DEST_PARENT="$(dirname -- "$DEST")"
HOOK_DIR="$(dirname -- "$HOOK")"
mkdir -p -- "$DEST_PARENT"
STAGE="$(mktemp -d "$DEST_PARENT/.act_stage.XXXXXX")"
HOOK_STAGE="$(mktemp "${TMPDIR:-/tmp}/act_golden_stage.XXXXXX")"
HOOK_TMP=""
BACKUP=""
DEST_SWITCHED=0

cleanup() {
    [ -n "${STAGE:-}" ] && rm -rf -- "$STAGE" 2>/dev/null || true
    [ -n "${HOOK_STAGE:-}" ] && rm -f -- "$HOOK_STAGE" 2>/dev/null || true
    [ -n "${HOOK_TMP:-}" ] && rm -f -- "$HOOK_TMP" 2>/dev/null || true
}
trap cleanup EXIT

finalize_failure() {
    echo "$1" >&2
    if [ "$DEST_SWITCHED" -eq 1 ]; then
        rm -rf -- "$DEST" 2>/dev/null || true
        if [ -n "$BACKUP" ] && [ -e "$BACKUP" ]; then
            mv -- "$BACKUP" "$DEST" 2>/dev/null || true
            BACKUP=""
        fi
        DEST_SWITCHED=0
    fi
    exit 1
}

echo "== 在暂存目录组装（backend=$BACKEND, stage=${STAGE}）"
install -m 0755 "$BIN"   "$STAGE/act_infer"
install -m 0644 "$MODEL" "$STAGE/model"
install -m 0644 "$STATS" "$STAGE/stats.json"
install -m 0755 "$GUEST/run_guest.sh" "$STAGE/run_guest.sh"
install -m 0644 "$GOLDEN/frame_000000.jpg" "$STAGE/frame_000000.jpg"
install -m 0644 "$GOLDEN/frame_000227.jpg" "$STAGE/frame_000227.jpg"
mkdir -p -- "$STAGE/lib"
install -m 0644 "$RKNN_LIB" "$STAGE/lib/librknnrt.so"
install -m 0644 "$ORT_LIB"  "$STAGE/lib/libonnxruntime.so.1"

# 渲染开机 hook 的后端与实际安装目录，兼容自定义 DEST（M16）；先写入暂存文件。
sed "s|@ACT_BACKEND@|$BACKEND|g; s|/opt/act|$DEST|g" \
    "$GUEST/act_golden.sh" > "$HOOK_STAGE"
chmod 0755 "$HOOK_STAGE"

# 在暂存目录先自检（与 StarryOS 内跑的是同一份程序、同一批输入）
echo "== 本机 Linux 侧自检（暂存目录）"
set +e
selfcheck_out="$("$STAGE/run_guest.sh" "$BACKEND" 2>&1)"
selfcheck_rc=$?
set -e
printf '%s\n' "$selfcheck_out" | tail -8
if [ "$selfcheck_rc" -ne 0 ] || ! printf '%s' "$selfcheck_out" | grep -q "ACT_GOLDEN_RESULT pass=2 fail=0"; then
    echo "本机自检未通过（退出码 ${selfcheck_rc}），部署中止；原安装与 hook 未改动" >&2
    exit 1
fi

# 暂存目录自检通过后才切换安装目录；旧目录先移开作备份。
if [ -e "$DEST" ]; then
    BACKUP="${DEST}.backup.$$"
    rm -rf -- "$BACKUP"
    if ! mv -- "$DEST" "$BACKUP"; then
        finalize_failure "备份旧安装目录失败，部署中止"
    fi
fi
if ! mv -- "$STAGE" "$DEST"; then
    if [ -n "$BACKUP" ] && [ -e "$BACKUP" ]; then
        mv -- "$BACKUP" "$DEST" 2>/dev/null || true
    fi
    finalize_failure "切换安装目录失败，已恢复原版本"
fi
STAGE=""
DEST_SWITCHED=1

if [ -d "$HOOK" ]; then
    finalize_failure "hook 路径是目录，无法写入：${HOOK}（已恢复原安装）"
fi
if ! mkdir -p -- "$HOOK_DIR"; then
    finalize_failure "无法创建 hook 目录 ${HOOK_DIR}（已恢复原安装）"
fi
if ! HOOK_TMP="$(mktemp "$HOOK_DIR/.act_golden.XXXXXX")"; then
    finalize_failure "无法在 $HOOK_DIR 创建临时 hook（已恢复原安装）"
fi
if ! cp -- "$HOOK_STAGE" "$HOOK_TMP" || ! chmod 0755 "$HOOK_TMP" || \
   ! mv -f -- "$HOOK_TMP" "$HOOK"; then
    finalize_failure "写入 hook 失败：${HOOK}（已恢复原安装）"
fi
HOOK_TMP=""
DEST_SWITCHED=0
if [ -n "$BACKUP" ]; then
    rm -rf -- "$BACKUP" 2>/dev/null || true
    BACKUP=""
fi
ldconfig 2>/dev/null || true

cat <<EOF

部署完成。文件位于 ${DEST}，StarryOS 以相同路径可见（共用根分区）。

经 U-Boot 启动 StarryOS 后，在串口 shell 执行：
  export LD_LIBRARY_PATH=/usr/lib
  $DEST/run_guest.sh $BACKEND

预期：ACT_GOLDEN_RESULT pass=2 fail=0 与 $BOOT_OK_MARKER
EOF
