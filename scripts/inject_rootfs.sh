#!/usr/bin/env bash
# 把 act_infer、模型、ORT 库、输入 bin 注入 StarryOS 的 Debian rootfs。
# 用法: inject_rootfs.sh <rootfs.img> [--force]
set -euo pipefail

ROOT="$(cd "$(dirname "$0")/.." && pwd)"
IMG="${1:?用法: inject_rootfs.sh <rootfs.img>}"
FORCE="${2:-}"

BIN="$ROOT/build/act_infer"
MODEL="$ROOT/build/act.onnx"
ORTLIB="$ROOT/third_party/onnxruntime/lib/aarch64/libonnxruntime.so.1.31.1"
INPUTS="$ROOT/build/board_inputs"
RUNNER="$ROOT/task3_ort/run_guest.sh"
HOOK="$ROOT/tools/guest_act_hook.sh"

for f in "$BIN" "$MODEL" "$ORTLIB" "$RUNNER" "$HOOK"; do
    [ -f "$f" ] || { echo "缺少 $f" >&2; exit 1; }
done

CMDS="$(mktemp)"
trap 'rm -f "$CMDS"' EXIT

debugfs_rm() {
    local path="$1"
    echo "rm $path" >> "$CMDS"
}

if [ "$FORCE" = "--force" ]; then
    debugfs_rm /opt/act/act_infer
    debugfs_rm /opt/act/act.onnx
    debugfs_rm /opt/act/run_guest.sh
    debugfs_rm /opt/act/inputs/frame_000000_image.bin
    debugfs_rm /opt/act/inputs/frame_000000_state.bin
    debugfs_rm /opt/act/inputs/frame_000227_image.bin
    debugfs_rm /opt/act/inputs/frame_000227_state.bin
    debugfs_rm /usr/lib/aarch64-linux-gnu/libonnxruntime.so.1
    debugfs_rm /etc/profile.d/act_golden.sh
fi

cat >> "$CMDS" <<EOF
mkdir /opt/act
mkdir /opt/act/inputs
write $BIN /opt/act/act_infer
sif /opt/act/act_infer mode 0100755
write $MODEL /opt/act/act.onnx
write $RUNNER /opt/act/run_guest.sh
sif /opt/act/run_guest.sh mode 0100755
write $INPUTS/frame_000000_image.bin /opt/act/inputs/frame_000000_image.bin
write $INPUTS/frame_000000_state.bin /opt/act/inputs/frame_000000_state.bin
write $INPUTS/frame_000227_image.bin /opt/act/inputs/frame_000227_image.bin
write $INPUTS/frame_000227_state.bin /opt/act/inputs/frame_000227_state.bin
write $ORTLIB /usr/lib/aarch64-linux-gnu/libonnxruntime.so.1
sif /usr/lib/aarch64-linux-gnu/libonnxruntime.so.1 mode 0100755
write $HOOK /etc/profile.d/act_golden.sh
sif /etc/profile.d/act_golden.sh mode 0100644
EOF

echo "注入到 $IMG ..."
debugfs -w -f "$CMDS" "$IMG" > /tmp/inject_rootfs.log 2>&1 || {
    echo "debugfs 失败，日志:"; tail -20 /tmp/inject_rootfs.log; exit 1
}
echo "完成。"
debugfs -R "ls -l /opt/act" "$IMG" 2>/dev/null
debugfs -R "ls -l /etc/profile.d" "$IMG" 2>/dev/null
