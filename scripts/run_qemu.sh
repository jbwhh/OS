#!/usr/bin/env bash
# Task 3 runner: boot StarryOS aarch64 in QEMU and assert the golden vectors.
#
# Boots the kernel built by scripts/setup_starryos.sh against an injected rootfs,
# waits for the self-check to report, then exits 0 only if both frames match.
#
# Usage:
#   bash scripts/run_qemu.sh [--work-dir DIR] [--rootfs IMG] [--timeout SEC]
#                            [--smp N] [--keep-log]
#
# Exit codes:
#   0  pass=2 fail=0
#   1  golden vectors failed inside the guest
#   2  setup problem (missing kernel/rootfs, QEMU not found)
#   3  timeout without a result
#
# Notes
#   - TCG is used on purpose. With -enable-kvm the NVMe controller fails to
#     start on this board ("failed to start IRQ-driven block controller nvme: Io")
#     and the guest panics with no working init.
#   - Expect ~17-25 s per inference under TCG. 2 frames x 3 iterations plus
#     model load is roughly 5 minutes wall clock.
set -uo pipefail

WORK="${TGOSKITS_DIR:-$HOME/tgoskits}"
ROOTFS=""
TIMEOUT=1800
SMP=2
KEEP_LOG=0
QEMU_DATADIR="${QEMU_DATADIR:-}"

while [ $# -gt 0 ]; do
    case "$1" in
        --work-dir) WORK="${2:?}"; shift 2 ;;
        --rootfs)   ROOTFS="${2:?}"; shift 2 ;;
        --timeout)  TIMEOUT="${2:?}"; shift 2 ;;
        --smp)      SMP="${2:?}"; shift 2 ;;
        --datadir)  QEMU_DATADIR="${2:?}"; shift 2 ;;
        --keep-log) KEEP_LOG=1; shift ;;
        -h|--help)  sed -n '2,25p' "$0"; exit 0 ;;
        *) echo "unknown argument: $1" >&2; exit 2 ;;
    esac
done

die() { printf 'ERROR: %s\n' "$*" >&2; exit 2; }

KERNEL="$WORK/target/aarch64-unknown-none-softfloat/release/starryos.bin"
INITRD="$WORK/target/aarch64-unknown-none-softfloat/release/starryos.initramfs.cpio"
[ -n "$ROOTFS" ] || ROOTFS="$WORK/target/axbuild/rootfs/rootfs-aarch64-debian.img"

[ -f "$KERNEL" ] || die "kernel not found: $KERNEL
Run scripts/setup_starryos.sh first."
[ -f "$ROOTFS" ] || die "rootfs not found: $ROOTFS
Run scripts/setup_starryos.sh, then scripts/inject_rootfs.sh."
command -v qemu-system-aarch64 >/dev/null || die "qemu-system-aarch64 not found"

# Locate QEMU's firmware/ROM data directory. A distro package puts it where
# QEMU finds it automatically; a manually unpacked QEMU (or a shell wrapper
# around one) does not, and you get:
#   qemu-system-aarch64: -device virtio-net-pci: failed to find romfile "efi-virtio.rom"
# So: walk the candidates and use the first that actually contains the ROM.
find_qemu_datadir() {
    if [ -n "$QEMU_DATADIR" ]; then
        printf '%s' "$QEMU_DATADIR"
        return
    fi
    local cands=()
    # paths QEMU itself reports as its compiled-in search list
    while IFS= read -r line; do
        [ -n "$line" ] && cands+=("$line")
    done < <(qemu-system-aarch64 -L help 2>/dev/null || true)
    cands+=(/usr/share/qemu /usr/local/share/qemu)

    local bin; bin="$(command -v qemu-system-aarch64)"

    # If the binary is a shell wrapper (common when QEMU is unpacked from
    # packages into a private prefix), read its ROOT/dispatch variable and
    # derive the data dir from there.
    if [ -f "$bin" ] && head -c 2 "$bin" 2>/dev/null | grep -q '#!'; then
        local root
        root="$(grep -oE '^[[:space:]]*(ROOT|QEMU_ROOT|PREFIX)=[^ ]+' "$bin" 2>/dev/null \
                | head -1 | cut -d= -f2- | tr -d '"'"'" )"
        if [ -n "$root" ]; then
            cands+=("$root/usr/share/qemu" "$root/share/qemu")
        fi
    fi

    bin="$(readlink -f "$bin" 2>/dev/null || printf '%s' "$bin")"
    cands+=("$(cd "$(dirname "$bin")/../share/qemu" 2>/dev/null && pwd || true)")
    cands+=("$(cd "$(dirname "$bin")/../../../share/qemu" 2>/dev/null && pwd || true)")

    local d
    for d in "${cands[@]}"; do
        [ -n "$d" ] && [ -f "$d/efi-virtio.rom" ] && { printf '%s' "$d"; return; }
    done
}
QEMU_DATADIR="$(find_qemu_datadir)"

if [ -n "$QEMU_DATADIR" ]; then
    echo "datadir: $QEMU_DATADIR"
else
    echo "datadir: (using QEMU defaults)"
fi

LOG="$(mktemp "${TMPDIR:-/tmp}/act_task3_qemu_XXXXXXXX.log")"
echo "kernel : $KERNEL"
echo "rootfs : $ROOTFS"
echo "log    : $LOG"
echo "booting (TCG, timeout ${TIMEOUT}s)..."

QEMU_ARGS=(
    -m 1024M
    -nographic
    -cpu cortex-a53
    -device "nvme,drive=disk0,serial=tgoskits,max_ioqpairs=64,msix_qsize=65"
    -drive "id=disk0,if=none,format=raw,file=$ROOTFS"
    -device "virtio-net-pci,netdev=net0"
    -netdev "user,id=net0"
    -smp "$SMP"
    -machine virt
    -kernel "$KERNEL"
)
[ -n "$QEMU_DATADIR" ] && QEMU_ARGS=(-L "$QEMU_DATADIR" "${QEMU_ARGS[@]}")
[ -f "$INITRD" ] && QEMU_ARGS+=(-initrd "$INITRD")

# QEMU writes the guest console to stdout; we tee it and poll for the verdict so
# we can stop early instead of burning the full timeout at the shell prompt.
set +m
qemu-system-aarch64 "${QEMU_ARGS[@]}" > "$LOG" 2>&1 &
QPID=$!

verdict=""
deadline=$(( $(date +%s) + TIMEOUT ))
while kill -0 "$QPID" 2>/dev/null; do
    if grep -aq 'ACT_GOLDEN_RESULT' "$LOG" 2>/dev/null; then
        verdict="$(grep -aoE 'ACT_GOLDEN_RESULT pass=[0-9]+ fail=[0-9]+' "$LOG" | tail -1)"
        sleep 2
        break
    fi
    if grep -aqE 'ARCEOS_PANIC|panicked at|No working init found' "$LOG" 2>/dev/null; then
        verdict="PANIC"
        break
    fi
    [ "$(date +%s)" -ge "$deadline" ] && { verdict="TIMEOUT"; break; }
    sleep 3
done

# 竞态兜底：QEMU 可能在检出 ACT_GOLDEN_RESULT 的同一个 sleep(3) 窗口内
# 退出，此时轮询循环直接结束、从未提取判决，会把“日志里已有 PASS”误报
# 为“无判决退出”。进程结束后再做一次最终提取。
if [ -z "$verdict" ]; then
    if grep -aq 'ACT_GOLDEN_RESULT' "$LOG" 2>/dev/null; then
        verdict="$(grep -aoE 'ACT_GOLDEN_RESULT pass=[0-9]+ fail=[0-9]+' "$LOG" | tail -1)"
    elif grep -aqE 'ARCEOS_PANIC|panicked at|No working init found' "$LOG" 2>/dev/null; then
        verdict="PANIC"
    fi
fi

kill "$QPID" 2>/dev/null
wait "$QPID" 2>/dev/null

echo
echo "================ guest log (filtered) ================"
grep -aE 'ACT_GOLDEN_START|kernel=|NPU devices|preprocess_ms|model_load_ms|inference_ms|first_step|direction=|memory VmHWM|ACT_GOLDEN_RESULT|STARRY_ACT_' "$LOG" | tail -30
echo "======================================================"
echo

case "$verdict" in
    *"pass=2 fail=0"*)
        echo "TASK3 PASS  ($verdict)"
        rc=0 ;;
    PANIC)
        echo "TASK3 FAIL: guest panicked. See $LOG" >&2
        grep -aE 'panic|No working init' "$LOG" | tail -5 >&2
        rc=1 ;;
    TIMEOUT)
        echo "TASK3 FAIL: timeout after ${TIMEOUT}s. See $LOG" >&2
        rc=3 ;;
    "")
        echo "TASK3 FAIL: QEMU exited without a verdict. See $LOG" >&2
        rc=1 ;;
    *)
        echo "TASK3 FAIL: $verdict  (see $LOG)" >&2
        rc=1 ;;
esac

# 日志生命周期：成功且未 --keep-log 时删除；失败或 --keep-log 时保留并打印路径（L2）
if [ "$rc" = "0" ] && [ "$KEEP_LOG" = "0" ]; then
    rm -f "$LOG"
else
    echo "(log kept at $LOG)"
fi
exit "$rc"
