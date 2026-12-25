#!/bin/sh
# Golden-vector self check inside StarryOS (or any aarch64 Linux).
#
# Called by /etc/profile.d/act_golden.sh on first login; can also be run
# by hand:  /opt/act/run_guest.sh [rknn|ort]
#
# NOTE: keep this file pure ASCII. StarryOS boots busybox ash with
# init=/bin/sh and no LANG; multi-byte UTF-8 in comments is misparsed as a
# backquote and aborts the script.
#
# Device numbering differs between systems:
#   Ubuntu  : NPU is /dev/dri/card2 (DRIVER=RKNPU)
#   StarryOS: NPU is /dev/dri/card1 (tgoskits card1.rs, DeviceId(0xe2,1))
# librknnrt probes /dev/dri/card%d by scanning, so both work; this script
# prints what it actually sees to make failures diagnosable.
set -u

BACKEND="${1:-rknn}"
# Resolve the install dir from this script's own location so the layout is
# not pinned to /opt/act (on real hardware StarryOS and Linux share the root
# filesystem, so any path works).
SELF_DIR="$(cd "$(dirname "$0")" 2>/dev/null && pwd || echo /opt/act)"
BASE="${ACT_DIR:-$SELF_DIR}"
BIN="$BASE/act_infer"
MODEL="$BASE/model"
STATS="$BASE/stats.json"
DIR="$BASE"

# BASE must be quoted: deploy_board.sh supports an arbitrary install dir
# (tests even use paths with spaces), and an unquoted expansion would
# split such paths into two entries.
export LD_LIBRARY_PATH="$BASE/lib:/usr/lib:/usr/lib/aarch64-linux-gnu:$BASE${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"

echo "ACT_GOLDEN_START backend=$BACKEND"
echo "kernel=$(uname -sr 2>/dev/null || echo unknown)"

if [ "$BACKEND" = "rknn" ]; then
    echo "--- NPU devices ---"
    ls -l /dev/dri/ 2>/dev/null || echo "  /dev/dri missing (rknpu not probed?)"
    if [ -r /sys/kernel/debug/rknpu/version ]; then
        echo "  rknpu version: $(cat /sys/kernel/debug/rknpu/version 2>/dev/null)"
    fi
else
    echo "--- CPU backend (no NPU dependency) ---"
fi

pass=0
fail=0

for pair in frame_000000:left frame_000227:right; do
    f=${pair%%:*}
    e=${pair##*:}
    img="$DIR/${f}.jpg"
    if [ ! -f "$img" ]; then
        echo "--- $f missing input $img"
        fail=$((fail + 1))
        continue
    fi
    out=$("$BIN" --backend "$BACKEND" --model "$MODEL" --stats "$STATS" \
        --image "$img" --core 3 --iters 3 2>&1)
    rc=$?
    d=$(printf '%s\n' "$out" | sed -n 's/^direction=//p' | head -1)
    echo "--- $f (expected $e)"
    printf '%s\n' "$out"
    if [ $rc -eq 0 ] && [ "$d" = "$e" ]; then
        pass=$((pass + 1))
    else
        fail=$((fail + 1))
    fi
done

echo "ACT_GOLDEN_RESULT pass=$pass fail=$fail backend=$BACKEND"
# Distinct markers so an ORT run is never mistaken for an NPU pass.
if [ "$fail" -eq 0 ]; then
    if [ "$BACKEND" = "rknn" ]; then
        echo "STARRY_ACT_NPU_BOOT_OK"
    else
        echo "STARRY_ACT_CPU_BOOT_OK"
    fi
else
    if [ "$BACKEND" = "rknn" ]; then
        echo "STARRY_ACT_NPU_BOOT_FAIL"
    else
        echo "STARRY_ACT_CPU_BOOT_FAIL"
    fi
fi
# Exit code = failed frame count (0 means all passed), for deploy/CI checks.
# Callers can also parse the ACT_GOLDEN_RESULT / BOOT_* markers above.
exit "$fail"
