#!/bin/sh
# 在 StarryOS（或任意 aarch64 Linux）内跑黄金向量自检。
#
# 由 /etc/profile.d/act_golden.sh 在首次登录时自动调用；
# 也可手工执行：  /opt/act/run_guest.sh [rknn|ort]
#
# 关键差异：StarryOS 把 NPU 注册为 /dev/dri/card1（tgoskits 的 card1.rs，
# DeviceId(0xe2,1)），而 Ubuntu 上是 card2。librknnrt 通过扫描
# /dev/dri/card%d 探测设备，因此两边都能自适应；这里只是把实际看到的
# 设备信息打印出来，便于排查。
set -u

BACKEND="${1:-rknn}"
BIN=/opt/act/act_infer
MODEL=/opt/act/model
STATS=/opt/act/stats.json
DIR=/opt/act

export LD_LIBRARY_PATH=/usr/lib:/usr/lib/aarch64-linux-gnu${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}

echo "ACT_GOLDEN_START backend=$BACKEND"
echo "kernel=$(uname -sr 2>/dev/null || echo unknown)"

if [ "$BACKEND" = "rknn" ]; then
    echo "--- NPU 设备 ---"
    ls -l /dev/dri/ 2>/dev/null || echo "  /dev/dri 不存在（rknpu 驱动未 probe？）"
    if [ -r /sys/kernel/debug/rknpu/version ]; then
        echo "  rknpu version: $(cat /sys/kernel/debug/rknpu/version 2>/dev/null)"
    fi
else
    echo "--- CPU 后端（无 NPU 依赖）---"
fi

pass=0
fail=0

for pair in frame_000000:left frame_000227:right; do
    f=${pair%%:*}
    e=${pair##*:}
    img="$DIR/${f}.jpg"
    if [ ! -f "$img" ]; then
        echo "--- $f 缺少输入 $img"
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
[ "$fail" -eq 0 ] && echo "STARRY_ACT_NPU_BOOT_OK" || echo "STARRY_ACT_NPU_BOOT_FAIL"
