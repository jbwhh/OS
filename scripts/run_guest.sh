#!/bin/sh
# 在 StarryOS Debian rootfs 内运行黄金向量检查。
# 由 /etc/profile.d/act_golden.sh 在登录 shell 启动时调用。

export LD_LIBRARY_PATH=/usr/lib/aarch64-linux-gnu${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}
BIN=/opt/act/act_infer
MODEL=/opt/act/act.onnx
DIR=/opt/act/inputs

pass=0
fail=0

echo "ACT_GOLDEN_START"

for pair in frame_000000:left frame_000227:right; do
    f=${pair%%:*}
    e=${pair##*:}
    out=$("$BIN" --model "$MODEL" \
        --image "$DIR/${f}_image.bin" \
        --state "$DIR/${f}_state.bin" --iters 3 2>&1)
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

echo "ACT_GOLDEN_RESULT pass=$pass fail=$fail"
sync
poweroff -f
