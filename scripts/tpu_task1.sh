#!/usr/bin/env bash
# 任务一（SG2002 TPU）一键流程：ONNX -> BF16 cvimodel。
#
# 前置：
#   - build/act_4d.onnx（tools/export_onnx4d.py 生成，4D 输入）
#   - docker；aarch64 主机还需 qemu-user-static + binfmt
#
# 重要：不要做 Erf/GELU -> ReLU 改写。TPU-MLIR 1.31 原生支持 GELU，
# 而 ReLU 近似会改变输出，实测把 frame_000227 的左右方向判反。
# 详见 docs/task1.md §4。
set -euo pipefail

ROOT="$(cd "$(dirname "$0")/.." && pwd)"
PY="${PY:-python3}"
ONNX="${ONNX:-$ROOT/build/act_4d.onnx}"
WORK="${WORK:-$ROOT/build/tpu}"
mkdir -p "$WORK"

[ -f "$ONNX" ] || {
    cat >&2 <<EOF
ERROR: $ONNX 不存在。
先生成 4D ONNX（需要官方 checkpoint）：
    bash scripts/fetch_assets.sh
    python3 tools/freeze_reference.py --all
    python3 tools/export_onnx4d.py
EOF
    exit 2
}

echo "== [1/2] 生成 model_runner 用的 npz 测试输入"
"$PY" "$ROOT/tools/make_tpu_inputs.py" \
    "$ROOT/apps/act_infer/assets/frame_000000.jpg" "$ROOT/apps/act_infer/assets/frame_000227.jpg" \
    --out-dir "$WORK"
for f in "$WORK/act_test_frame_000000.npz" "$WORK/act_test_frame_000227.npz"; do
    [ -s "$f" ] || { echo "ERROR: 缺少生成的测试输入 $f" >&2; exit 1; }
done

echo "== [2/2] ONNX -> BF16 cvimodel（TPU-MLIR 1.31, chip=cv181x）"
bash "$ROOT/scripts/tpu_convert.sh" "$ONNX" "$WORK"

cat <<EOF

完成：$WORK/act_bf16.cvimodel

板端（SG2002 / LicheeRV Nano，Buildroot 与 StarryOS 共用同一 rootfs）：

  export LD_LIBRARY_PATH=/usr/bin/lib
  model_runner \\
      --model /root/act/act_bf16.cvimodel \\
      --input /root/act/act_test_frame_000000.npz \\
      --output /root/act/out_000000.npz \\
      --count 1 --enable-timer --verbose 1

预期（实测）：86 ms/次，direction=left；frame_000227 为 right。
EOF
