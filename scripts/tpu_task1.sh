#!/usr/bin/env bash
# 任务一（SG2002 TPU）完整流程。需要：SG2002 开发板、TPU-MLIR 容器、cviruntime。
#
# 本仓库开发机没有 SG2002 板卡，故此脚本仅交付「可复现流程」，
# 各步骤均标注了在参考实现上验证过的预期结果。
set -euo pipefail

ROOT="$(cd "$(dirname "$0")/.." && pwd)"
WORK="${WORK:-$ROOT/build/tpu}"
mkdir -p "$WORK"

echo "== [1/4] ONNX 预处理（Conv 属性补齐 / Erf→Relu / Sin-Cos 折叠）"
python3 "$ROOT/tools/prepare_tpu_onnx.py" \
    --onnx "${ONNX:-$ROOT/build/act_4d.onnx}" --out "$WORK/act_tpu.onnx"

echo "== [2/4] model_transform.py（需要 TPU-MLIR 容器: sophgo/tpuc_dev）"
cat <<'TIP'
  # 在容器内执行（工作目录 /workspace）：
  model_transform.py \
    --model_name act_tpu \
    --model_def /workspace/build/tpu/act_tpu.onnx \
    --input_shapes '[[1,3,224,224],[1,2]]' \
    --output_names action \
    --mlir act_tpu.mlir
  # 预期：ONNX vs MLIR 最大绝对误差 ~1e-6
  # 参考实现（三输入含 latent）实测 9.54e-07 / 1.07e-06
TIP

echo "== [3/4] 量化（KL + search_qtable 逐层余弦搜索）"
cat <<'TIP'
  run_calibration.py act_tpu.mlir \
    --dataset /workspace/build/tpu/calib --input_num 128 \
    --chip cv181x --cali_method kl -o act_tpu_cali_table

  run_calibration.py act_tpu.mlir \
    --dataset /workspace/build/tpu/calib --input_num 128 \
    --chip cv181x --cali_method kl \
    --search search_qtable --fp_type BF16 \
    --expected_cos 0.995 --min_layer_cos 0.99 --max_float_layers 12 \
    -o act_tpu_cali_table --quantize_table act_tpu_mix_qtable
  # 参考实现实测：纯 INT8 cos=0.9847（不达标）→ mixed cos=0.99991

  model_deploy.py \
    --mlir act_tpu.mlir --quantize INT8 \
    --calibration_table act_tpu_cali_table \
    --quantize_table act_tpu_mix_qtable \
    --chip cv181x --tolerance 0.90,0.50 \
    --model act_tpu_mix.cvimodel
TIP

echo "== [4/4] 板端（SG2002 + StarryOS）"
cat <<'TIP'
  # 1) cvimodel 与输入 npz 放入 /usr/data/，运行 model_runner：
  /usr/bin/model_runner --model ./mix.cvimodel --input ./a.npz --count 10 --enable-timer
  # 2) 关键内核补丁（见 docs/task1.md）：
  #    - ION carveout 预留（tgoskits 里 Carveout 分支仍是 TODO）
  #    - /proc/self/fdinfo/<fd> 暴露 DMA 物理地址
  #    - mmap eager populate
  #    - 热路径日志 info! → debug!（参考实现：237ms → 84ms，fps 4.2 → 11.8）
TIP

echo "流程脚本执行完毕。详见 docs/task1.md"
