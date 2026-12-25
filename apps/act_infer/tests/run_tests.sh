#!/usr/bin/env bash
# 轻量主机端单元测试：不依赖 ORT/RKNN 模型或 NPU 设备。
set -euo pipefail

ROOT="$(cd "$(dirname "$0")/../../.." && pwd)"
BUILD="$(mktemp -d)"
trap 'rm -rf "$BUILD"' EXIT

CC="${CC:-cc}"
CFLAGS=(-std=c11 -O2 -Wall -Wextra -pthread -I"$ROOT/apps/act_infer/src"
        -I"$ROOT/apps/act_infer/third_party")

echo "== 编译并运行 C 核心测试"
"$CC" "${CFLAGS[@]}" \
    "$ROOT/apps/act_infer/tests/test_core.c" \
    "$ROOT/apps/act_infer/src/act_stats.c" \
    "$ROOT/apps/act_infer/src/act_preprocess.c" \
    -lm -o "$BUILD/test_core"
"$BUILD/test_core" "$ROOT/apps/act_infer/assets/stats.json"

if pkg-config --exists libjpeg 2>/dev/null || [ -f /usr/include/jpeglib.h ]; then
    echo "== 编译并运行 libjpeg 解码后端测试"
    "$CC" "${CFLAGS[@]}" -DACT_USE_LIBJPEG=1 \
        "$ROOT/apps/act_infer/tests/test_libjpeg_backend.c" \
        "$ROOT/apps/act_infer/src/act_preprocess.c" \
        -lm -ljpeg -o "$BUILD/test_libjpeg_backend"
    "$BUILD/test_libjpeg_backend" \
        "$ROOT/apps/act_infer/assets/frame_000000.jpg" \
        "$ROOT/apps/act_infer/assets/frame_000227.jpg"
else
    echo "== 跳过 libjpeg 后端测试（系统无 libjpeg，stb 回退路径已由 test_core 覆盖）"
fi

echo "== 编译 CLI stub 测试程序"
"$CC" "${CFLAGS[@]}" -DACT_WITH_ORT=1 \
    "$ROOT/apps/act_infer/src/act_main.c" \
    "$ROOT/apps/act_infer/src/act_preprocess.c" \
    "$ROOT/apps/act_infer/src/act_stats.c" \
    "$ROOT/apps/act_infer/tests/stub_backend.c" \
    -lm -pthread -o "$BUILD/act_infer_stub"

export ACT_INFER_BIN="$BUILD/act_infer_stub"

echo "== CLI 参数测试"
python3 "$ROOT/apps/act_infer/tests/test_cli.py" -v

echo "== 黄金向量 shell 门禁测试"
python3 "$ROOT/apps/act_infer/tests/test_check_golden.py" -v

echo "== 参考生成/导出/共享工具测试"
python3 "$ROOT/apps/act_infer/tests/test_reference_tools.py" -v

echo "== regress.py 测试"
python3 "$ROOT/apps/act_infer/tests/test_regress.py" -v

echo "== CI 报告与流程测试"
python3 "$ROOT/apps/act_infer/tests/test_ci.py" -v

echo "== inject_rootfs.sh 测试"
python3 "$ROOT/apps/act_infer/tests/test_inject_rootfs.py" -v

echo "== 板端脚本 ASCII 测试"
python3 "$ROOT/apps/act_infer/tests/test_guest_scripts.py" -v

echo "== deploy_board.sh 测试"
python3 "$ROOT/apps/act_infer/tests/test_deploy_board.py" -v

echo "== TPU 输入测试"
python3 "$ROOT/apps/act_infer/tests/test_tpu_inputs.py" -v

echo "== SG2002 输出解析脚本（npz_first.py）测试"
python3 "$ROOT/apps/act_infer/tests/test_npz_first.py" -v

echo "== 模型分块拼接测试"
python3 "$ROOT/apps/act_infer/tests/test_model_packaging.py" -v

echo "== build_rknn.py 测试"
python3 "$ROOT/apps/act_infer/tests/test_build_rknn.py" -v

echo "== 校准集生成（make_calib_dataset.py）测试"
python3 "$ROOT/apps/act_infer/tests/test_make_calib_dataset.py" -v

echo "== LayerNorm 重参数化测试"
python3 "$ROOT/apps/act_infer/tests/test_reparam_layernorm.py" -v

echo "== RKNN 混合实验评测工具测试"
python3 "$ROOT/apps/act_infer/tests/test_eval_rknn_mixed.py" -v

echo "== RKNN 编译图摘要测试"
python3 "$ROOT/apps/act_infer/tests/test_summarize_rknn_graph.py" -v

echo "== 候选模型独立构建脚本测试"
python3 "$ROOT/apps/act_infer/tests/test_build_candidate.py" -v

echo "== deploy_board 模型覆盖测试"
python3 "$ROOT/apps/act_infer/tests/test_deploy_board.py" -v
echo "== fetch_frames.sh 测试"
python3 "$ROOT/apps/act_infer/tests/test_fetch_frames.py" -v

echo "ALL HOST TESTS PASS"
