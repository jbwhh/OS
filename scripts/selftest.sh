#!/usr/bin/env bash
# 自检：在干净克隆里应能直接跑通的路径，逐条验证。
#
# 用于防止文档写着可跑、实际在干净克隆中失败的回归
# （例如 README 曾让用户对未入库的 apps/act_infer/models/act.onnx 跑门禁）。
#
# 用法: scripts/selftest.sh [build_dir]
set -uo pipefail

ROOT="$(cd "$(dirname "$0")/.." && pwd)"
BUILD="${1:-$ROOT/build}"
cd "$ROOT" || exit 1

# 使用 mktemp 独占日志，避免并发覆盖与 /tmp 预置软链风险（M13）
RKNN_LOG="$(mktemp "${TMPDIR:-/tmp}/selftest_rknn_XXXXXXXX")"
ORT_LOG="$(mktemp "${TMPDIR:-/tmp}/selftest_ort_XXXXXXXX")"

export LD_LIBRARY_PATH="$ROOT/third_party/onnxruntime/lib/aarch64:$ROOT/apps/act_infer/third_party/rknpu2:${LD_LIBRARY_PATH:-}"

pass=0
fail=0
ok()   { printf '  OK    %s\n' "$1"; pass=$((pass+1)); }
bad()  { printf '  FAIL  %s\n' "$1"; fail=$((fail+1)); }

echo "== 仓库自检 (ROOT=$ROOT)"

if [ -f "$ROOT/apps/act_infer/models/act_fp16.rknn.sha256" ]; then
    bash "$ROOT/scripts/assemble_model.sh"         "$ROOT/apps/act_infer/models/act_fp16.rknn" >/dev/null 2>&1 || true
fi

echo "-- 必需文件"
for f in README.md LICENSE apps/act_infer/CMakeLists.txt \
         apps/act_infer/src/act_main.c apps/act_infer/src/act_preprocess.c \
         apps/act_infer/src/act_backend_ort.c apps/act_infer/src/act_backend_rknn.c \
         apps/act_infer/src/act_stats.c \
         apps/act_infer/third_party/stb_image.h \
         apps/act_infer/third_party/rknpu2/librknnrt.so \
         apps/act_infer/models/act_fp16.rknn apps/act_infer/assets/stats.json apps/act_infer/assets/reference_all.json \
         apps/act_infer/assets/frame_000000.jpg apps/act_infer/assets/frame_000227.jpg \
         scripts/check_golden.sh scripts/fetch_assets.sh \
         scripts/inject_rootfs.sh scripts/deploy_board.sh \
         scripts/setup_starryos.sh scripts/run_qemu.sh \
         scripts/tpu_convert.sh scripts/tpu_task1.sh \
         scripts/assemble_model.sh scripts/build_candidate.sh \
         scripts/ci.sh \
         tools/policies/backbone_tail_int8_rest_fp16.json \
         tools/make_tpu_inputs.py tools/tpuc/Dockerfile \
         scripts/guest/run_guest.sh scripts/guest/act_golden.sh; do
    [ -s "$f" ] && ok "$f" || bad "$f 缺失"
done

echo "-- 板端脚本必须为纯 ASCII（busybox ash 无 LANG 时 UTF-8 会崩）"
for f in scripts/guest/run_guest.sh scripts/guest/act_golden.sh; do
    n=$(python3 -c 'import sys;d=open(sys.argv[1],"rb").read();print(sum(1 for b in d if b>127))' "$f")
    [ "$n" -eq 0 ] && ok "$f 纯 ASCII" || bad "$f 含 $n 个非 ASCII 字节"
done

echo "-- shell 语法"
for f in scripts/*.sh scripts/guest/*.sh tools/fetch_frames.sh; do
    [ -f "$f" ] || continue
    bash -n "$f" 2>/dev/null && ok "$(basename "$f")" || bad "$(basename "$f") 语法"
done

echo "-- python 语法"
for f in tools/*.py; do
    python3 -m py_compile "$f" 2>/dev/null && ok "$(basename "$f")" || bad "$(basename "$f") 语法"
done

echo "-- 可执行文件"
[ -x "$BUILD/act_infer" ] && ok "$BUILD/act_infer" || bad "$BUILD/act_infer（先 cmake 构建）"

if [ -x "$BUILD/act_infer" ]; then
    echo "-- 黄金向量（NPU，仓库自带模型）"
        if bash scripts/check_golden.sh "$BUILD/act_infer" rknn \
                apps/act_infer/models/act_fp16.rknn > "$RKNN_LOG" 2>&1; then
            ok "rknn GOLDEN PASS"
        else
            bad "rknn 门禁（见 ${RKNN_LOG}）"
        fi

    echo "-- 黄金向量（CPU，模型需自行生成）"
    if [ -f apps/act_infer/models/act.onnx ]; then
        if bash scripts/check_golden.sh "$BUILD/act_infer" ort \
                apps/act_infer/models/act.onnx > "$ORT_LOG" 2>&1; then
            ok "ort GOLDEN PASS"
        else
            bad "ort 门禁（见 ${ORT_LOG}）"
        fi
    else
        # 缺模型时应给出可执行指引而非笼统失败
        # 注意：check_golden.sh 此处刻意返回 2，pipefail 下需单独取输出
        out=$(bash scripts/check_golden.sh "$BUILD/act_infer" ort apps/act_infer/models/act.onnx 2>&1 || true)
        if printf '%s\n' "$out" | grep -q '模型生成'; then
            ok "缺 act.onnx 时给出生成指引"
        else
            bad "缺 act.onnx 时没有指引"
        fi
    fi
fi

echo "----------------------------------------"
if [ "$fail" -eq 0 ]; then
    echo "SELFTEST PASS ($pass checks)"
    exit 0
fi
echo "SELFTEST FAIL ($pass pass, $fail fail)"
exit 1
