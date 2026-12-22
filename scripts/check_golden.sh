#!/usr/bin/env bash
# 黄金向量门禁：两帧官方标注帧的转向必须与参考一致，否则退出码非 0。
#
# 用法:
#   scripts/check_golden.sh <act_infer 路径> <backend> <model 路径>
# 例:
#   scripts/check_golden.sh ./build_ort/act_infer  ort build/act.onnx
#   scripts/check_golden.sh ./build_rknn/act_infer rknn apps/act_infer/models/act_fp16.rknn
#
# 环境变量:
#   STATS      官方 stats.json（默认 apps/act_infer/assets/stats.json）
#   ASSETS     黄金帧目录（默认 assets）
#   CORE       RKNN 核掩码（默认 3，即三核）
#   ITERS      每帧重复次数（默认 3）
set -u

ROOT="$(cd "$(dirname "$0")/.." && pwd)"
BIN="${1:?用法: check_golden.sh <bin> <backend> <model>}"
BACKEND="${2:-ort}"
MODEL="${3:?缺少 model 路径}"
STATS="${STATS:-$ROOT/apps/act_infer/assets/stats.json}"
ASSETS="${ASSETS:-$ROOT/apps/act_infer/assets}"
CORE="${CORE:-3}"
ITERS="${ITERS:-3}"
TIMEOUT="${TIMEOUT:-120}"   # 单帧推理超时秒数，超时计为 fail 而非卡死 CI

# 校验程序与待解析输出分开传递：用 -c 传程序、stdin 传 JSON，避免 here-doc 覆盖管道。
PYCHECK="$(cat <<'PY'
import json
import math
import sys

expected = sys.argv[1]
raw = sys.stdin.read()
lines = [line.strip() for line in raw.splitlines() if line.strip().startswith("{")]
if not lines:
    print("FAIL")
    sys.exit(0)
try:
    data = json.loads(
        lines[-1],
        parse_constant=lambda s: (_ for _ in ()).throw(ValueError("non-finite constant")),
    )
except Exception:
    print("FAIL")
    sys.exit(0)
if not isinstance(data, dict) or data.get("direction") != expected:
    print("FAIL")
    sys.exit(0)
fs = data.get("first_step")
if not isinstance(fs, list) or len(fs) != 3:
    print("FAIL")
    sys.exit(0)
for value in fs:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        print("FAIL")
        sys.exit(0)
    try:
        if not math.isfinite(float(value)):
            print("FAIL")
            sys.exit(0)
    except (OverflowError, ValueError):
        print("FAIL")
        sys.exit(0)
print("PASS")
PY
)"

# 分块模型自动拼接并校验 SHA-256（无 .sha256 的模型跳过）
if [ -f "${MODEL}.sha256" ]; then
    bash "$ROOT/scripts/assemble_model.sh" "$MODEL" || exit 2
fi

# 早失败并给出可执行指引，而不是等到逐帧推理才报错
if [ ! -f "$BIN" ]; then
    echo "找不到可执行文件: $BIN" >&2
    echo "先构建: cmake -S apps/act_infer -B build -DACT_BACKEND_ORT=ON -DACT_BACKEND_RKNN=ON" >&2
    echo "        cmake --build build -j\$(nproc)" >&2
    exit 2
fi
if [ ! -f "$MODEL" ]; then
    echo "找不到模型: $MODEL" >&2
    case "$MODEL" in
        *.onnx)
            cat >&2 <<'EOF'
apps/act_infer/models/act.onnx（193.26 MiB）不入库；模型生成见 README「快速运行与验证」与 docs/deploy.md §4：
  bash scripts/fetch_assets.sh
  python3 tools/freeze_reference.py --all
  python3 tools/export_onnx.py
  cp build/act.onnx apps/act_infer/models/act.onnx
任务二可用仓库自带的 apps/act_infer/models/act_fp16.rknn，无需此步。
EOF
            ;;
        *)
            echo "仓库自带 apps/act_infer/models/act_fp16.rknn；请确认路径拼写。" >&2
            ;;
    esac
    exit 2
fi

pass=0
fail=0

check() {
    frame="$1"
    expected="$2"
    out="$(timeout "$TIMEOUT" "$BIN" --backend "$BACKEND" --model "$MODEL" --stats "$STATS" \
        --image "$ASSETS/${frame}.jpg" --core "$CORE" --iters "$ITERS" --json 2>&1)"
    rc=$?
    if [ $rc -ne 0 ]; then
        echo "FAIL $frame: 推理程序退出码 $rc"
        printf '%s\n' "$out" | tail -8
        fail=$((fail + 1))
        return
    fi
    # 严格 JSON 校验：direction 匹配且 first_step 为 3 个有限数值（拒绝 NaN/Inf/bool）
    verdict="$(printf '%s' "$out" | python3 -c "$PYCHECK" "$expected" 2>/dev/null)"
    if [ "$verdict" = "PASS" ]; then
        echo "PASS $frame -> $expected"
        pass=$((pass + 1))
    else
        echo "FAIL $frame: direction/first_step 校验未过（期望 ${expected}）"
        printf '%s\n' "$out" | tail -3
        fail=$((fail + 1))
    fi
}

check frame_000000 left
check frame_000227 right

echo "----------------------------------------"
if [ "$fail" -eq 0 ]; then
    echo "GOLDEN PASS ($pass/2) backend=$BACKEND"
    exit 0
else
    echo "GOLDEN FAIL ($pass pass, $fail fail) backend=$BACKEND"
    exit 1
fi
