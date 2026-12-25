#!/usr/bin/env bash
# 把 act_infer、模型、运行库注入 StarryOS 的 rootfs 镜像，并注册开机自检。
#
# 用法:
#   scripts/inject_rootfs.sh <rootfs.img> [--backend ort|rknn] [--force]
#
# 默认 --backend rknn（任务二：StarryOS + RKNN + rknpu 驱动）。
# --backend ort 注入 act.onnx + libonnxruntime.so（任务三的 CPU 路径）。
#
# 注入的是 JPEG 原图，预处理在板端完成（评分要求）。
set -euo pipefail

ROOT="$(cd "$(dirname "$0")/.." && pwd)"
IMG="${1:?用法: inject_rootfs.sh <rootfs.img> [--backend ort|rknn] [--force]}"
# 在副本上注入，校验通过后再原子替换，避免半更新/损坏原镜像
WORK_IMG="${IMG}.actwork"
shift || true

BACKEND="rknn"
FORCE=""
while [ $# -gt 0 ]; do
    case "$1" in
        --backend) BACKEND="${2:?}"; shift 2 ;;
        --force)   FORCE=1; shift ;;
        *) echo "未知参数: $1" >&2; exit 2 ;;
    esac
done

[ -f "$IMG" ] || { echo "找不到 rootfs 镜像: $IMG" >&2; exit 1; }
command -v debugfs >/dev/null || { echo "需要 e2fsprogs 的 debugfs" >&2; exit 1; }
# EXIT trap 必须在复制 2.5GB 工作副本之前就位：否则任何前置失败都会把
# 残留的 .actwork 副本留在磁盘上（约 2.5 GB）。三个变量必须先由本脚本
# 显式置空：若调用方导出了同名变量（如 LOG），trap 的 ${x:-} 兜底会取到
# 调用方的值并误删他人文件。
STAGE=""; CMDS=""; LOG=""
trap 'rm -rf -- "${STAGE:-}" "${CMDS:-}" "${LOG:-}" "${WORK_IMG:-}"' EXIT

BIN="$ROOT/build/act_infer"
STATS="$ROOT/apps/act_infer/assets/stats.json"
GOLDEN_DIR="$ROOT/apps/act_infer/assets"
HOST_DIR="$ROOT/scripts/guest"
RKNN_LIB="$ROOT/apps/act_infer/third_party/rknpu2/librknnrt.so"
ORT_LIB="$ROOT/third_party/onnxruntime/lib/aarch64/libonnxruntime.so.1.31.1"

need=("$BIN" "$STATS" "$GOLDEN_DIR/frame_000000.jpg" "$GOLDEN_DIR/frame_000227.jpg" \
      "$HOST_DIR/run_guest.sh" "$HOST_DIR/act_golden.sh")
case "$BACKEND" in
    rknn) MODEL="$ROOT/apps/act_infer/models/act_fp16.rknn"; need+=("$MODEL" "$RKNN_LIB" "$ORT_LIB") ;;
    ort)  MODEL="$ROOT/apps/act_infer/models/act.onnx";      need+=("$MODEL" "$RKNN_LIB" "$ORT_LIB") ;;
    *) echo "--backend 只支持 ort 或 rknn" >&2; exit 2 ;;
esac

if [ -f "${MODEL}.sha256" ]; then
    bash "$ROOT/scripts/assemble_model.sh" "$MODEL" || {
        echo "模型分块拼接/校验失败: $MODEL" >&2; exit 1; }
fi

missing=()
for f in "${need[@]}"; do [ -f "$f" ] || missing+=("$f"); done
if [ ${#missing[@]} -gt 0 ]; then
    echo "缺少以下文件：" >&2
    printf '  %s\n' "${missing[@]}" >&2
    cat >&2 <<EOF

先完成构建：
  cmake -S apps/act_infer -B build -DACT_BACKEND_ORT=ON -DACT_BACKEND_RKNN=ON
  cmake --build build -j\$(nproc)

仓库自带 apps/act_infer/models/act_fp16.rknn，任务二用 --backend rknn 即可。
任务三的 apps/act_infer/models/act.onnx（193.26 MiB）不入库，生成并放到注入路径：
  bash scripts/fetch_assets.sh && python3 tools/export_onnx.py
cp build/act.onnx apps/act_infer/models/act.onnx
EOF
    exit 1
fi

# 所有前置条件校验通过后才复制 2.5GB 工作副本（原镜像在校验通过前不变）：
# 干净克隆最常见的失败路径（缺构建产物/模型）现在不会白耗一次全量拷贝。
cp -- "$IMG" "$WORK_IMG"

STAGE="$(mktemp -d)"
CMDS="$(mktemp)"
LOG="$(mktemp)"

# debugfs 命令文件使用双引号包裹路径，避免主机/临时路径含空格时被拆成多个参数。
dq() {
    local s="$1"
    s="${s//\\/\\\\}"
    s="${s//\"/\\\"}"
    printf '"%s"' "$s"
}

{
    cat <<'EOF'
mkdir /opt
mkdir /opt/act
mkdir /usr/lib
EOF
    # debugfs 的 write 遇到已存在文件会静默失败（只打印 "Ext2 file already
    # exists"），因此每次注入都先无条件删除目标文件，保证内容是最新的。
    for g in /opt/act/act_infer /opt/act/model /opt/act/stats.json \
             /opt/act/run_guest.sh /opt/act/frame_000000.jpg \
             /opt/act/frame_000227.jpg /usr/lib/librknnrt.so \
             /usr/lib/libonnxruntime.so.1 /etc/profile.d/act_golden.sh; do
        printf 'rm %s\n' "$(dq "$g")" >> "$CMDS"
    done
    # --force 额外清理历史版本遗留的文件
    if [ -n "$FORCE" ]; then
        { printf 'rm %s\n' "$(dq /opt/act/act.onnx)";
          printf 'rm %s\n' "$(dq /opt/act/inputs)"; } >> "$CMDS"
    fi
} >> "$CMDS"

stage() {  # stage <host-path> <guest-path> [exec]
    local name
    name="$(basename "$2")"
    cp -- "$1" "$STAGE/$name"
    printf 'write %s %s\n' "$(dq "$STAGE/$name")" "$(dq "$2")" >> "$CMDS"
    if [ "${3:-}" = "exec" ]; then
        printf 'sif %s mode 0100755\n' "$(dq "$2")" >> "$CMDS"
    else
        printf 'sif %s mode 0100644\n' "$(dq "$2")" >> "$CMDS"
    fi
}

stage "$BIN"    /opt/act/act_infer exec
stage "$MODEL"  /opt/act/model
stage "$STATS"  /opt/act/stats.json
stage "$HOST_DIR/run_guest.sh" /opt/act/run_guest.sh exec
stage "$GOLDEN_DIR/frame_000000.jpg" /opt/act/frame_000000.jpg
stage "$GOLDEN_DIR/frame_000227.jpg" /opt/act/frame_000227.jpg
# hook 的后端在安装时确定：把模板里的 @ACT_BACKEND@ 替换掉
sed "s/@ACT_BACKEND@/$BACKEND/" "$HOST_DIR/act_golden.sh" > "$STAGE/act_golden.sh"
printf 'write %s %s\n' "$(dq "$STAGE/act_golden.sh")" \
    "$(dq /etc/profile.d/act_golden.sh)" >> "$CMDS"
printf 'sif %s mode 0100755\n' "$(dq /etc/profile.d/act_golden.sh)" >> "$CMDS"

# act_infer 是双后端编译，动态链接同时依赖两个库：
#   readelf -d 显示 NEEDED 含 libonnxruntime.so.1 与 librknnrt.so
# 因此无论选哪个后端，两个 .so 都必须存在，否则加载器直接报
# "error while loading shared libraries"。
stage "$RKNN_LIB" /usr/lib/librknnrt.so
stage "$ORT_LIB"  /usr/lib/libonnxruntime.so.1

echo "== 写入 ${IMG}（backend=${BACKEND}）"
# 保留 debugfs 的真实退出码；过滤版本提示不能吞掉失败状态。
set +e
debugfs -w -f "$CMDS" "$WORK_IMG" >"$LOG" 2>&1
write_rc=$?
set -e
grep -viE '^debugfs [0-9]' "$LOG" || true
if [ "$write_rc" -ne 0 ]; then
    echo "debugfs 写入失败（退出码 ${write_rc}）" >&2
    exit 1
fi
if grep -qE '^(write|do_write_internal):' "$LOG"; then
    echo "debugfs 写入过程中出现错误：" >&2
    grep -E '^(write|do_write_internal):' "$LOG" | head -5 >&2
    exit 1
fi

verify_file() {  # verify_file <guest-path> <host-staged-file>
    local guest="$1" host="$2" dumped out
    dumped="$STAGE/verify_$(basename "$guest")"
    rm -f -- "$dumped"
    # 把镜像内文件导出到临时目录，与注入源逐字节比对 SHA-256（而非仅比大小）
    # debugfs 命令内部路径同样需要引用，避免 TMPDIR 含空格时被拆成多个参数。
    if ! out="$(debugfs -R "dump $(dq "$guest") $(dq "$dumped")" "$WORK_IMG" 2>&1)"; then
        echo "校验失败: 无法读取镜像中的 $guest" >&2
        [ -n "$out" ] && printf '%s\n' "$out" | tail -3 >&2
        return 1
    fi
    if [ ! -f "$dumped" ]; then
        echo "校验失败: 镜像中缺少 $guest" >&2
        return 1
    fi
    local host_sum dumped_sum
    host_sum="$(sha256sum "$host" | awk '{print $1}')"
    dumped_sum="$(sha256sum "$dumped" | awk '{print $1}')"
    if [ "$host_sum" != "$dumped_sum" ]; then
        echo "校验失败: $guest 内容不一致（SHA-256 不匹配）" >&2
        return 1
    fi
    echo "  OK    $guest (sha256 一致)"
}

validate_image() {
    local failed=0
    verify_file /opt/act/act_infer "$STAGE/act_infer" || failed=1
    verify_file /opt/act/model "$STAGE/model" || failed=1
    verify_file /opt/act/stats.json "$STAGE/stats.json" || failed=1
    verify_file /opt/act/run_guest.sh "$STAGE/run_guest.sh" || failed=1
    verify_file /opt/act/frame_000000.jpg "$STAGE/frame_000000.jpg" || failed=1
    verify_file /opt/act/frame_000227.jpg "$STAGE/frame_000227.jpg" || failed=1
    verify_file /usr/lib/librknnrt.so "$STAGE/librknnrt.so" || failed=1
    verify_file /usr/lib/libonnxruntime.so.1 "$STAGE/libonnxruntime.so.1" || failed=1
    verify_file /etc/profile.d/act_golden.sh "$STAGE/act_golden.sh" || failed=1
    return "$failed"
}

echo "== 校验镜像内容"
if ! validate_image; then
    echo "注入校验失败，中止执行（原镜像未改动）。" >&2
    exit 1
fi
# 校验通过，原子替换原镜像（此前的所有修改都在副本上）
mv -- "$WORK_IMG" "$IMG"

cat <<EOF

完成。在 StarryOS 串口 shell 执行：
  export LD_LIBRARY_PATH=/usr/lib
  /opt/act/run_guest.sh $BACKEND

或等首次登录自动触发（/etc/profile.d/act_golden.sh）。
预期输出：ACT_GOLDEN_RESULT pass=2 fail=0 backend=$BACKEND
EOF
