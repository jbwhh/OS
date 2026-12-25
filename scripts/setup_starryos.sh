#!/usr/bin/env bash
# Task 3 setup: prepare StarryOS + QEMU aarch64 + Debian rootfs from scratch.
#
# Produces a working `tgoskits` checkout with a StarryOS aarch64 kernel and a
# rootfs image, ready for scripts/run_qemu.sh.
#
# Usage:
#   bash scripts/setup_starryos.sh [--work-dir DIR] [--revision REV]
#
# Default work dir: $HOME/tgoskits. Override with --work-dir or TGOSKITS_DIR.
#
# Requirements checked up front (each with an actionable message):
#   - rustup + the toolchain pinned by rust-toolchain.toml
#   - <arch>-linux-musl-gcc   (needed even for a native build; see docs/task3.md)
#   - cargo-binutils          (provides rust-objcopy)
#   - qemu-system-aarch64
set -euo pipefail

WORK="${TGOSKITS_DIR:-$HOME/tgoskits}"
REV="a30dc89"

while [ $# -gt 0 ]; do
    case "$1" in
        --work-dir) WORK="${2:?}"; shift 2 ;;
        --revision) REV="${2:?}"; shift 2 ;;
        -h|--help) sed -n '2,20p' "$0"; exit 0 ;;
        *) echo "unknown argument: $1" >&2; exit 2 ;;
    esac
done

say()  { printf '\n== %s\n' "$*"; }
note() { printf '   %s\n' "$*"; }
die()  { printf '\nERROR: %s\n' "$*" >&2; exit 1; }

ARCH="$(uname -m)"
# musl 交叉编译器必须按“被编译架构”选择，而不是主机架构：本脚本只为
# qemu-aarch64 服务，内核构建目标恒为 aarch64-unknown-none-softfloat，
# lwprintf-rs 的 build.rs 在 target_os=="none" 时按目标架构调用
# aarch64-linux-musl-gcc。在 x86_64 主机交叉编译时，主机架构名（如
# x86_64-linux-musl-gcc）根本不会被用到；在 aarch64 原生主机上两者同名，
# 行为与旧脚本一致。
MUSL_ARCH=aarch64
case "$ARCH" in
    aarch64|arm64|x86_64|amd64|riscv64) ;;
    *) die "unsupported host arch: $ARCH" ;;
esac

say "checking prerequisites (host=$ARCH, target=aarch64)"

command -v rustup >/dev/null || command -v "$HOME/.cargo/bin/rustup" >/dev/null \
    || die "rustup not found. Install: curl --proto '=https' --tlsv1.2 -sSf https://sh.rustup.rs | sh"
RUSTUP="$(command -v rustup || echo "$HOME/.cargo/bin/rustup")"
# 前置检查容忍 rustup 位于 ~/.cargo/bin（不在 PATH），但后续 cargo 命令
# 是裸调用——必须把 cargo bin 加进 PATH，否则会以同样方式失败。
export PATH="$HOME/.cargo/bin:$PATH"
note "rustup: $($RUSTUP --version | head -1)"

MUSL_GCC="${MUSL_ARCH}-linux-musl-gcc"
if command -v "$MUSL_GCC" >/dev/null; then
    note "musl cross compiler: $(command -v "$MUSL_GCC")"
else
    cat >&2 <<EOF

ERROR: $MUSL_GCC not found.

StarryOS depends on lwprintf-rs, whose build.rs calls $MUSL_GCC
unconditionally when the target OS is "none" -- even for a native build on the
same architecture. Without it the build dies inside the lwprintf-rs build
script with a misleading "failed to execute process: gcc -print-sysroot".

Install it:
  wget -q https://musl.cc/${MUSL_ARCH}-linux-musl-cross.tgz -O /tmp/musl.tgz
  sudo tar -xzf /tmp/musl.tgz -C /opt
  export PATH=/opt/${MUSL_ARCH}-linux-musl-cross/bin:\$PATH
EOF
    exit 1
fi

command -v rust-objcopy >/dev/null \
    || note "warning: rust-objcopy not on PATH; install with: cargo install cargo-binutils"

QEMU_BIN="$(command -v qemu-system-aarch64 || true)"
[ -n "$QEMU_BIN" ] || die "qemu-system-aarch64 not found. Install: sudo apt install qemu-system-arm (Ubuntu/Debian)"
note "qemu: $QEMU_BIN ($($QEMU_BIN --version | head -1))"

say "fetching tgoskits @ $REV into $WORK"
# 本脚本会修改 tgoskits 内被 git 跟踪的 QEMU 配置文件（见下方 patch 步骤，
# 原件保存为 .orig）。重跑时该文件处于“已补丁”状态：脏检查会拒绝、checkout
# 也可能因它失败。因此重入路径先把补丁文件还原，脏检查放过 .orig 未跟踪
# 文件；其余未提交修改仍然拒绝。补丁步骤本身幂等，还原后会重新应用。
QEMU_CFG_REL="os/StarryOS/configs/qemu/qemu-aarch64.toml"
if [ -d "$WORK/.git" ]; then
    note "existing checkout, fetching"
    git -C "$WORK" checkout -- "$QEMU_CFG_REL" 2>/dev/null || true
    dirty="$(git -C "$WORK" status --porcelain | grep -v "qemu-aarch64.toml.orig" || true)"
    if [ -n "$dirty" ]; then
        printf '%s\n' "$dirty" >&2
        die "work dir $WORK 有未提交修改，请先清理（固定 revision 需要干净工作区）"
    fi
    git -C "$WORK" fetch --quiet origin || die "git fetch failed"
    git -C "$WORK" checkout --quiet "$REV" || die "cannot checkout $REV"
else
    git clone --quiet https://github.com/rcore-os/tgoskits.git "$WORK" || die "git clone failed"
    git -C "$WORK" checkout --quiet "$REV" || die "cannot checkout $REV"
fi
note "HEAD: $(git -C "$WORK" log --oneline -1)"

say "installing the pinned rust toolchain (this can take a while)"
# channel 解析失败（上游改格式/文件缺失）必须显式失败，不能把空串直接
# 传给 rustup toolchain install。
TOOLCHAIN_CHANNEL="$(grep -oP 'channel = "\K[^"]+' "$WORK/rust-toolchain.toml" || true)"
[ -n "$TOOLCHAIN_CHANNEL" ] \
    || die "无法从 $WORK/rust-toolchain.toml 解析 channel（上游格式可能已变化）"
( cd "$WORK" && "$RUSTUP" toolchain install "$TOOLCHAIN_CHANNEL" \
    --profile minimal --component rust-src,llvm-tools,rustfmt,clippy \
    --target aarch64-unknown-none-softfloat ) || die "toolchain install failed"

say "configuring StarryOS for qemu-aarch64"
( cd "$WORK" && cargo starry defconfig qemu-aarch64 ) || die "defconfig failed"
note "wrote $WORK/tmp/axbuild/.starry.toml"

say "pulling the Debian rootfs (343 MB compressed, ~2.5 GB on disk)"
if [ -f "$WORK/target/axbuild/rootfs/rootfs-aarch64-debian.img" ]; then
    note "already present, skipping"
else
    ( cd "$WORK" && cargo xtask image pull rootfs-aarch64-debian.img ) || die "rootfs pull failed"
fi
ls -lh "$WORK/target/axbuild/rootfs/rootfs-aarch64-debian.img" 2>/dev/null | sed 's/^/   /' || true

say "patching the QEMU config"
# Two changes are needed in practice:
#   1. -m 1024M: 512M cannot hold a large ONNX model plus onnxruntime
#      (our peak RSS is ~320 MB) and the guest OOMs during model load.
#   2. -L <datadir>: only when qemu was installed to a nonstandard prefix.
#      A normal apt install needs nothing here.
QT="$WORK/os/StarryOS/configs/qemu/qemu-aarch64.toml"
python3 - "$QT" "$QEMU_BIN" <<'PY' || die "patching the QEMU config failed"
import shutil, subprocess, sys
from pathlib import Path

cfg = Path(sys.argv[1])
qemu = sys.argv[2]
src = cfg.read_text()
orig = src

if '"1024M"' not in src:
    # str.replace 是 no-op 也不报错：上游若已改掉 "512M" 字面量，旧代码仍会
    # 打印成功信息。必须断言替换真的发生，否则显式失败。
    if '"512M"' not in src:
        print('   ERROR: 配置里既没有 "1024M" 也没有 "512M"，内存补丁未应用；'
              '上游 QEMU 配置可能已改格式', file=sys.stderr)
        sys.exit(1)
    src = src.replace('"512M"', '"1024M"', 1)
    if '"1024M"' not in src:
        print('   ERROR: 内存补丁替换未生效', file=sys.stderr)
        sys.exit(1)
    print("   set -m 1024M")

# Resolve QEMU's data directory; add -L only if it is outside the default prefix
try:
    raw = subprocess.run(
        [qemu, "-L", "help"], capture_output=True, text=True, timeout=10
    ).stdout
    # 逐行取第一个绝对路径，避免多行输出被插入同一 TOML 字符串（M14）
    datadir = next((l.strip() for l in raw.splitlines() if l.strip().startswith("/")), "")
except Exception:
    datadir = ""
if datadir and datadir.startswith("/") and not datadir.startswith("/usr/share/qemu") \
        and '"-L"' not in src:
    anchor = "args = [\n"
    if anchor not in src:
        print("   ERROR: 找不到 args = [ 锚点，无法插入 -L；"
              "上游 QEMU 配置可能已改格式", file=sys.stderr)
        sys.exit(1)
    src = src.replace(anchor, f'args = [\n  "-L",\n  "{datadir}",\n', 1)
    if '"-L"' not in src:
        print("   ERROR: -L 插入未生效", file=sys.stderr)
        sys.exit(1)
    print(f"   added -L {datadir}")

if src != orig:
    shutil.copyfile(cfg, str(cfg) + ".orig")
    cfg.write_text(src)
    print(f"   patched {cfg.name} (original saved as {cfg.name}.orig)")
else:
    print("   config already suitable")
PY

say "building the StarryOS aarch64 kernel"
note "first build takes ~8-10 minutes on an 8-core RK3588"
if ( cd "$WORK" && cargo starry build ); then
    note "build ok"
else
    die "build failed -- see the error above"
fi
ls -lh "$WORK/target/aarch64-unknown-none-softfloat/release/starryos.bin" 2>/dev/null | sed 's/^/   /' || true

cat <<EOF

Setup complete.

  tgoskits : $WORK
  kernel   : $WORK/target/aarch64-unknown-none-softfloat/release/starryos.bin
  rootfs   : $WORK/target/axbuild/rootfs/rootfs-aarch64-debian.img

Next:

  # build the inference program and inject it into the rootfs
  cmake -S apps/act_infer -B build -DACT_BACKEND_ORT=ON -DACT_BACKEND_RKNN=ON
  cmake --build build -j\$(nproc)
  bash scripts/inject_rootfs.sh \\
      $WORK/target/axbuild/rootfs/rootfs-aarch64-debian.img --backend ort

  # boot and assert
  bash scripts/run_qemu.sh --work-dir $WORK
EOF
