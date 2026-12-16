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

ROOT="$(cd "$(dirname "$0")/.." && pwd)"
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
case "$ARCH" in
    aarch64|arm64) MUSL_ARCH=aarch64 ;;
    riscv64)       MUSL_ARCH=riscv64 ;;
    x86_64|amd64)  MUSL_ARCH=x86_64 ;;
    *) die "unsupported host arch: $ARCH" ;;
esac

say "checking prerequisites (host=$ARCH)"

command -v rustup >/dev/null || command -v "$HOME/.cargo/bin/rustup" >/dev/null \
    || die "rustup not found. Install: curl --proto '=https' --tlsv1.2 -sSf https://sh.rustup.rs | sh"
RUSTUP="$(command -v rustup || echo "$HOME/.cargo/bin/rustup")"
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
if [ -d "$WORK/.git" ]; then
    note "existing checkout, fetching"
    # 拒绝脏工作区，避免"固定 revision"实际携带本地未提交修改（M15）
    if [ -n "$(git -C "$WORK" status --porcelain)" ]; then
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
( cd "$WORK" && "$RUSTUP" toolchain install "$(grep -oP 'channel = "\K[^"]+' rust-toolchain.toml)" \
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
import re, shutil, subprocess, sys
from pathlib import Path

cfg = Path(sys.argv[1])
qemu = sys.argv[2]
src = cfg.read_text()
orig = src

if '"1024M"' not in src:
    src = src.replace('"512M"', '"1024M"', 1)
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
    src = src.replace('args = [\n', f'args = [\n  "-L",\n  "{datadir}",\n', 1)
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
