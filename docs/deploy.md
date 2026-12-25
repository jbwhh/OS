# 部署指南

## 1. 环境

| 项 | 版本 |
|---|---|
| 板卡 | 鲁班猫5 V2（Embedfire LubanCat-5 V2，RK3588） |
| 系统（真板） | Ubuntu 22.04.5 LTS，内核 6.1.172，aarch64 |
| 系统（QEMU） | StarryOS（tgoskits `os/StarryOS`），Debian 13 trixie rootfs |
| Rust | nightly-2026-11-13（tgoskits `rust-toolchain.toml` 指定） |
| ONNX Runtime | 1.31.1，官方 aarch64 预编译包 |
| RKNN | rknn-toolkit2 2.5.0，librknnrt 2.5.0，NPU 驱动 0.9.8 |
| QEMU | 6.2（apt 包本地解包，无需 root） |

## 2. 真板（RK3588）部署

```bash
# 1) 编译（两个后端一起编，得到单一可执行文件）
cmake -S apps/act_infer -B build -DACT_BACKEND_ORT=ON -DACT_BACKEND_RKNN=ON
cmake --build build -j8

# 2) 运行库路径
export LD_LIBRARY_PATH=$PWD/third_party/onnxruntime/lib/aarch64:$PWD/apps/act_infer/third_party/rknpu2:$LD_LIBRARY_PATH

# 3) CPU 后端
./build/act_infer --backend ort --model apps/act_infer/models/act.onnx \
  --stats apps/act_infer/assets/stats.json --image apps/act_infer/assets/frame_000000.jpg --iters 3

# 4) NPU 后端（三核）
./build/act_infer --backend rknn --model apps/act_infer/models/act_fp16.rknn \
  --stats apps/act_infer/assets/stats.json --image apps/act_infer/assets/frame_000000.jpg --core 3 --iters 3

# 5) 门禁
bash scripts/check_golden.sh ./build/act_infer rknn apps/act_infer/models/act_fp16.rknn
```

NPU 设备：`/dev/dri/card2`，驱动名 `RKNPU`，设备树节点 `/npu@fdab0000`
（`compatible = "rockchip,rk3588-rknpu"`）。运行时需要 `video` 组权限。

## 3. QEMU（StarryOS，任务三）

### 3.1 准备 rootfs 与内核

```bash
cd tgoskits
cargo starry defconfig qemu-aarch64
cargo xtask image pull rootfs-aarch64-debian.img   # 343 MB 压缩包，解压后 2.5 GB
cargo starry build
```

`os/StarryOS/configs/qemu/qemu-aarch64.toml` 需要补两项（本仓库 `scripts/` 提供生成脚本）：
- `-L <QEMU 数据目录>`，指向解包出来的 `usr/share/qemu`
- `-m 1024M`（默认 512M 在加载 194 MB 模型时会 OOM）

### 3.2 注入程序与模型

```bash
# 任务三：CPU + ORT
bash scripts/inject_rootfs.sh <rootfs.img> --backend ort

# 任务二：NPU + RKNN（真板用这个）
bash scripts/inject_rootfs.sh <rootfs.img> --backend rknn
```

注入内容（`--backend rknn`）：

```
/opt/act/act_infer            推理程序（0755）
/opt/act/model               act_fp16.rknn（97 MiB，0644）
/opt/act/stats.json          归一化参数（0644）
/opt/act/frame_000000.jpg    黄金帧原图（0644）
/opt/act/frame_000227.jpg
/opt/act/run_guest.sh        板端自检脚本（0755）
/etc/profile.d/act_golden.sh 首次登录自动触发（0755）
/usr/lib/librknnrt.so        RKNN 运行时（7.8 MiB）
```

注入的是 **JPEG 原图**，解码/缩放/归一化全部在板端完成，符合评分要求。
`--force` 会先删除同名文件再写入（debugfs 的 `write` 遇到已存在文件会失败）。

> 该脚本已在真实 Debian rootfs（2.5 GB）上实测：8 个文件全部正确注入，
> 权限与大小核对通过，无重复写入。

### 3.2.1 实测结果（StarryOS 内核内，新版 act_infer）

在 QEMU StarryOS 上跑通了**带板端 JPEG 预处理**的完整流水线
（此前只验证过主机预生成的 float32 bin）：

```
ACT_GOLDEN_START backend=ort
kernel=Linux 10.0.0              <- StarryOS 内核
--- CPU backend (no NPU dependency) ---
--- frame_000000 (expected left)
preprocess_ms=63.4               <- 板端 stb_image 解码 + PIL 兼容缩放 + 归一化
model_load_ms=45373.1
inference_ms=50743.4 (iters=3, avg=16914.5)
first_step left_vel=-0.001611 right_vel=+0.007257 gripper=+0.000000
direction=left
memory VmHWM=329328kB VmRSS=329328kB
--- frame_000227 (expected right)
first_step left_vel=+0.006096 right_vel=-0.000456 gripper=+0.000000
direction=right
ACT_GOLDEN_RESULT pass=2 fail=0 backend=ort
STARRY_ACT_CPU_BOOT_OK
```

两帧数值与 Ubuntu 上逐位一致（`-0.001611/+0.007257` 与 `+0.006096/-0.000456`），
说明 `PyTorch → ONNX → ORT → C 程序 → 板端预处理` 整条链路在 StarryOS 上等价。

> `STARRY_ACT_CPU_BOOT_OK` 与 `STARRY_ACT_NPU_BOOT_OK` 是两个不同标记，
> ORT 运行不会被误判为 NPU 通过。

### 3.2.2 QEMU 没有 NPU（预期行为）

在同一镜像上跑 `--backend rknn`：

```
kernel=Linux 10.0.0
--- NPU devices ---
total 0                                    <- /dev/dri 为空
E RKNN: failed to open rknpu module, need to insmod rknpu dirver!
[rknn] rknn_init(...) -> RKNN_ERR_FAIL (-1)
ACT_GOLDEN_RESULT pass=0 fail=2 backend=rknn
STARRY_ACT_NPU_BOOT_FAIL
```

QEMU 的 `virt` 机型不模拟 RK3588 的 NPU，`rknpu` 驱动无从 probe。
这确认了：**任务二的 NPU 部分只能在真板上验证**，
QEMU 能验证的边界是「StarryOS + CPU 后端 + 完整预处理 + 模型加载」。

### 3.3 启动

```bash
cargo starry qemu --rootfs rootfs-aarch64-debian.img --smp 2
```

**已知限制**：KVM 模式下 NVMe 中断初始化失败
（`failed to start IRQ-driven block controller nvme: Io`），必须用默认 TCG。
官方 FAQ 不设实时性指标，TCG 单次推理耗时仅用于功能确认。

**推荐使用自动断言脚本启动**（启动后自动轮询日志并在拿到结果后关闭 QEMU）：

```bash
bash scripts/run_qemu.sh --work-dir ~/tgoskits   # 通过时输出 pass=2 fail=0 并返回 0
```

### 两个阶段的实测记录（不要混用）

| 阶段 | 输入方式 | 单次推理均值 | 模型加载 | 首步输出特征 | 记录位置 |
|---|---|---|---|---|---|
| 早期离线输入阶段（历史记录） | 主机预转换 float32 | 约 25.8 s（`avg=25786.4 ms`） | 约 37 s 量级（早期记录） | `-0.001581 / +0.007236`（与 PyTorch 完全相同，因输入已由主机算好） | 本节历史记录 |
| **当前板上 JPEG 预处理（提交归档版）** | **板上 stb_image 解码 + PIL 缩放** | **17.06 s / 17.02 s**（各 3 次均值） | **44.3 s（首帧）/ 23.8 s（第二帧）** | `-0.001611 / +0.007257`、`+0.006096 / -0.000456`（与 PyTorch 差约 3e-5，方向一致） | [`apps/act_infer/assets/logs/task3_qemu_pass.log`](../apps/act_infer/assets/logs/task3_qemu_pass.log) |

提交版统一以后者归档日志为准；完整原文与逐字段表格见 [`docs/task3.md`](task3.md) §2。

## 4. 模型转换流程

```bash
# 参考生成（二选一；导出器默认读取全量参考）
# --all 会校验精确 666 帧并原子写出 apps/act_infer/assets/reference_all.json
python3 tools/freeze_reference.py --all
# 仅黄金两帧时：python3 tools/freeze_reference.py -> build/reference.json
# 这种黄金参考导出时需显式 --reference build/reference.json

# ONNX（5D，对齐官方 notebook；默认读 apps/act_infer/assets/reference_all.json）
python3 tools/export_onnx.py            # -> build/act.onnx (193.26 MiB = 202,647,626 B)
# 可选 --reference <json> / --frames-dir <dir> 覆盖参考与帧目录

# ONNX（4D，RKNN 用）
python3 tools/export_onnx4d.py          # -> build/act_4d.onnx

# 校准集（默认按帧文件名从官方 parquet 匹配真实 observation.state；需先跑 fetch_assets.sh 拉取数据；
# 若重生成校准集，需重新转换模型后再测精度，历史产物数字见 docs/metrics.md §4）
python tools/make_calib_dataset.py --count 128

# RKNN
python tools/build_rknn.py fp16   --onnx build/act_4d.onnx --out apps/act_infer/models/act_fp16.rknn
python3 tools/build_rknn.py hybrid --onnx build/act_4d.onnx --out apps/act_infer/models/act_hybrid.rknn \
                                  --calib build/rknn/calib/dataset.txt
```

> checkpoint 默认仅用 `torch.load(..., weights_only=True)` 安全加载；若旧 checkpoint
> 确需回退到 `weights_only=False`，必须先从可信渠道获得并设置
> `ACT_CHECKPOINT_SHA256=<64位sha256>`，再显式设置
> `ACT_ALLOW_UNSAFE_CHECKPOINT_LOAD=1`，否则脚本直接报错、不自动降级。

## 4.5 真板部署：不需要注入镜像

**这是与 QEMU 路径的关键区别。** tgoskits 的板级配置直接挂载板载 Linux 的根分区：

```
cmdline = 'root=/dev/mmcblk0p2 rw console=ttyS2,1500000 ...
           init=/bin/sh ...'
```

（见 `benchmarks/starry/orangepi-5-plus-uvc-rknn/board-orangepi-5-plus.toml`）

也就是说 **StarryOS 与板上运行的 Ubuntu 共用同一个根文件系统**，
文件写到 Linux 侧的 `/opt/act`，从 StarryOS 以相同路径即可读到。
上游的 RKNN benchmark 也是这个模式（产物放在 Linux 侧 `/guest/npu_demo/...` 维护）。

所以真板用：

```bash
sudo bash scripts/deploy_board.sh              # 默认 rknn
sudo bash scripts/deploy_board.sh --backend ort
```

脚本会先在安装目录旁的暂存目录组装文件与私有库，并在**本机 Linux 侧**先跑一遍自检
（与 StarryOS 内是同一份程序、同一批输入）；自检通过后才切换 `/opt/act` 并更新
profile hook，中途失败会保留/恢复原安装目录与 hook。

本机实测（鲁班猫5 的 Ubuntu，同一套布局）：

```
ACT_GOLDEN_START backend=rknn
kernel=Linux 6.1.172
--- NPU devices ---
crw-rw----+ 1 root video 226, 0 card0
crw-rw----+ 1 root video 226, 1 card1
crw-rw----+ 1 root video 226, 2 card2
direction=left
direction=right
ACT_GOLDEN_RESULT pass=2 fail=0 backend=rknn
```

> `inject_rootfs.sh`（§3.2）只用于 **QEMU**，它操作的是 `.img` 镜像文件。

## 5. 验证 B：鲁班猫5 真板启动 StarryOS + NPU

**状态：已验证通过（v1.4，2026-12-13）。** 在鲁班猫5 V2 上实测：两帧方向
left/right，`rc=0`，平均 55.7 / 51.6 ms。启动需要自定义 FIT + U-Boot 手工
命令（该 U-Boot 的 FIT `bootm` 路径有缺陷，用 `booti` 绕过），见 §5.3、§5.5。

硬件：一根 1500000 波特率的 USB-TTL 串口线，接线后执行：

```bash
# 1) 确认串口出现（接线后）
ls -l /dev/ttyUSB0
stty -F /dev/ttyUSB0 1500000

# 2) 从鲁班猫5 当前 Linux 导出它自己的设备树
sudo dtc -I fs -O dtb -o /tmp/lubancat-5.dtb /proc/device-tree
cp /tmp/lubancat-5.dtb tgoskits/os/StarryOS/configs/board/lubancat-5.dtb

# 3) 部署任务二产物（真板走 Linux 根分区，不用镜像注入）
sudo bash scripts/deploy_board.sh --backend rknn

# 4) 经 U-Boot 启动（ostool 通过串口驱动）
cd tgoskits
cargo starry defconfig lubancat-5      # 需先应用 prs/02 的板级 patch
cargo starry uboot            # 板级配置里的 cmdline 已指定 root=/dev/mmcblk0p2
```

启动成功后，串口 shell 里应看到：

```
STARRY_LUBANCAT5_BOOT_OK          # 板级 shell_check
ACT_GOLDEN_RESULT pass=2 fail=0 backend=rknn
STARRY_ACT_NPU_BOOT_OK
/dev/dri/card1                     # StarryOS 把 NPU 注册为 card1
```

手工复跑：

```bash
export LD_LIBRARY_PATH=/usr/lib
/opt/act/run_guest.sh rknn
```

### 5.1 已知差异：NPU 设备编号

| 系统 | NPU 设备节点 | 依据 |
|---|---|---|
| Ubuntu 22.04（本机实测） | `/dev/dri/card2`，`DRIVER=RKNPU` | `/sys/class/drm/card2/device/uevent` |
| StarryOS（tgoskits） | `/dev/dri/card1` | `os/StarryOS/kernel/src/pseudofs/dev/card1.rs`，`DeviceId(0xe2, 1)` |

`librknnrt` 通过扫描 `/dev/dri/card%d` 探测设备（`strings libonnxruntime` 中可见
`%s/card%d` / `%s/renderD%d`），因此两个编号都能自适应。
`run_guest.sh` 会打印实际看到的 `/dev/dri` 内容与 `rknpu` 版本，便于定位问题。

### 5.2 若 NPU probe 失败

`run_guest.sh` 在 `/dev/dri` 为空时会打印提示。此时检查：

1. 板级配置是否含 `rknpu` feature（`tmp/axbuild/config/starryos/build-*.toml`）
2. 串口 dmesg 里是否有 `rknpu` 的 probe 日志
3. DTB 的 `npu@fdab0000` 节点是否存在（`dtc -I dtb -O dts ... | grep rknpu`）
4. `/sys/kernel/debug/rknpu/version` 是否可读

### 5.3 没有第二台主机：手机 OTG + 预置 FIT

`cargo starry uboot` 需要另一台机器驱动 U-Boot。如果只有手机，可以把 FIT 预先
放到 eMMC，U-Boot 自己读，只手工敲三条命令。相关文件在 `tools/lubancat/`。

准备（在鲁班猫的 Linux 上）：

```bash
cargo starry defconfig lubancat-5 && cargo starry build
cp target/aarch64-unknown-none-softfloat/release/starryos.bin tools/lubancat/
cp os/StarryOS/configs/board/lubancat-5.dtb tools/lubancat/
( cd tools/lubancat && mkimage -f starry.its starry.fit )
sudo cp tools/lubancat/starry.fit /boot/starry.fit
gcc -static -O2 -o /tmp/starry_init tools/lubancat/starry_init.c
sudo install -m0755 /tmp/starry_init /opt/act/starry_init
```

接线：

- CH340 USB 端 → 手机 OTG
- TTL：GND→GND，TXD→板 RX，RXD→板 TX（3.3V，**1500000 8N1**）
- 板端排针丝印 `DEBUG` / `UART`

停在 U-Boot 后执行：

```
mmc list
ext4load mmc 0:2 0x52000000 /boot/starry.fit
setenv bootargs "root=/dev/mmcblk0p2 rw console=ttyS2,1500000 init=/opt/act/starry_init"
bootm 0x52000000
```

预期：

```
STARRY_TASK2_START
... direction=left ...
... direction=right ...
STARRY_TASK2_ALL_DONE
```

没有输出时先换 `console=ttyS0,1500000`；仍无输出则省略 `console=`，让 DTB 的
`/chosen/stdout-path` 决定。返回原系统：断电重启（U-Boot 默认启动 Ubuntu）。

> `starry.fit` 不带 initramfs：initramfs 的 `/init` 会 `switch_root` 到
> `/sbin/init` 并忽略 `init=`（LicheeRV Nano 上实测过）。`starry_init` 是静态
> aarch64 二进制，先跑两帧再 `reboot`，不依赖交互式 shell。

### 5.4 根因（2026-12-13 定位）

`drivers/npu/rockchip-npu/src/gem.rs` 里有一条**策略上限**，不是硬件或碎片限制：

```rust
// These are resource policy limits, not RK3588 hardware limits.
const MAX_ALLOCATION_BYTES: usize = 64 * 1024 * 1024;
...
if allocation_size > MAX_ALLOCATION_BYTES {
    return Err(RknpuError::OutOfMemory);
}
```

ACT 的 96.6 MB 模型在大小检查处就被拒成 `ENOMEM`，**根本没走到物理内存分配**。
所以调 CMA/dtb 无效。

- 底层 buddy：`MAX_ORDER = 20`（支持到 4 GB 连续块）
- owner / device 预算：256 MiB / 512 MiB
- 96.6 MB 单次分配在预算内，只需把 `MAX_ALLOCATION_BYTES` 提到 128 MiB

改完重编内核、重新打 FIT 即可。补丁见 `tools/lubancat/rknpu-alloc-cap.patch`。
若提升后仍失败，才是 dma32 低 4 GB 区碎片问题，那时再考虑 CMA 预留或 IOMMU。

### 5.5 v1.4 验收结果（2026-12-13）

FIT：`/boot/starry.fit`，11,386,088 B，md5 `c7ea6bf7cd82a16c760269ecc97be8cb`。

| 帧 | 期望 | 结果 | model_load | inference（3 iters avg） | rc |
|---|---|---|---|---|---|
| `frame_000000` | left | **left** | 3015.1 ms | 55.7 ms | 0 |
| `frame_000227` | right | **right** | 1796.4 ms | 51.6 ms | 0 |

`first_step` 与 Ubuntu 完全一致：
left 帧 `-0.001599 / +0.007373`，right 帧 `+0.006201 / -0.000391`。

- 根因：rknpu 的 `MAX_ALLOCATION_BYTES = 64 MiB` 拒绝了 96.6 MB 模型；
  提到 128 MiB 后通过（补丁 `tools/lubancat/rknpu-alloc-cap.patch`）
- 局限：该 U-Boot 的 FIT `bootm` 坏、FIT 的 dtb `/chosen` 带旧 initrd，
  必须按 §5.3 的 `booti` 流程启动
- 性能：StarryOS 比 Linux 慢（模型加载 9–16×，推理 2.4×），但数值一致

## 6. 附录：RK3588 Linux 侧 4 GB 内存约束验证（`mem=4G`）

> 适用边界：本节只约束 **Linux 启动时内核可用内存**，用于验证 Ubuntu 对照路径在 4 GB 内存环境下是否足够；它不能替代在 StarryOS 内核内采集 VmHWM/VmRSS；StarryOS 环境的内存口径以 docs/metrics.md 为准。

赛题任务二的 RK3588 平台内存为 4 GB，而本队测试机鲁班猫 5 V2 为 16 GB。为避免 16 GB 环境掩盖内存问题，Linux 侧可通过内核启动参数 `mem=4G` 限制可用普通内存（保留的 CMA 仍约 256 MB）：

```bash
# 鲁班猫5 V2 的 U-Boot 启动参数位于 uEnv 文件；先备份
sudo cp /boot/firmware/uEnv/uEnv-lubancat-5-v2.txt{,.bak}
# 在 bootargs 行末尾追加 mem=4G
sudo sed -i 's/^bootargs=.*/& mem=4G/' /boot/firmware/uEnv/uEnv-lubancat-5-v2.txt
grep '^bootargs=' /boot/firmware/uEnv/uEnv-lubancat-5-v2.txt
sudo reboot
```

重启后确认限制生效：

```bash
grep -o 'mem=4G' /proc/cmdline
grep -E 'MemTotal|CmaTotal' /proc/meminfo
free -h
```

预期 `MemTotal` 从 16 GB 机的约 15.6 GiB 降为约 3.6–3.9 GiB（扣除内核/CMA 保留内存），`CmaTotal` 仍约 256 MB。随后重新运行黄金向量与回归：

```bash
export LD_LIBRARY_PATH=$PWD/third_party/onnxruntime/lib/aarch64:$PWD/apps/act_infer/third_party/rknpu2:$LD_LIBRARY_PATH
bash scripts/check_golden.sh ./build/act_infer rknn apps/act_infer/models/act_fp16.rknn
bash scripts/fetch_assets.sh --frames
bash scripts/ci.sh
```

Linux 侧已测进程峰值（RKNN 206.9 MiB / ORT 294 MB）远低于 4 GB 上限。验证完毕后如需恢复 16 GB 内存，从 `bootargs` 中删除 `mem=4G` 并重启（或恢复上述 `.bak` 备份）即可。
