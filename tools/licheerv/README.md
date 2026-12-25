# LicheeRV Nano（SG2002）StarryOS carveout

本目录提供任务一 StarryOS 路径的驱动补丁、启动源码、解析脚本、666 帧批处理脚本与修改说明。
2026-12-14 实测两帧方向全对，数值与 Linux 一致（92.4 / 91.2 ms）；2026-12-25 完成 Linux 与
StarryOS 666 帧全量回归（均为 642/666，两环境原始输出逐字节一致，见 §5）。

驱动补丁：[`sg2002-starryos-tpu-ion-carveout.patch`](sg2002-starryos-tpu-ion-carveout.patch)
对应 `rcore-os/tgoskits` 基线提交 `a30dc89`，包含 `Cargo.lock`、
`drivers/tpu/sg2002-tpu/Cargo.toml`、`src/ion/heap.rs`、`device.rs` 与 DT 预留二进制 diff。

## 1. DT 预留

在 `os/StarryOS/configs/board/licheerv-nano-sg2002.dtb` 的 `reserved-memory`
里增加（`0x89500000` 正好在 `cvifb` 预留之上，到 RAM 末尾 `0x8fe00000`）：

```
tpu_carveout@89500000 {
    reg = <0x00 0x89500000 0x00 0x6900000>;   /* 105 MiB */
};
```

补丁已包含该 DT 节点；若只应用代码部分或需在其他基线手工同步，等价改法：

```bash
dtc -I dtb -O dts licheerv-nano-sg2002.dtb -o /tmp/l.dts
# 插入上面的节点，然后
dtc -I dts -O dtb /tmp/l.dts -o licheerv-nano-sg2002.dtb
```

启动日志应出现：

```
Rsv 0x89500000 - 0x8fe00000 (105 MiB)
```

## 2. 驱动修改

以下修改已完整包含在 `sg2002-starryos-tpu-ion-carveout.patch` 中，可在
`rcore-os/tgoskits` 基线 `a30dc89` 根目录执行 `git apply <本仓库>/tools/licheerv/sg2002-starryos-tpu-ion-carveout.patch`。
`drivers/tpu/sg2002-tpu/Cargo.toml` 增加 `ax-hal`（`Cargo.lock` 同步更新）；`src/ion/heap.rs` 增加
`CarveoutOp: DmaOp`（bump + `ax_hal::mem::phys_to_virt` + 全部释放后重置指针），
`IonHeapManager` 增加第二个 `DeviceDma`；`os/StarryOS/kernel/src/pseudofs/dev/ion/device.rs`
在 `len >= 64 MiB` 或 heap mask 含 carveout 时选 carveout 堆。

关键点：**用 `phys_to_virt`（内核线性映射），不要用 `axklib::mem::iomap`**——
为预留区新建映射会失败并返回 `ENOMEM`。

## 3. 构建与启动

```bash
# 在 rcore-os/tgoskits（基线 a30dc89）根目录先应用驱动与 DT 补丁
git apply <本仓库>/tools/licheerv/sg2002-starryos-tpu-ion-carveout.patch

cargo starry defconfig licheerv-nano-sg2002 && cargo starry build
# FIT 只含 kernel + dtb（不带 initramfs）
( cd tools/licheerv && cp ../..//target/riscv64gc-unknown-none-elf/release/starryos.bin . )
mkimage -f starry.its starry.fit

# 串口 U-Boot
ext4load mmc 0:2 0x82000000 /root/starry.fit
setenv bootargs "root=/dev/mmcblk0p2 rw console=ttyS0,115200 init=/root/act/starry_init"
bootm 0x82000000
```

`starry_init.c` 是静态 riscv64 引导程序：`fork/exec` 依次调用 `/usr/bin/model_runner`（读取主机预生成的 `.npz`）与 `/usr/bin/python3 /root/act/npz_first.py`（反归一化并判断方向），最后执行 `reboot`。

`npz_first.py` 已收录在仓库 `tools/licheerv/npz_first.py`，部署到板端与本地自测命令：

```bash
# 1) 传输到板端（在仓库根执行；IP 按板子实际地址，USB RNDIS 默认 10.249.98.1）
cat tools/licheerv/npz_first.py | ssh root@10.249.98.1 'cat > /root/act/npz_first.py'

# 2) 本地自测（任意装有 numpy 的 Python3，输出两行格式与下方日志一致）
python3 tools/licheerv/npz_first.py <out_000000.npz> apps/act_infer/assets/stats.json
```

## 4. 实测

```
STARRY_TASK1_START
Performance result: 1 runs take 92.407 ms, fps 10.821691
first_step_denorm left=-0.000684 right=0.007422
DIRECTION left
Performance result: 1 runs take 91.168 ms, fps 10.968761
first_step_denorm left=0.006641 right=-0.000781
DIRECTION right
STARRY_TASK1_ALL_DONE
```

原始串口日志：[`apps/act_infer/assets/logs/task1_starryos_carveout.log`](../../apps/act_infer/assets/logs/task1_starryos_carveout.log)。

## 5. 666 帧全量回归（Linux 与 StarryOS，2026-12-25）

为覆盖全量方向精度并避免 `model_runner` 每次启动重载 96 MB 模型，新增批量回归脚本：
`make_raw_inputs_666.py`（主机生成 602,120 B/帧 raw 流）、`tpu_ctypes_batch.py`（板端 Python
ctypes 直接调用 `libcviruntime.so`，模型只加载一次）、`summarize_666.py`（纯 stdlib 汇总指标）
与 `starry_init_666.c`（StarryOS 666 帧 init）。

结果：

| 环境 | 方向一致 | 方向错误 | 模型加载 | 单帧推理均值 | 666 帧纯推理合计 | 原始输出 SHA-256 |
|---|---:|---:|---:|---:|---:|---|
| SG2002 Buildroot Linux | **642/666（96.40%）** | 24 | 8.703 s | 86.342 ms | 57.504 s | `ac863ae6...d162b6d` |
| SG2002 StarryOS（carveout） | **642/666（96.40%）** | 24 | 18.359 s | 90.691 ms | 60.400 s | `ac863ae6...d162b6d`（逐字节一致） |

复现命令（主机与板端）：

```bash
# 主机生成 666 帧 raw 输入（固定 PIL 预处理 + state=[0,0]）
python3 tools/licheerv/make_raw_inputs_666.py --out build/tpu/sg2002_inputs666.bin

# Linux 板端批量推理 + 汇总
python3 /root/act/tpu_ctypes_batch.py /root/act/act_bf16.cvimodel \
  /root/act/sg2002_inputs666.bin /root/act/sg2002_outputs666.bin
python3 /root/act/summarize_666.py /root/act/sg2002_outputs666.bin \
  /root/act/reference_all.json /root/act/stats.json

# StarryOS：交叉编译 init 后，在 U-Boot 用 init=/root/act/starry_init_666 启动
riscv64-linux-gnu-gcc -static -O2 -o starry_init_666 tools/licheerv/starry_init_666.c
```

- 24 个错误帧（20 帧 `left→right`、4 帧 `left→straight`，参考均为 `left`；临界带 16/43、非临界 8/623）详见 [`docs/regression.md`](../../docs/regression.md) 与 [`docs/task1.md`](../../docs/task1.md) §1.1。
- 日志：[`task1_linux_666.log`](../../apps/act_infer/assets/logs/task1_linux_666.log)、[`task1_starryos_666.log`](../../apps/act_infer/assets/logs/task1_starryos_666.log)。
- StarryOS 运行结束调用 `reboot(RB_AUTOBOOT)` 走 SBI ColdReboot 在本板不生效，停在 `system_reset` 等待循环，需要物理复位后再取 SD 卡上的结果文件。
