# 任务一：SG2002 TPU

**状态：**

| 环节 | 状态 |
|---|---|
| ONNX 预处理 | ✅ 不需要改写：TPU-MLIR 1.31 原生支持 GELU / LayerNorm / Softmax |
| ONNX → MLIR | ✅ TPU-MLIR 1.31（x86_64 容器），MLIR 中保留 9 个 `top.GELU` |
| BF16 量化 → cvimodel | ✅ `act_bf16.cvimodel`，**96 MB**，chip `cv181x` |
| **SG2002 Linux 板端推理** | ✅ **86.2 ms/次（11.6 FPS）**，两帧黄金向量方向全对；666 帧全量方向 **642/666（96.40%）**（§1.1） |
| **SG2002 StarryOS 板端推理** | ✅ **两帧方向全对，92.4 / 91.2 ms**（carveout 补齐，§6）；666 帧全量方向 **642/666（96.40%）**，输出与 Linux 逐字节一致（§1.1） |

开发机是鲁班猫 5 V2（RK3588）+ LicheeRV Nano（SG2002，256 MB）。
转换在 x86_64 容器里完成，`.cvimodel` 在 SG2002 板上运行——这是 TPU-MLIR 的正常用法。

## 1. 实测结果

板端：LicheeRV Nano，Buildroot 20261109，Linux 5.10.4 riscv64，
Cvitek Runtime 1.4.0，TPU `/dev/cvi-tpu0`。

| 帧 | 期望 | PyTorch / ORT fp32 | SG2002 TPU BF16 | 方向 |
|---|---|---|---|---|
| `frame_000000` | left | `-0.001581 / +0.007236` | `-0.000684 / +0.007422` | ✅ left |
| `frame_000227` | right | `+0.006117 / -0.000452` | `+0.006641 / -0.000781` | ✅ right |

- 余弦相似度：**0.999993 / 0.999992**
- 最大绝对误差：**0.0087**
- 单次推理：**86.2 ms**（两次运行一致）
- 模型：BF16，96 MB

### 1.1 666 帧全量回归（Linux 与 StarryOS，2026-12-25）

使用同一 BF16 `act_bf16.cvimodel`（99,919,944 B）、固定 PIL 预处理与 `state=[0,0]`
（按 `stats.json` 归一化），对 666 帧逐帧推理并与 `reference_all.json` 的 PyTorch
参考方向比对。为避免 `model_runner` 每次启动重载 96 MB 模型，批量回归用 Python ctypes
直接调用 `/usr/bin/lib/libcviruntime.so`，模型只加载一次并流式读入每帧 602,120 B
预处理输入（[`tpu_ctypes_batch.py`](../tools/licheerv/tpu_ctypes_batch.py)）。

| 环境 | 方向一致 | 方向错误 | 临界帧错误（43 帧） | 非临界帧错误（623 帧） | 模型加载 | 单帧推理均值 | 666 帧纯推理合计 |
|---|---:|---:|---:|---:|---:|---:|---:|
| SG2002 Buildroot Linux | **642/666（96.40%）** | 24 | 16 | 8 | 8.703 s | 86.342 ms（min 86.293 / max 86.953） | 57.504 s |
| SG2002 StarryOS（carveout） | **642/666（96.40%）** | 24 | 16 | 8 | 18.359 s | 90.691 ms（min 90.394 / max 106.229） | 60.400 s |

- 两环境 666 帧原始输出**逐字节一致**（SHA-256
  `ac863ae6fb004afae53f3e6ec05bb31aaf8180f628c2f2281fd5e1cc5d162b6d`），24 个错误帧
  完全相同：20 帧参考 `left` 判为 `right`，4 帧判为 `straight`
  （`frame_000018/000059/000108/000184`），全部来自参考 `left` 的帧；首步 `L-R`
  存在约 `+5.57e-4` 的系统性正偏差（见 [`docs/regression.md`](regression.md) 完整错误帧列表）。
- 归一化动作 chunk 余弦均值 **0.999990**、最小 **0.999843**；反归一化动作 MAE
  **2.435e-4**；首步 MAE **2.564e-4**、最大 1.327e-3。
- 该结果是 BF16 量化的真实全量精度：24/666 方向错误，其中 8 帧不在 `5e-4` 临界带内；
  不能只引用黄金两帧或临界帧口径。
- 可视化：[SG2002 StarryOS 666 帧回归日志回放（GIF）](figures/demo_sg2002_starryos.gif)、[SG2002 BF16 误差分析图](figures/fig_sg2002_error_analysis.png)；数据与生成方式见 [`docs/figures/README.md`](figures/README.md)。
- 日志：[`task1_linux_666.log`](../apps/act_infer/assets/logs/task1_linux_666.log)、
  [`task1_starryos_666.log`](../apps/act_infer/assets/logs/task1_starryos_666.log)。
  Linux 输入由 [`make_raw_inputs_666.py`](../tools/licheerv/make_raw_inputs_666.py)
  生成；StarryOS 批处理 init 为 [`starry_init_666.c`](../tools/licheerv/starry_init_666.c)，
  结果汇总脚本为 [`summarize_666.py`](../tools/licheerv/summarize_666.py)。
  脚本汇总行中的 `chunk_mae` / `chunk_max_abs` 字段对应反归一化 chunk MAE 2.435e-4 与最大误差 0.005014。
- StarryOS 运行结束调用 `reboot(RB_AUTOBOOT)` 后 SBI ColdReboot 在本板不生效，内核停在
  `system_reset` 等待循环，需要物理复位；结果文件已写入 SD 卡。
- 内存口径：Linux 批量脚本进程 `VmPeak=115,704 kB`、运行后 `VmRSS=VmHWM=14,288 kB`；
  StarryOS 模型 98,766,992 B 分配于 carveout `0x89500000`（ION 其余缓冲区亦在预留区内），
  StarryOS 进程 RSS 未单独采集。

## 2. 转换流程

```bash
# 0) 参考生成（导出器默认读取全量参考；干净环境先跑）
python3 tools/freeze_reference.py --all # -> apps/act_infer/assets/reference_all.json

# 1) 4D ONNX（image [1,3,224,224] + state [1,2] -> action [1,8,3]）
python3 tools/export_onnx4d.py          # -> build/act_4d.onnx

# 2) ONNX -> MLIR -> BF16 cvimodel
bash scripts/tpu_task1.sh               # -> build/tpu/act_bf16.cvimodel
```

`scripts/tpu_convert.sh` 负责容器部分：

```bash
bash scripts/tpu_convert.sh build/act_4d.onnx build/tpu
```

内部等价命令：

```bash
model_transform.py \
    --model_name act4d \
    --model_def /proj/build/act_4d.onnx \
    --input_shapes '[[1,3,224,224],[1,2]]' \
    --output_names action \
    --mlir act4d.mlir

model_deploy.py \
    --mlir act4d.mlir \
    --quantize BF16 \
    --chip cv181x \
    --model act_bf16.cvimodel
```

BF16 **不需要校准集**，一次转换完成。生成的 MLIR 签名：

```
func.func @main(%arg0: tensor<1x3x224x224xf32>,
                %arg1: tensor<1x2xf32>) -> tensor<1x8x3xf32>
```

算子统计（与 TPU 后端实际执行的一致）：

```
top.MatMul 84, top.Permute 74, top.Reshape 56, top.Add 39,
top.Conv 21, top.LayerNorm 20, top.Softmax 11, top.GELU 9
```

Sin/Cos 位置编码由 TPU-MLIR 的常量折叠自动消掉，不需要手工处理。

### 2.1 转换环境

TPU-MLIR 只有 x86_64 版本。`tools/tpuc/Dockerfile` 固定了可用环境：

- 基础镜像 **Ubuntu 22.04**（wheel 自带 glibc 2.35，Debian 12 的 2.36 会冲突）
- wheel：`tpu_mlir-1.31-py3-none-any.whl`（280 MB，GitHub Release，不在 PyPI）
- aarch64 主机通过 `qemu-user-static` + `binfmt` 跑 amd64 容器

```bash
sudo apt install qemu-user-static binfmt-support
docker build --platform linux/amd64 -t proj57-tpuc:1.31 tools/tpuc
```

已在开发机（aarch64 + qemu-user）实测构建通过：镜像 **2.74 GB**，约 40 分钟
（pip 装依赖全程模拟执行）。镜像内 `import tpu_mlir, pymlir` 与
`model_transform.py --help` 均正常。构建时若 Docker Hub 不可达，用
`--build-arg BASE_IMAGE=<镜像源>/library/ubuntu:22.04` 指定镜像站。

## 3. 板端运行

```bash
# 传输（SSH 走 USB RNDIS，96 MB 约 18 秒）
cat act_bf16.cvimodel | ssh root@10.249.98.1 'cat > /root/act/act_bf16.cvimodel'
cat act_test_frame_000000.npz | ssh root@10.249.98.1 'cat > /root/act/act_test_frame_000000.npz'

# 板上执行
export LD_LIBRARY_PATH=/usr/bin/lib
model_runner --model /root/act/act_bf16.cvimodel \
             --input /root/act/act_test_frame_000000.npz \
             --output /root/act/out_000000.npz \
             --count 1 --enable-timer --verbose 1
```

实测输出：

```
Inputs:
  [0] image <1,3,224,224>,fp32, qscale:1.000000, zero_point: 0
  [1] state <1,2,1,1>,fp32, qscale:1.000000, zero_point: 0
Outputs:
  [0] action_Add_f32 <1,8,3,1>,fp32
Performance result: 1 runs take 86.224 ms, each run takes 86.224000 ms, fps 11.597699
```

> cviruntime 在 `/usr/bin/lib/`，不在默认库搜索路径。`model_runner` 不设
> `LD_LIBRARY_PATH` 会报 `libcvikernel.so not found`。

## 4. 关键坑：GELU 不能改 ReLU

旧文档曾计划把 GELU(erf) 改写成 ReLU 以适配 TPU。**实测这是错的**：
TPU-MLIR 1.31 原生支持 `top.GELU`，而 ReLU 近似会改变输出符号。

同一输入下三种模型的输出（归一化空间，前两维）：

| 模型 | frame_000000 | frame_000227 | 227 方向 |
|---|---|---|---|
| 原始 GELU (fp32) | `[-0.3439, -0.9276]` | `[-0.2926, -1.0045]` | ✅ right |
| GELU → ReLU | `[-0.2422, -0.8443]` | `[-0.2438, -0.8079]` | ❌ **left（判反）** |
| GELU + BF16（提交版） | `[-0.3379, -0.9258]` | `[-0.2891, -1.0078]` | ✅ right |

ReLU 版的误差量级是 0.1，不是数值噪声；它恰好把 `frame_000227` 的
`left-right` 符号翻了过来。`tools/prepare_tpu_onnx.py` 的 Erf→ReLU 步骤
**只应在旧版 TPU-MLIR 确实不支持 GELU 时使用**，1.31 不需要。

## 5. 内存与 carveout

SG2002 标称 256 MB，Linux 侧 `MemTotal` 只有 **128 MB**（130868 kB），
另外一半由 bootloader/TPU 预留。96 MB 的 BF16 模型能加载并运行，但余量不大；
若后续要跑更大的模型，需要 INT8 混合量化（参考实现约 53 MB）。

StarryOS 侧的内存预留机制不同，见 §6。

## 6. StarryOS 集成

**已跑通（2026-12-14）。** 两帧方向全对，`rc=0`，数值与 Linux 逐位一致：

> **在先工作与交付完整性说明**：SG2002 的 ION carveout 路线已由 manbo 公开实现并开源同名补丁 `sg2002-starryos-tpu-ion-carveout.patch`（其 BF16 日志降级后为约 84 ms，mixed INT8/BF16 为 68–71 ms，均优于本节 91–92 ms）。本节为本队在该思路下的独立 bump 分配变体验证，不能表述为首次提出该方案。本队驱动改动的可应用补丁已入库：[tools/licheerv/sg2002-starryos-tpu-ion-carveout.patch](../tools/licheerv/sg2002-starryos-tpu-ion-carveout.patch)（基于 tgoskits 基线 `a30dc89`，包含 `Cargo.lock`/`Cargo.toml`/`heap.rs`/`device.rs` 与 DT 预留 diff）。

| 帧 | 期望 | StarryOS + carveout | Linux | StarryOS 耗时 |
|---|---|---|---|---|
| `frame_000000` | left | `-0.000684 / +0.007422` | 同值 | 92.4 ms |
| `frame_000227` | right | `+0.006641 / -0.000781` | 同值 | 91.2 ms |

关键日志：

```
Rsv 0x89500000 - 0x8fe00000 (105 MiB)
Allocated Ion buffer: fd=6, handle=1, phys_addr=0x89500000, size=98766992
Ion buffer mmap: phys_addr=0x89500000, buffer_size=98766992, map_length=98770944
```

第二帧在同一地址复用（`handle=7, phys_addr=0x89500000`）。
证据：[apps/act_infer/assets/logs/task1_starryos_carveout.log](../apps/act_infer/assets/logs/task1_starryos_carveout.log)。

### 6.1 根因

94.2 MiB 的请求被 buddy 取整到 **order 15 = 128 MiB 对齐块**；256 MB 内存被内核
（`0x80200000`）和 initramfs（`0x87c76000`）切成 113.66 + 125.08 MiB 两块，
**都不含 128 MiB 对齐块**。而 `IonHeapType::Carveout` 在上游驱动里是
`warn!` + 回退 DMA，请求落到 buddy 必然失败。不是策略上限、不是 CMA/dtb 配置、
不是模型或数据问题。

### 6.2 修复

1. **DT 预留**：`reserved-memory` 加 `tpu_carveout@89500000`（105 MiB，正好在
   `cvifb` 预留之上），启动内存图确认被平台排除。
2. **驱动**：`IonHeapManager` 增加第二个 `DeviceDma`，实现 `CarveoutOp: DmaOp`：
   bump 分配 + `ax_hal::mem::phys_to_virt`（走内核线性映射）+ 写零；
   所有 buffer 释放后重置指针（`live` 计数），支持连续两次模型加载。
   **不要用 `axklib::mem::iomap`**：为预留区新建映射会失败。
3. **路由**：分配长度 ≥ 64 MiB 或 heap mask 含 carveout 时走 carveout，小 buffer
   仍走 DMA 堆（20 MiB 空闲区足够）。

上述驱动与 DT 修改已导出为 [`tools/licheerv/sg2002-starryos-tpu-ion-carveout.patch`](../tools/licheerv/sg2002-starryos-tpu-ion-carveout.patch)，在 `rcore-os/tgoskits` 基线 `a30dc89` 根目录可直接 `git apply`。

### 6.3 启动流程（手动，无需 ostool 的 25 分钟 YMODEM）

FIT 只含 kernel + dtb（**不带 initramfs**），放到 `/root/starry.fit`：

```
ext4load mmc 0:2 0x82000000 /root/starry.fit
setenv bootargs "root=/dev/mmcblk0p2 rw console=ttyS0,115200 init=/root/act/starry_init"
bootm 0x82000000
```

`init=/root/act/starry_init` 是静态 riscv64 引导程序（源码 [`tools/licheerv/starry_init.c`](../tools/licheerv/starry_init.c)）。它本身不直接做推理，而是 `fork/exec` 依次调用系统工具 `/usr/bin/model_runner`（读取主机生成的 `.npz`）与 `/usr/bin/python3 /root/act/npz_first.py`（解析输出并做反归一化/方向判断），最后执行 `reboot`。辅助解析脚本已收录在仓库 [`tools/licheerv/npz_first.py`](../tools/licheerv/npz_first.py)，复现前将其放到板卡 `/root/act/npz_first.py` 即可（传输命令见 [`tools/licheerv/README.md`](../tools/licheerv/README.md)）。
不带 initramfs 时 `init=` 才生效——initramfs 的 `/init` 会 `switch_root` 并忽略它。

### 6.4 踩过的坑

| 坑 | 现象 | 处理 |
|---|---|---|
| quick-start 配置副本 | 改板级模板后 `cmdline` 不生效 | 同步覆盖 `tmp/axbuild/.../quick-start/*.toml` |
| `SMP=1` | 内核在 banner 后硬挂，串口无响应 | 保持默认 `SMP=16` |
| 日志级别 `Info` | 串口被 syscall 日志刷屏 | 仅诊断用；正式启动可降 `Warn` |
| StarryOS 重启 | `reboot -f` 不生效；666 帧运行结束时 `reboot(RB_AUTOBOOT)`（SBI ColdReboot）也停在 `system_reset` 等待循环 | 每次迭代需物理复位 |
| **共享 rootfs 放 S01** | Linux 启动也执行 S01，且 `reboot` 生效 → 重启循环 | 测试后必须删除；拔 SD 卡在别的 Linux 上修 |
| Sipeed `rec` 文件 | 触发 `uptime/iostat` 监控循环，非交互 shell | 从 FAT 分区删除 `rec` |

### 6.5 结论

StarryOS 侧与 Linux 侧的 ACT 推理**数值逐位一致**：两帧黄金方向全对，666 帧全量
输出逐字节相同（均 642/666）；SG2002 的量化/内存适配闭环，Linux 与 StarryOS
两条路径均已实测完成 666 帧全量回归。

## 7. 复现清单

- [x] `build/act_4d.onnx`（4D，image+state → action）
- [x] `tools/tpuc/Dockerfile` + `scripts/tpu_convert.sh`：ONNX → BF16 cvimodel
- [x] `tools/make_tpu_inputs.py`：生成 model_runner 的 npz 输入
- [x] Linux 板端两帧验证（本页 §1）
- [x] StarryOS 内核启动 + `/dev/cvi-tpu0` 可见（§6）
- [x] 干净克隆（已入库代码范围内）：构建 + `GOLDEN PASS` + `selftest.sh` 自检通过（主机单元测试入口为 `apps/act_infer/tests/run_tests.sh`）
- [x] 补交 `npz_first.py` 解析脚本至 `tools/licheerv/npz_first.py`（含主机端单元测试）
- [x] SG2002 驱动改动导出为可 `git apply` 补丁：[`tools/licheerv/sg2002-starryos-tpu-ion-carveout.patch`](../tools/licheerv/sg2002-starryos-tpu-ion-carveout.patch)（基于 tgoskits 基线 `a30dc89`，含 DT 预留 diff）
- [x] Docker 重建 cvimodel：与手工版输出一致（`-0.000684 / +0.007422`，86.2 ms）
- [x] StarryOS 上跑 ACT：**两帧方向全对，92.4 / 91.2 ms**（§6）
- [x] 666 帧全量回归：Linux Buildroot 与 StarryOS 各完成 666 帧，方向一致均为 **642/666（96.40%）**，两环境原始输出逐字节一致；24 帧错误（临界 16/43、非临界 8/623），详见 §1.1 与日志
