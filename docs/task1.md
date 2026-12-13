# 任务一：SG2002 TPU

**状态：**

| 环节 | 状态 |
|---|---|
| ONNX 预处理 | ✅ 不需要改写：TPU-MLIR 1.31 原生支持 GELU / LayerNorm / Softmax |
| ONNX → MLIR | ✅ TPU-MLIR 1.31（x86_64 容器），MLIR 中保留 9 个 `top.GELU` |
| BF16 量化 → cvimodel | ✅ `act_bf16.cvimodel`，**96 MB**，chip `cv181x` |
| **SG2002 Linux 板端推理** | ✅ **86.2 ms/次（11.6 FPS）**，两帧黄金向量方向全对 |
| SG2002 StarryOS 板端推理 | ❌ 启动成功、`/dev/cvi-tpu0` 可见；模型 94 MB ION 分配受 carveout 限制（§6） |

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

## 2. 转换流程

```bash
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
cat act_test_000000.npz | ssh root@10.249.98.1 'cat > /root/act/act_test_000000.npz'

# 板上执行
export LD_LIBRARY_PATH=/usr/bin/lib
model_runner --model /root/act/act_bf16.cvimodel \
             --input /root/act/act_test_000000.npz \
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

**启动成功，TPU 推理受 ION carveout 阻塞。** 2026-12-13 在 LicheeRV Nano 上的实测：

| 项 | 结果 |
|---|---|
| 内核启动 | ✅ SMP=16，riscv64，8.6 MB |
| rootfs | ✅ 挂载 SD 卡上的 Buildroot ext4 |
| TPU 设备 | ✅ `/dev/cvi-tpu0`（240:0）存在 |
| 内存 | ✅ MemTotal 244656 kB |
| ACT 模型加载 | ✅ model_runner 打开 96 MB cvimodel |

失败点：

```
ion alloc failed, size = 98766992, ret=ffffffff
Assertion failed: mem_alloc_raw (cvi_device_mem.cpp:451)
STARRY_ACT_DONE rc=134
```

`cviruntime` 需要为 96 MB 模型申请 **98,766,992 字节连续内存**。StarryOS 的 ION
驱动把请求交给 `dma_alloc_pages`（内核连续页分配器），94 MB 的连续块分配失败；
`IonHeapType::Carveout` 在上游驱动里仍是 `warn!` + 回退 DMA，没有预留物理内存。
参考实现在 `0x89500000` 预留 105 MB carveout 后解决。

已排除：不是 ioctl ABI（请求已到达分配器）、不是设备节点缺失、不是内存总量不足。

### 6.1 启动过程（已跑通）

```bash
sg dialout -c 'cargo starry quick-start licheerv-nano-sg2002 run --serial /dev/ttyUSB0'
# 日志出现 "Waiting for board on power or reset..." 后重启板子：
ssh root@10.249.98.1 'sync; reboot'
```

rootfs 侧改动（与 Linux 共用 SD 卡）：

- 禁用 `/etc/init.d/S08usbdev`：它在 `/sys/class/udc` 上 `while true` 死循环，
  是默认 init 卡住的唯一原因
- 新增 `/etc/init.d/S01act_tpu`：开机第一个执行，列 `/dev`、读 meminfo、
  跑 `model_runner`，打印 `STARRY_ACT_DONE rc=$?`，最后 `reboot -f`

实测踩过的坑：

| 坑 | 现象 | 处理 |
|---|---|---|
| quick-start 配置副本 | 改板级模板后 `cmdline` 不生效 | 同步覆盖 `tmp/axbuild/.../quick-start/*.toml` |
| `init=/bin/sh` | initramfs 的 `/init` 忽略它，无提示符 | 改用 S01 init 脚本，不依赖交互 |
| `SMP=1` | 内核在 banner 后硬挂，串口无响应 | 保持默认 `SMP=16` |
| 日志级别 `Info` | 串口被 syscall 日志刷屏，模型加载极慢 | 仅诊断时使用；正式启动可降 `Warn` |
| `reboot -f` | StarryOS 下不生效，板子停在 init | 每次迭代仍需物理复位 |
| **S01 影响 Linux** | rootfs 共用，Linux 启动也执行 S01，且 `reboot -f` 生效 → **重启循环** | **测试后必须删除 S01；拔 SD 卡在别的 Linux 上修** |
| `S08usbdev` 改名 | Linux 下 RNDIS 网络起不来（usb0/usb1 消失） | 恢复 `/etc/init.d/S08usbdev` 原名与执行位 |
| Sipeed `rec` 文件 | 触发的是 `uptime/iostat` 监控循环，不是交互 shell | 从 FAT 分区删除 `rec` |

> **恢复步骤（实测）**：断电 → 取下 microSD → 插入另一台 Linux（鲁班猫的
> `/dev/mmcblk1`）→ 挂载 `p2`，删除 `/etc/init.d/S01act_tpu`、恢复
> `S08usbdev` 原名与执行位；挂载 `p1` 删除 `rec` → `sync` 卸载 → 插回上电。

### 6.2 结论

StarryOS 侧已经完成到「内核启动 + TPU 设备可见 + 模型加载」；最后一步需要实现
ION carveout（驱动里预留连续物理内存并优先用于大分配）。这是内核侧移植工作，
不在本次交付范围内，Linux 侧的 TPU 结果（§1）不受影响。

## 7. 复现清单

- [x] `build/act_4d.onnx`（4D，image+state → action）
- [x] `tools/tpuc/Dockerfile` + `scripts/tpu_convert.sh`：ONNX → BF16 cvimodel
- [x] `tools/make_tpu_inputs.py`：生成 model_runner 的 npz 输入
- [x] Linux 板端两帧验证（本页 §1）
- [x] StarryOS 内核启动 + `/dev/cvi-tpu0` 可见（§6）
- [x] 干净克隆：构建 + `GOLDEN PASS` + `SELFTEST PASS (56 checks)`
- [x] Docker 重建 cvimodel：与手工版输出一致（`-0.000684 / +0.007422`，86.2 ms）
- [ ] StarryOS 上跑 ACT：受 ION carveout 限制（§6.2）
- [ ] 666 帧全量回归（需要数据集；当前只有两帧黄金向量）
