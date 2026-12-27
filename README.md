# 面向具身智能的国产操作系统 ACT 模型适配与实时推理优化

> 在 SG2002 TPU、RK3588 NPU 与 QEMU aarch64 三种国产硬件后端上完成 ACT 推理链路的移植与系统级验证

全国大学生计算机系统能力大赛 · 操作系统设计赛 · 功能挑战赛道（中西部与华南区域赛）

## 最快复现 · RK3588 两帧黄金门禁

在有可用 NPU 驱动的 RK3588 真板 Ubuntu（aarch64）上，从干净克隆的仓库根目录执行。需要 CMake、C 编译器、Python 3 和 GNU coreutils。两张 JPEG、统计量和 FP16 模型分块均随仓库提供，无需下载全量数据集或安装 PyTorch。

```bash
cmake -S apps/act_infer -B build_golden -DACT_BACKEND_ORT=OFF -DACT_BACKEND_RKNN=ON
cmake --build build_golden -j"$(nproc)"
export LD_LIBRARY_PATH="$PWD/apps/act_infer/third_party/rknpu2${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
bash scripts/check_golden.sh ./build_golden/act_infer rknn apps/act_infer/models/act_fp16.rknn
```

预期末行是 `GOLDEN PASS (2/2) backend=rknn`。门禁先拼接模型并校验 SHA-256，再核对两帧方向，并检查 `first_step` 含 3 个有限数值。[构建选项](apps/act_infer/CMakeLists.txt#L11) · [模型校验](scripts/check_golden.sh#L69) · [首步字段校验（第 47–65 行）](scripts/check_golden.sh#L47) · [逐帧门禁](scripts/check_golden.sh#L104)

| 项 | 内容 |
|---|---|
| 赛题编号 | 区域赛 proj1（工程型，难度 B），沿用全国赛 proj57 的 ACT 模型与数据 |
| 目标平台 | SG2002 TPU / RK3588 NPU / QEMU aarch64 CPU |
| 参赛队伍 | 朝朝暮暮队 |
| 参赛学校 | 华南农业大学 |
| 队　　员 | 邱子钊、吴家宝、乔馨雅 |
| 指导教师 | 王金凤 |
| 开源协议 | 源代码 Apache-2.0，文档与答辩材料 CC BY-SA 4.0 |

本工作面向具身智能的模型推理部署，把 ACT（Action Chunking Transformer）模型的推理链路迁移到国产操作系统 StarryOS。

ACT 以图像和机器人状态为输入，预测未来 8 步动作，以首步左右轮速判定方向。RK3588 和 QEMU 在 StarryOS 内完成图像预处理。SG2002 在板上读取主机预处理张量，板上 JPEG 解码与缩放仍待实现。[动作维度（第 57–61 行）](tools/common.py#L57) · [首步方向判据](apps/act_infer/src/act_preprocess.c#L546) · [RK3588 验收（第 366–372 行）](docs/deploy.md#55-v14-验收结果2026-12-13) · [QEMU 路径（第 16–18 行）](docs/task3.md#1-一句话结论) · [SG2002 输入口径（第 8–13 行）](docs/regression.md#sg2002-tpu-bf16linux-与-starryos666-帧2026-12-25)

## 提交材料

本报告对应「2026 操作系统设计赛 · 中西部与华南区域赛 · OS 功能挑战赛道（区域赛题号 proj1，难度 B）」。PDF 是正式提交的技术报告定稿，Markdown 是仓库内的可维护源稿。两版的三平台部署路线与主要回归结论一致，具体验证范围和实验条件以 PDF 定稿为准。其余说明文档见「其它文档」一节。

| 材料 | 入口 |
|---|---|
| 技术报告 | 📄 [`report/sections/技术报告.md`](report/sections/技术报告.md) |
| 技术报告（PDF 提交版，30 页，由修订版 Word 导出） | 📄 [`report/technical-report.pdf`](report/technical-report.pdf) |
| 作品演示视频| 🎬 **待录（硬缺口）** — 百度网盘：`<待补分享链接>`（提取码 `<待补>`），录制要求见 [`video/演示视频说明.md`](video/演示视频说明.md) |
| 多次真实提交记录 | 本仓库提交历史（2026-12-03 起持续提交，含各阶段实验与备份分支） |


## 完成情况

本队按「先在各平台跑通推理链路 → 再补齐板上完整预处理 → 最后做量化与回归验证」的顺序推进。

| 任务 | 平台 | 状态 | 说明 |
|---|---|---|---|
| 一　SG2002 TPU 推理适配 | LicheeRV Nano + StarryOS | ✅ 全量 | TPU-MLIR 转换 BF16 cvimodel，两帧黄金向量 **2/2**；Linux 与 StarryOS **各完成 666 帧全量回归**，方向一致 **642/666（96.40%）**，两环境原始输出逐字节一致 |
| 二　RK3588 NPU 实时推理 | 鲁班猫5 V2 + StarryOS | ✅ 门禁 | `act_infer` / RKNN fp16，两帧黄金向量 **2/2**；StarryOS 侧验证至黄金门禁级，666 帧回归在 Ubuntu 对照环境完成 |
| 三　QEMU aarch64 CPU 推理 | QEMU aarch64 + StarryOS | ✅ 门禁 | `act_infer` / ORT CPU fp32，**板上 C 端**完成 JPEG 解码 + PIL 缩放 + 归一化，两帧黄金向量 **2/2** |
| 板上图像预处理 | 任务二 / 任务三 | ✅ | C 端完成 JPEG 解码、PIL 兼容缩放与归一化。[预处理实现（第 9–14 行）](docs/preprocess.md#1-实现) |
| 量化选型 | 任务二 | ✅ | 提交模型采用 FP16。分组混合量化单列为实验候选，验证范围见下表。[量化记录（第 62 行）](docs/metrics.md#4-混合量化精度取舍含校准集局限更正) |
| 全量回归与内存对照 | 任务一 / 任务二 / 任务三 | ⚠️ 部分 | 666 帧回归：RK3588 Ubuntu、SG2002 Linux 与 **SG2002 StarryOS**（642/666，两系统逐字节一致）；内存方面 QEMU StarryOS 已采集，**RK3588 与 SG2002 的 StarryOS 侧未单独采集**，现以 Linux 对照值口径呈现 |

## 关键结果

### 正确性与验证范围

| 硬件与系统 | 模型与输入 | 方向正确数 / 样本数 | 测量范围与仓库证据 |
|---|---|---:|---|
| RK3588 · Ubuntu | **正式 RKNN FP16**，C 端 libjpeg 解码 | **665/666** | 固定 `state=[0,0]`，仅 `frame_000571` 判为直行。[解码器对照（第 28–33 行）](docs/regression.md#最新修复结果libjpeg-后端rk3588本次实测) |
| RK3588 · Ubuntu | **实验候选**，分组混合量化，C 端 libjpeg 解码 | **666/666** | 仅在固定 `state=[0,0]` 口径验证。仓库保留实验总结，原始实验日志未入库。[实验记录（第 180 行）](docs/混合量化后续实验总结.md#6-验证状态与限制严格区分) · [产物位置（第 169–171 行）](docs/混合量化后续实验总结.md#5-代码与测试) · [校准条件（第 64 行）](docs/metrics.md#4-混合量化精度取舍含校准集局限更正) |
| RK3588 · Ubuntu | 正式 RKNN FP16，旧 stb_image 解码 | **658/666** | CI 使用这份逐帧基线。[原始报告](apps/act_infer/assets/regress_rknn_fp16.json#L4) · [解码器对照（第 28–33 行）](docs/regression.md#最新修复结果libjpeg-后端rk3588本次实测) |
| SG2002 · **StarryOS** | TPU BF16，板上读取主机预处理张量 | **642/666（96.40%）** | 纯推理均值 **90.691 ms/帧**。[串口计时](apps/act_infer/assets/logs/task1_starryos_666.log#L377) · [方向汇总](apps/act_infer/assets/logs/task1_starryos_666.log#L389) |
| RK3588 · **StarryOS** | **正式 RKNN FP16**，板上处理 JPEG | **2/2 黄金帧** | 左转帧、右转帧各推理 3 次，均值分别为 **55.7 / 51.6 ms**。完整 666 帧原始串口日志未入库，验证范围限于两帧。[正式模型验收表（第 366–372 行）](docs/deploy.md#55-v14-验收结果2026-12-13) · [板端证据](docs/task2.md#rk-evidence) |
| RK3588 · StarryOS | 分组混合候选，板上 libjpeg 解码 | 2/2 黄金帧 | 候选独立部署。[串口节选](docs/task2.md#rk-evidence) |
| QEMU aarch64 · StarryOS | ORT CPU FP32，客户机内处理 JPEG | 2/2 黄金帧 | [输入路径（第 16–18 行）](docs/task3.md#1-一句话结论) · [门禁日志](apps/act_infer/assets/logs/task3_qemu_pass.log#L15) |
| SG2002 · Buildroot Linux 对照 | TPU BF16，主机预处理张量 | 642/666 | 与 StarryOS 的全量原始输出逐字节一致。[全量对照（第 39–46 行）](docs/task1.md#11-666-帧全量回归linux-与-starryos2026-12-25) |
| RK3588 · Ubuntu 对照 | ORT CPU FP32，旧 stb_image 解码 | 658/666 | 与同解码器的 RKNN FP16 错在相同帧。[回归对照（第 40–47 行）](docs/regression.md#历史-stb_image-结论) |

### 性能与资源（区分目标 OS 与对照环境）

![三平台推理性能与资源占用](docs/figures/fig_perf_overview.png)

<p align="center"><sub>三平台单次推理时延 / 运行时内存 / 模型体积（横轴对数）。深色为目标 OS（StarryOS），浅色为对照环境；SG2002 上 StarryOS 与 Linux 在 666 帧全量回归中原始输出逐字节一致。</sub></p>

| 路径 / 环境 | 模型加载 | 可执行文件 |
|---|---|---|
| QEMU + StarryOS，ORT CPU（TCG） | 44.3 s / 23.8 s | 双后端二进制 370 KB |
| RK3588 + StarryOS v1.4，RKNN fp16 | 3.0 s / 1.8 s | 370 KB |
| RK3588 + Ubuntu，RKNN fp16 | 210 ms | 370 KB |
| RK3588 + Ubuntu，RKNN 混合候选（`backbone.6.1`/`backbone.7.1` INT8，其余 FP16） | 约 200 ms | 370 KB |
| RK3588 + Ubuntu，ORT CPU | 550 ms | 370 KB |
| SG2002 Linux / StarryOS，TPU BF16 | 666 帧批量一次加载 8.703 s（Linux）/ 18.359 s（StarryOS） | `model_runner`（2 帧）/ `tools/licheerv/tpu_ctypes_batch.py`（666 帧） |

> 时延、内存与模型体积见图。图中 Ubuntu 混合候选的 17.265 ms 对应 stb_image 配置（[计时记录（第 62 行）](docs/metrics.md#4-混合量化精度取舍含校准集局限更正)）。完整数值口径见数据来源与 `docs/metrics.md`。QEMU 取自归档日志 [`task3_qemu_pass.log`](apps/act_infer/assets/logs/task3_qemu_pass.log)；RK3588 与 SG2002 取自 [`docs/metrics.md`](docs/metrics.md)、[`docs/task1.md`](docs/task1.md)、[`docs/task2.md`](docs/task2.md)。混合量化候选的配置、复现命令与边界见 [`docs/混合量化后续实验总结.md`](docs/混合量化后续实验总结.md) 与 [`docs/混合量化问题分析与修复报告.md`](docs/混合量化问题分析与修复报告.md)。

### 黄金向量（官方 `infer.ipynb` 标注）

官方方向判据：差速小车左轮慢于右轮判左转（`left_vel < right_vel` → `left`）；`|left-right| < 1e-6` 判 `straight`。表中数值为首步 `left_vel / right_vel`，✅ 表示方向与官方标注一致。

| 帧 | 期望 | PyTorch 参考 | ORT CPU | RKNN NPU fp16 | SG2002 TPU BF16 |
|---|---|---|---|---|---|
| `frame_000000` | left | `-0.001581 / +0.007236` | `-0.001611 / +0.007257` ✅ | `-0.001599 / +0.007373` ✅ | `-0.000684 / +0.007422` ✅ |
| `frame_000227` | right | `+0.006117 / -0.000452` | `+0.006096 / -0.000456` ✅ | `+0.006201 / -0.000391` ✅ | `+0.006641 / -0.000781` ✅ |


## 已知边界与未闭合项（如实披露）

| 边界 | 现状 | 详见 |
|---|---|---|
| **8 帧方向不一致已消除** | 根因是 stb_image 与 Pillow/libjpeg 的解码差异，非 fp16 量化；新增 `ACT_USE_LIBJPEG=ON` 后端后该差异消失，libjpeg 口径下分组混合候选 **666/666**、FP16 对照 **665/666** | [`docs/regression.md`](docs/regression.md) · [`docs/preprocess.md`](docs/preprocess.md) |
| **分组混合候选的适用范围** | INT8 仅作用于 `backbone.6.1` 与 `backbone.7.1`（输入/输出仍为 FP16），**不能外推为整块视觉骨干均可 INT8**。该候选仅在固定 `state=[0,0]` 旧校准集下验证，parquet 真实 state 校准与 StarryOS 666 帧回归待补测，故本次提交仍采用已充分验证的 FP16。固定 PIL 评测口径（已完成 666 帧测试）方向错误 **0/666** | [`docs/混合量化后续实验总结.md`](docs/混合量化后续实验总结.md) · [`docs/metrics.md`](docs/metrics.md) §4.2 |
| **StarryOS 真板覆盖范围** | RK3588 与 SG2002 的 StarryOS 路径均实测到两帧黄金向量（外加 Linux 侧重启自检）；**SG2002 StarryOS 已完成 666 帧全量回归**（642/666，与 Linux 原始输出逐字节一致），RK3588 StarryOS 尚未做 666 帧全量回归。内存方面，QEMU StarryOS 已采集（VmHWM 最大 337,756 kB），但 **RK3588 与 SG2002 的 StarryOS 侧未单独采集**，现以 Linux 对照值口径呈现 | [`docs/regression.md`](docs/regression.md) · [`docs/metrics.md`](docs/metrics.md) |
| **SG2002 BF16 666 帧精度边界** | Linux 与 StarryOS 均为 **642/666（96.40%）**；24 帧错误中 16 帧位于参考 `\|L−R\|<5e-4` 临界带内、8 帧在带外，余弦均值 0.99999。该结果不能仅用黄金两帧或临界帧口径替代 | [`docs/task1.md`](docs/task1.md) §1.1 · [`docs/regression.md`](docs/regression.md) |
| **任务一推理链路的端侧形态** | SG2002 TPU 路线由官方 `model_runner` 跑两帧黄金向量、666 帧全量由 `tpu_ctypes_batch.py` 直调 `libcviruntime.so` 流式回归（避免每次重载 96 MB 模型），两者均读**主机预生成的 `.npz` / raw 预处理数据**，板上 JPEG 解码与缩放尚未实现；`act_infer` 当前仅含 ORT 与 RKNN 两个后端。参考实现 manbo 同样使用 `model_runner` + `.npz` | [`tools/licheerv/starry_init.c`](tools/licheerv/starry_init.c) · [`docs/task1.md`](docs/task1.md) §1.1 |
| **任务一增量归属** | SG2002 的 ION carveout 路线（含预留区思路）已由参考项目 manbo 公开实现并提交 `.patch`，且其结果更快（见对比表）。本队采用独立的 bump 分配器与 `live` 计数复位方案做了实测验证，驱动与 DT 改动已导出为可 `git apply` 的补丁 | [`tools/licheerv/sg2002-starryos-tpu-ion-carveout.patch`](tools/licheerv/sg2002-starryos-tpu-ion-carveout.patch) · [`tools/licheerv/`](tools/licheerv/) |
| **StarryOS 性能差距归因** | RK3588 上 StarryOS 的模型加载比 Linux 慢 9–16 倍、推理慢约 2.4 倍；分段计时拆解（IO、内存映射、ioctl、内核日志）列入后续工作，当前以 Linux/StarryOS 对照数值呈现差距。SG2002 测试时内核日志仍为 `Info` 级别，串口打印开销未排除 | [`docs/metrics.md`](docs/metrics.md) §7 |



## 与类似项目的同口径对比

以下按**同一任务、同一平台路线**与公开参考仓库对比（对方数字摘自各自公开 README，未在本地重跑对方仓库；详细口径说明见 [`docs/与类似项目对比分析.md`](docs/与类似项目对比分析.md)）：

| 任务路线 | 对比对象与测试环境 | 对方公开结果 | 本队实测 | 客观结论 |
|---|---|---|---|---|
| 任务三：QEMU ORT | `czwdysj/act-starryos-deploy`（QEMU **riscv64** + StarryOS） | 主机离线转 float32 bin；推理 16.29 s / 17.92 s；VmHWM 218,108 kB（约 213 MiB）；程序 12.75 KB | QEMU **aarch64** TCG；**板上 C 端 JPEG 解码 + PIL 缩放 + 归一化 + `stats.json` 解析**；推理约 17.0 s；VmHWM 最大约 330 MiB；双后端程序 370 KB | 推理耗时同量级（ISA 不同），本队内存和程序体积更大；**本队的机制优势是在目标 OS 内完成官方要求的完整预处理流水线**，对方 QEMU 程序依赖主机预转换输入 |
| 任务二：RK3588 NPU | `czwdysj/act-starryos-rk3588`（Orange Pi 5 Plus + StarryOS，SDK 2.4.2a2） | NPU run 均值 **33.76 ms**（fp16）/ **33.61 ms**（hybrid）；模型 **96.95 MiB / 50.23 MiB**；加载 0.89 / 0.80 s；峰值 RSS 25.1 MiB；10 图 | 鲁班猫5 V2 + StarryOS（SDK 2.5.0）：NPU 推理 **51.6–55.7 ms**，加载 **1.8–3.0 s**，模型 **97.15 MiB**，2 黄金帧；另在 Ubuntu 下测得 `rknn_run` 17–22.5 ms | **在 StarryOS 上本队时延与加载速度暂不占优**，且板卡/SDK 版本不同；本队差异在自研 C 程序板上完成 JPEG + PIL 缩放 + `stats.json` 解析（对方提交的 `main.cpp` 读 float bin 并硬编码 `action_min/max`），以及 Linux 侧 666 帧回归与临界帧分析 |
| 任务一：SG2002 TPU | `manbo1234/proj57-starryos-sg2002-act`（SG2002 + StarryOS） | BF16（96 MB）日志降级后 **84 ms**；mixed INT8/BF16 **85 MB、68–71 ms**（余弦 0.99991）；已在其仓库提交 `sg2002-starryos-tpu-ion-carveout.patch`；`model_runner` + `.npz` | BF16 约 96 MB，Linux **86.2 ms** / StarryOS **91.2–92.4 ms**（两帧单次，日志 Info）；666 帧均值 Linux **86.342 ms** / StarryOS **90.691 ms**；666 帧方向 **642/666（96.40%）**（两环境输出逐字节一致）；`.npz` 输入；驱动补丁、启动与解析脚本已齐 | **本队复现并验证了该路线，速度与体积暂不及对方公开结果**；增量仅在于独立实现的 bump 分配器与 `phys_to_virt` 映射细节，不能将 ION carveout 方向本身声称为本队首创 |

对比只基于公开材料，未对各参考仓库在相同板卡、相同 SDK 下复测，因此不构成严格的同条件性能评测。

## 增量贡献与复用边界

选型原则：**在方向一致性优先的前提下做系统工程取舍**——宁可保留 fp16 与原生 GELU 也不为体积或算子近似牺牲方向正确，任务二、三在目标 OS 内完成图像预处理和推理。

| 增量方向 | 内容 | 证据 / 位置 | 归属边界 |
|---|---|---|---|
| 方向优先的量化选型与分组混合候选 | 提交模型采用 FP16。实验候选只量化两个残差块 | [量化记录（第 62 行）](docs/metrics.md#4-混合量化精度取舍含校准集局限更正) | 旧实验使用固定状态校准，真实状态校准后的模型待重测。[校准条件（第 64 行）](docs/metrics.md#4-混合量化精度取舍含校准集局限更正) |
| 任务二/三板端预处理 | 复刻 PIL 两趟三角滤波定点量化，板上完成缩放与归一化，零依赖解析 `stats.json` | `apps/act_infer/src/act_preprocess.c`、`act_stats.c` | resize 对 PIL 像素逐位一致；默认优先使用系统 libjpeg，缺库时回退 stb_image。[解码器选择](apps/act_infer/CMakeLists.txt#L55) |
| ORT/RKNN 单程序双后端 | 一份 C11 程序（约 370 KB）支持 ORT CPU 与 RKNN NPU，零拷贝条件不满足时回退、绑定失败显式报错，严格参数校验 | `apps/act_infer/src/` | 推理运行时复用官方 ONNX Runtime（MIT）与 RKNN SDK（Rockchip 专有），不自研推理引擎 |
| 驱动与启动适配 | RK3588 rknpu 单次分配上限 64→128 MiB 补丁已入库；U-Boot `booti` 绕过流程；SG2002 carveout 驱动补丁与 DT 配置 | `tools/lubancat/rknpu-alloc-cap.patch`、`tools/licheerv/sg2002-starryos-tpu-ion-carveout.patch`、`tools/licheerv/`、`docs/deploy.md` | SG2002 ION carveout 方向参考 manbo 已开源工作，本队为变体实现（独立 bump 分配器与 `phys_to_virt` 映射）；rknpu 上限根因补丁为本队已入库补丁 |
| 验证与门禁 | 黄金向量门禁、666 帧回归脚本、基线感知的 CI 校验、主机端单元测试 | `scripts/`、`tools/regress.py`、`apps/act_infer/tests/` | 全部可执行脚本随仓库开源 |

## 基础版本

本工作在若干开源项目的基础上展开，相关依赖在首次提交中即予标注。操作系统内核基于 `rcore-os/tgoskits` 的 `dev` 分支，该仓库集成了 Starry 与 ArceOS 的组件；模型定义与 checkpoint 取自官方赛题仓库 `chenlongos/proj57`；模型由 `rknn-toolkit2` 转换为 NPU 所用的 RKNN 格式，由 `TPU-MLIR` 转换为 SG2002 TPU 所用的 BF16 cvimodel。

| 基础版本 | 仓库 | 基线 |
|---|---|---|
| 操作系统内核 | `rcore-os/tgoskits` @ `dev` | commit `a30dc89`（2026-12-03，"fix(rsext4): grow a filesystem that has the orphan file (#2894)"），`scripts/setup_starryos.sh` 默认 `REV`，可用 `--revision` 覆盖 |
| 官方赛题材料 | `chenlongos/proj57` | 模型定义 `modeling_act.py`、参考 notebook、checkpoint 与数据集 |
| CPU 推理运行时 | `microsoft/onnxruntime` 1.31.1 | C API 头文件与 aarch64 运行库（随仓库附带，MIT） |
| NPU 转换工具 | `airockchip/rknn-toolkit2` 2.5.0 | 转换为 RKNN 格式；`librknnrt.so` 随仓库附带 |
| TPU 转换工具 | `sophgo/tpu-mlir` 1.31 | 转换为 BF16 cvimodel（构建期容器内使用，Apache-2.0） |

参考仓库 `czwdysj/*` 与 `manbo1234/*` 均无 LICENSE 文件，本队**仅参考思路、未复制其代码**；`tonyzhaozh/act`（MIT）与 `maekawatoshiki/altius`（MIT/Apache）分别用于理解模型结构与备选运行时对照。逐条来源、许可与借鉴边界见 [`docs/THIRD_PARTY.md`](docs/THIRD_PARTY.md) 与 [`docs/attribution.md`](docs/attribution.md)。

## 快速运行与验证

### 0. 仓库已附带的资产

- 已入库：`librknnrt.so`（2.5.0）、ONNX Runtime aarch64 运行库与头文件、`act_fp16.rknn` 的 **3 个分块**（每个 < 50 MB，共 101,865,934 B）及 SHA-256 清单、两帧黄金图片与全量参考 JSON。
- 未入库的资产及其获取方式（均为官方赛题材料，随 `scripts/fetch_assets.sh` 从 HuggingFace 官方源拉取并校验 SHA-256，或由本队脚本转换生成）：

| 资产 | 体积 | 获取方式 |
|---|---|---|
| `model.pt`（官方 checkpoint） | 202,962,639 B（193.6 MiB） | `bash scripts/fetch_assets.sh`（官方源 `bobodai/proj57_model`） |
| `act.onnx` / `act_4d.onnx` | 202,647,626 B（193.26 MiB） | `python3 tools/export_onnx.py` / `export_onnx4d.py` |
| `act_bf16.cvimodel` | 99,919,944 B（95.3 MiB） | `bash scripts/tpu_task1.sh`（Docker 内 TPU-MLIR 1.31 转换） |

上述文件均不随仓库分发：体积超出托管平台的单次 push 限制，且原始 checkpoint 由组委会提供、公开可取；仓库内已附**提交模型** `act_fp16.rknn` 三分块与 SHA-256 清单，可直接复现任务二。

### 1. 主机端单元测试（不需要模型或 NPU）

```bash
bash apps/act_infer/tests/run_tests.sh   # 全部通过时输出 ALL HOST TESTS PASS
```

环境要求：Linux（glibc 环境自带 `timeout`）可直接运行；macOS 需先 `brew install coreutils` 以提供 GNU `timeout`（门禁脚本使用 `timeout` 做超时保护）。

### 2. 模型分块拼接（手动，也可由构建脚本自动完成）

```bash
bash scripts/assemble_model.sh apps/act_infer/models/act_fp16.rknn
# 拼接后 SHA-256 应为 7b6da13bcd8291cbdd821a2f459c1028098edb64af37dcbb4cf89b53ce2e3701
```

### 3. RK3588 真板验证（Ubuntu 环境，任务二）

```bash
# 在鲁班猫5（RK3588, Ubuntu aarch64）上执行
python3 -m pip install Pillow           # 下载脚本逐张校验 JPEG
bash scripts/fetch_assets.sh --frames   # 拉取 666 帧 JPEG 到 apps/act_infer/assets/
bash scripts/ci.sh                      # 构建双后端 act_infer -> 黄金门禁 -> 666 帧回归
```

CI 显式固定 stb_image，对照入库的 FP16 基线（658/666）。新增任何差异帧或推理错误都会失败。[CI 配置](scripts/ci.sh#L12) · [逐帧校验](tools/validate_regress_report.py#L29) · [下载依赖](tools/fetch_frames.sh#L25)

任务二在 StarryOS 内的部署与 `booti` 启动见 [`docs/task2.md`](docs/task2.md) 与 [`docs/deploy.md`](docs/deploy.md)；4 GB 内存约束验证方法见 [`docs/deploy.md`](docs/deploy.md) 附录。

### 3.1 当前已验证混合量化候选

RK3588 Ubuntu 上，该混合候选的单流推理耗时分别为 **17.265 ms（stb_image）** 和 **19.135 ms（libjpeg）**。上表的 666/666 对应后者的解码配置。候选仅在固定 `state=[0,0]` 下验证，原始实验日志未入库。[分配置计时（第 62 行）](docs/metrics.md#4-混合量化精度取舍含校准集局限更正) · [回归记录（第 28–33 行）](docs/regression.md#最新修复结果libjpeg-后端rk3588本次实测)

构建、评测与板端部署的完整命令见 [`docs/混合量化后续实验总结.md`](docs/混合量化后续实验总结.md) §4，实验数据与边界见 [`docs/metrics.md`](docs/metrics.md) §4.2。

### 4. QEMU + StarryOS 验证（任务三）

```bash
# 以下在 Linux 主机执行（脚本与编译环境为 Linux 工具链）
# 官方 act 包位于检出根目录下的 act/。如已有检出，将 ACT_REPO_DIR 设为其绝对路径并跳过 clone。
export ACT_REPO_DIR="$PWD/official_assets/proj57"
git clone https://github.com/chenlongos/proj57 "$ACT_REPO_DIR"
python3 -m venv .venv
. .venv/bin/activate
python3 -m pip install torch torchvision Pillow onnx onnxruntime numpy
bash scripts/fetch_assets.sh                         # 拉取 model.pt、stats 与 666 帧
python3 tools/export_onnx.py && cp build/act.onnx apps/act_infer/models/act.onnx

bash scripts/setup_starryos.sh                       # 锁定 a30dc89 编译 StarryOS 并准备 Debian rootfs
# QEMU 归档门禁使用 stb_image。在 x86_64 Linux 上先安装 gcc-aarch64-linux-gnu。
if [ "$(uname -m)" = x86_64 ]; then export CC=aarch64-linux-gnu-gcc; fi
cmake -S apps/act_infer -B build -DACT_BACKEND_ORT=ON -DACT_BACKEND_RKNN=ON -DACT_USE_LIBJPEG=OFF
cmake --build build -j"$(nproc)"
bash scripts/inject_rootfs.sh ~/tgoskits/target/axbuild/rootfs/rootfs-aarch64-debian.img --backend ort
bash scripts/run_qemu.sh --work-dir ~/tgoskits       # 自动启动并断言 pass=2 fail=0，通过返回 0
```

官方模型包的导入位置和图像依赖见 [tools/common.py 第 16–44 行](tools/common.py#L16)，导出依赖见 [tools/export_onnx.py 第 10–17 行](tools/export_onnx.py#L10)。

QEMU 的归档预处理配置见 [docs/task3.md（第 16–18 行）](docs/task3.md#1-一句话结论)。逐条前置条件（musl 交叉工具链、`rust-objcopy` 等）与踩坑说明见 [`docs/task3.md`](docs/task3.md)。

## 其它文档

`docs/` 目录下的其余说明文档如下。

| 类别 | 文件 |
|---|---|
| 功能、性能与创新性分析 | [`docs/metrics.md`](docs/metrics.md) |
| 与类似项目对比分析 | [`docs/与类似项目对比分析.md`](docs/与类似项目对比分析.md) |
| 快速运行手册 | [`docs/快速运行手册.md`](docs/快速运行手册.md) |
| 任务一（SG2002 TPU）适配记录 | [`docs/task1.md`](docs/task1.md) |
| 任务二（RK3588 NPU）适配记录 | [`docs/task2.md`](docs/task2.md) |
| 任务三（QEMU aarch64）适配记录 | [`docs/task3.md`](docs/task3.md) |
| 部署与刷板说明 | [`docs/deploy.md`](docs/deploy.md) |
| 指标与回归 | [`docs/regression.md`](docs/regression.md)、[`docs/preprocess.md`](docs/preprocess.md) |
| 混合量化后续实验 | [`docs/混合量化后续实验总结.md`](docs/混合量化后续实验总结.md)、[`docs/重参数化实验总结.md`](docs/重参数化实验总结.md) |
| 混合量化问题分析与修复 | [`docs/混合量化问题分析与修复报告.md`](docs/混合量化问题分析与修复报告.md)、[`docs/混合量化成功分析报告.md`](docs/混合量化成功分析报告.md) |
| 问题与解决记录 | [`docs/问题与解决记录.md`](docs/问题与解决记录.md)、[`docs/CODE_REVIEW.md`](docs/CODE_REVIEW.md)、[`docs/修改报告.md`](docs/修改报告.md) |
| 基础版本与增量贡献 | [`docs/基础版本与增量贡献.md`](docs/基础版本与增量贡献.md) |
| 来源、许可与 AI 使用 | [`docs/THIRD_PARTY.md`](docs/THIRD_PARTY.md)、[`docs/attribution.md`](docs/attribution.md)、[`docs/AI使用说明.md`](docs/AI使用说明.md) |
| 演示视频录制要求 | [`video/演示视频说明.md`](video/演示视频说明.md) |

## 仓库目录结构（按实际内容）

```text
apps/act_infer/
  src/                 act_main.c / act_preprocess.c / act_backend_ort.c /
                       act_backend_rknn.c / act_stats.c（及对应头文件）
  third_party/         stb_image.h、rknn_api.h、librknnrt.so（2.5.0）
  models/              act_fp16.rknn 分块（part-00/01/02 + sha256）
  assets/              stats.json、黄金帧、reference_all.json、回归 JSON、实测串口日志 logs/
  tests/               主机端单元测试（run_tests.sh 及各模块测试）
  scripts/             build_host.sh（宿主机 / 板端构建）
tools/                 ONNX 导出、参考冻结、校准集生成、RKNN 转换/评测、回归与数据校验脚本
  policies/            混合量化策略（backbone_tail_int8_rest_fp16.json）
  lubancat/            rknpu 64→128 MiB 补丁、FIT 描述与启动程序源码
  licheerv/            SG2002 驱动补丁、DT / FIT / 启动程序源码与解析脚本
  tpuc/                TPU-MLIR 1.31 容器构建文件
scripts/               部署、rootfs 注入、QEMU 启动断言、CI、模型拼接、候选构建与门禁脚本
third_party/onnxruntime/  ORT 头文件、aarch64 运行库与 MIT LICENSE
docs/  report/  video/   设计文档、技术报告与演示视频说明
  figures/             论文风格指标图、SG2002 666 帧回放数据（CSV）与图源说明
```

## 后续工作（按优先级）

1. **补齐提交硬缺口**：录制三平台演示视频，上传百度网盘并将链接与提取码回填到本 README 和 `video/演示视频说明.md`。
2. **补全目标 OS 数据**：在 StarryOS 内补测 RK3588 / SG2002 的运行时内存与稳定性，并补测 RK3588 的全量回归；将 SG2002 内核日志降至 `Warn` 后重测时延；给 SG2002 增加板上 JPEG 解码与缩放。[板端输入（第 8–13 行）](docs/regression.md#sg2002-tpu-bf16linux-与-starryos666-帧2026-12-25) · [全量回归范围（第 36 行）](docs/regression.md#最新修复结果libjpeg-后端rk3588本次实测)
3. **机制归因与校准重测**：当前已验证混合候选是在固定 `state=[0,0]` 校准集下得到的（见 §3.1）；`tools/make_calib_dataset.py` 已改为读取 parquet 真实 `observation.state`，需重生成校准集、重转 w8a8 / 混合量化并重测精度，并继续评估 StarryOS 上候选与 fp16 的加载/推理差距（9–16× / 约 2.4×）及分段计时归因。
4. 更长远的工程扩展（相机连续取流、流水线并发、接入机械臂闭环控制）不在本次提交范围内。

## 开源协议与 AI 使用

源代码以 Apache License 2.0 授权（`LICENSE`）；文档材料以 CC BY-SA 4.0 授权（`LICENSE-docs`，涵盖 `docs/`、`report/` 与 `video/`）。随仓库分发的第三方二进制和头文件遵循各自许可（见 `third_party/README.md` 与 `docs/THIRD_PARTY.md`）。

AI 辅助范围、工具与版本、代表性提示词及人工核验方式见 [`docs/AI使用说明.md`](docs/AI使用说明.md) 与 [`docs/attribution.md`](docs/attribution.md)。
