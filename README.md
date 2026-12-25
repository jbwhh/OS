# 面向具身智能的国产操作系统 ACT 模型适配与实时推理优化

> 任务二/三：一份自研 C11 程序承载 ORT / RKNN 双后端与板上预处理；任务一：SG2002 TPU BF16 推理适配验证

全国大学生计算机系统能力大赛 · 操作系统设计赛 · 功能挑战赛道（中西部与华南区域赛）

| 项 | 内容 |
|---|---|
| 赛题编号 | proj57（功能挑战赛道项目编号 proj1，工程型，难度 B） |
| 目标平台 | QEMU aarch64（StarryOS）/ RK3588（鲁班猫5）/ SG2002（LicheeRV Nano） |
| 参赛队伍 | 朝朝暮暮队（队伍 ID：T2026105649912854） |
| 参赛学校 | 华南农业大学 |
| 队　　员 | 邱子钊（队长）、吴家宝、乔馨雅 |
| 指导教师 | 王金凤 |
| 开源协议 | 源代码 Apache-2.0，文档与答辩材料 CC BY-SA 4.0 |

本工作面向差速小车的动作预测任务，把 ACT（Action Chunking Transformer）模型部署到国产操作系统 StarryOS。模型输入单帧相机图像与二维轮速状态 `[left_vel, right_vel]`，输出 8 步动作序列 `[left_vel, right_vel, gripper_target]`。自研 C11 程序 `act_infer` 同时承载 ONNX Runtime（任务三 CPU）与 RKNN（任务二 NPU）两个后端；任务一（SG2002 TPU）使用 TPU-MLIR 转换的 BF16 cvimodel 和板端 `model_runner` 完成推理验证。

在 RK3588 上，已验证分组混合量化候选：基于全部 LayerNorm 重参数化 ONNX，仅 `backbone.6.1` 和 `backbone.7.1` 使用 INT8，其余网络保持 FP16。模型大小 **95,812,046 字节**。Ubuntu 下固定 PIL 输入 666 帧方向错误数为 **0**，libjpeg C JPEG 回归 **666/666**，单流推理约 **17.265 ms**（FP16 约 20.582 ms）。在 [StarryOS 真板](docs/task2.md) §3.5 上，候选从 JPEG 解码到 RKNN NPU 推理的两帧黄金测试 **2/2** 通过；尚未在 StarryOS 跑 666 帧回归。正式 FP16 模型未替换，parquet 真实 state 校准尚未验证。

## 提交材料

赛题 proj57 的交付材料如下，其余说明文档见「其它文档」一节。

| 材料 | 入口 |
|---|---|
| 设计方案文档 | 📄 [`docs/设计方案（区域赛）.md`](docs/设计方案（区域赛）.md) |
| 技术报告 | 📄 [`report/sections/技术报告.md`](report/sections/技术报告.md) |
| 进展汇报幻灯片（14 页，浏览器直接放映） | 📑 [`slides/汇报幻灯片.html`](slides/汇报幻灯片.html) |
| 作品演示视频（占 20% 分数） | 🎬 **待录（硬缺口）** — 百度网盘：`<待补分享链接>`（提取码 `<待补>`），录制要求见 [`video/演示视频说明.md`](video/演示视频说明.md) |
| 项目源代码与可复现脚本 | 📁 [`apps/act_infer/`](apps/act_infer/)、[`tools/`](tools/)、[`scripts/`](scripts/) |
| 提交平台仓库 | 🔗 EduX GitLab `T2026105649912854/project3328599-421786`，`main` 分支 |

## 完成情况

赛题含三个任务。本队按「先在各平台跑通推理链路 → 再补齐板上完整预处理 → 最后做量化与回归验证」的顺序推进。

| 任务 | 平台 | 状态 | 说明 |
|---|---|---|---|
| 一　SG2002 TPU 推理适配 | LicheeRV Nano（SG2002）+ StarryOS | ✅ | TPU-MLIR 转换 BF16 cvimodel，板端 `model_runner` 两帧黄金向量 **2/2**，数值与 Linux 一致（余弦 0.999993 / 0.999992） |
| 二　RK3588 NPU 实时推理 | 鲁班猫5 V2（RK3588）+ StarryOS | ✅ | `act_infer` / RKNN fp16，两帧黄金向量 **2/2**；另验证分组混合量化候选，Ubuntu 666 帧方向错误 **0/666** |
| 三　QEMU aarch64 CPU 推理 | QEMU + StarryOS | ✅ | `act_infer` / ORT CPU fp32，**板上 C 端**完成 JPEG 解码 + PIL 缩放 + 归一化，两帧黄金向量 **2/2** |
| 　　板上完整预处理流水线 | 任务二 / 任务三 | ✅ | C 语言重写 PIL 两趟双线性定点重采样，resize 对 PIL 像素逐位一致；新增 libjpeg 后端后 666 帧方向错误由 8 帧降为 **0 帧** |
| 　　量化选型与分组混合候选 | 任务二 | ✅ | w8a8 / auto-hybrid / fp16 三路实测对照后选定 fp16 提交；`backbone.6.1`+`backbone.7.1` INT8 候选已验证，未替换正式模型 |
| 　　StarryOS 内全量回归与内存指标 | 任务二 / 任务三 | 进行中 | 666 帧回归与运行时内存目前仅在 Ubuntu 完成，StarryOS 内核内待补测 |

## 关键结果

### 正确性与验证范围

| 路径 | 硬件与操作系统 | 推理程序 / 后端 | 预处理位置 | 已测样本范围 | 方向一致率 |
|---|---|---|---|---|---|
| 任务三 QEMU | QEMU 6.2 aarch64 TCG + StarryOS（Debian rootfs） | `act_infer` / ORT CPU fp32 | **板上 C 端**（stb_image 解码 + PIL 缩放 + 归一化） | 2 帧黄金向量 | **2/2（100%）** |
| 任务二 StarryOS | 鲁班猫5 V2（RK3588）+ StarryOS v1.4 | `act_infer` / RKNN fp16 | **板上 C 端** | 2 帧黄金向量 | **2/2（100%）** |
| 任务二 StarryOS | 鲁班猫5 V2（RK3588）+ StarryOS v1.4 | `act_infer` / RKNN 分组混合候选 | **板上 C 端**（libjpeg） | 2 帧黄金向量 | **2/2（100%）** |
| 任务一 StarryOS | LicheeRV Nano（SG2002，256 MB）+ StarryOS | `model_runner`（由 `starry_init` 调用）/ TPU BF16 | **主机预处理 `.npz`** | 2 帧黄金向量 | **2/2（100%）**，数值与 Linux 一致 |
| 任务一 Linux 对照 | LicheeRV Nano（SG2002）+ Buildroot Linux 5.10 | `model_runner` / TPU BF16 | **主机预处理 `.npz`** | 2 帧黄金向量 | **2/2（100%）**，余弦 0.999993 / 0.999992 |
| 任务二 Ubuntu 对照 | 鲁班猫5 V2（RK3588）+ Ubuntu 22.04 | `act_infer` / RKNN fp16 | 板上 C 端 | 666 帧（`state` 固定为 `0,0`） | **658/666（98.80%）**；非临界帧 623/623 |
| 任务二 Ubuntu 对照 | 同上 | `act_infer` / ORT CPU fp32 | 板上 C 端 | 666 帧（`state` 固定为 `0,0`） | **658/666（98.80%）**；8 个误判帧与 RKNN 完全相同 |
| 任务二 Ubuntu 对照 | 同上 | `act_infer` / RKNN **当前已验证混合候选**（重参数化 ONNX，仅 `backbone.6.1`/`backbone.7.1` INT8，其余 FP16） | 板上 C 端 / 固定 PIL 评测 | 666 帧（`state` 固定为 `0,0`） | 固定 PIL **0/666**；历史 stb_image **658/666**；libjpeg **666/666**；黄金门禁 **2/2** |

### 性能与资源（区分目标 OS 与对照环境）

| 路径 / 环境 | 单次推理时延 | 模型加载 | 内存占用 | 模型体积 | 可执行文件 |
|---|---|---|---|---|---|
| QEMU + StarryOS，ORT CPU（TCG） | **约 17.0 s**（两帧各 3 次均值 17.06 / 17.02 s） | 44.3 s / 23.8 s | VmHWM 最大 **337,756 kB**（约 330 MiB） | ONNX **193.26 MiB**（202,647,626 B） | 双后端二进制 370 KB |
| RK3588 + StarryOS v1.4，RKNN fp16 | **55.7 / 51.6 ms**（3 次均值） | 3.0 s / 1.8 s | 未单独记录（待补测） | RKNN **97.15 MiB**（101,865,934 B） | 370 KB |
| RK3588 + Ubuntu，RKNN fp16 | `rknn_run`：**17–19 ms**（短跑）/ **22.5 ms**（1000 次连续）/ **20.9 ms**（批量回归均值） | 210 ms | **110.2 MiB 稳态 / 206.9 MiB 峰值** | 97.15 MiB（101,865,934 B） | 370 KB |
| RK3588 + Ubuntu，RKNN 混合候选（仅 `backbone.6.1`/`backbone.7.1` INT8，其余 FP16） | stb_image 路径 1000 次单流 **17.265 ms**；libjpeg 路径本次 **19.135 ms**（FP16 对照约 20.582 ms） | 约 200 ms | 约 105,540–109,200 kB 稳态 / 195,908–198,412 kB 峰值 | **95,812,046 B**（约 91.37 MiB） | 370 KB |
| RK3588 + Ubuntu，ORT CPU | `OrtRun` 稳态 **72 ms** | 550 ms | **294 MB**（原记录口径） | ONNX 193.26 MiB | 370 KB |
| SG2002 Linux / StarryOS，TPU BF16 | **86.2 ms**（Linux）/ **92.4、91.2 ms**（StarryOS，单次） | 未单独记录 | 未测（待补测） | 约 96 MB（ION 申请约 94.2 MiB） | 系统工具 `model_runner`（大小未记录） |

数据来源：QEMU 取自归档日志 [`task3_qemu_pass.log`](apps/act_infer/assets/logs/task3_qemu_pass.log)（`ca1c664`，2026-12-05）；RK3588 与 SG2002 取自 [`docs/metrics.md`](docs/metrics.md)、[`docs/task1.md`](docs/task1.md)、[`docs/task2.md`](docs/task2.md)。混合量化候选的完整配置、编译图边界、逐帧报告与复现命令见 [`docs/混合量化后续实验总结.md`](docs/混合量化后续实验总结.md)；失败原因、修复依据和边界见 [`docs/混合量化问题分析与修复报告.md`](docs/混合量化问题分析与修复报告.md)（模型产物位于 `build/rknn/candidates/backbone_tail_int8/`，不随仓库分发；固定 PIL 与 C JPEG 是两套口径）。

### 黄金向量（官方 `infer.ipynb` 标注）

| 帧 | 期望方向 | PyTorch 参考（首步 `left/right`） | ORT CPU（Ubuntu 与 QEMU 相同） | RKNN NPU fp16 | SG2002 TPU BF16 |
|---|---|---|---|---|---|
| `frame_000000` | left | `-0.001581 / +0.007236` | `-0.001611 / +0.007257` ✅ | `-0.001599 / +0.007373` ✅ | `-0.000684 / +0.007422` ✅ |
| `frame_000227` | right | `+0.006117 / -0.000452` | `+0.006096 / -0.000456` ✅ | `+0.006201 / -0.000391` ✅ | `+0.006641 / -0.000781` ✅ |

方向判据：差速小车左轮慢于右轮判左转（`left_vel < right_vel` → `left`）；`|left-right| < 1e-6` 判 `straight`。

## 已知边界与未闭合项（如实披露）

- **8 帧方向不一致（stb_image 历史基线的来源）**：此前 stb_image 路径在 RK3588 Ubuntu 上的 666 帧回归为 658/666，8 个不一致帧的参考 `|left−right|` 均 ≤ 1.56e-4（接近直行），根因是 stb_image 与 Pillow/libjpeg 的解码差异，而非 fp16 量化。现已新增 `ACT_USE_LIBJPEG=ON` 后端（找不到 libjpeg 自动回退 stb_image），实测候选 C JPEG 回归 **666/666**，FP16 对照 **665/666**（仅剩 `frame_000571` 被 `1e-6` 直行阈值判为 `straight`，非方向翻转），这 8 帧既有 JPEG 解码差异已消除。`5e-4` 临界带只是分析口径，不是官方豁免条件；新结果按官方方向判据记录。详见 [`docs/regression.md`](docs/regression.md) 与 [`docs/preprocess.md`](docs/preprocess.md)。
- **混合量化候选的适用范围与边界**：编译图确认 INT8 算子只出现在 `backbone.6.1`（5 个目标张量）与 `backbone.7.1`（11 个目标张量），输入/输出均为 FP16。Ubuntu 的历史 stb_image 回归为 658/666，改用 libjpeg 后候选为 **666/666**，FP16 对照为 665/666（仅 `frame_000571` 被 `1e-6` 直行阈值判为 `straight`）。整块视觉骨干 INT8 仍不达标（B0/B1 分别有 11/666、6/666 方向错误；stem/layer1–4 单独 INT8 均引入新增临界错误）。详见 [`docs/混合量化后续实验总结.md`](docs/混合量化后续实验总结.md) 与 [`docs/metrics.md`](docs/metrics.md) §4.2。
- **StarryOS 真板覆盖范围**：RK3588 与 SG2002 的 StarryOS 路径目前实测到两帧黄金向量（外加 Linux 侧重启自检），尚未在 StarryOS 内核内完成 666 帧全量回归和内存指标采集。
- **任务一未走自研 `act_infer`**：SG2002 路线调用官方 `model_runner` 读取主机预生成的 `.npz`，并用 Python 脚本解析输出（`tools/licheerv/starry_init.c`）；`act_infer` 仅含 ORT 与 RKNN 后端。任务一的板上 JPEG 预处理尚未实现。参考实现 manbo 同样使用 `model_runner` + `.npz`。
- **任务一增量归属与工程缺口**：SG2002 的 ION carveout 路线（含预留区思路）已由参考项目 manbo 公开实现并提交 `.patch`，且其结果更快（见对比表）。本队采用独立的 bump 分配器与 `live` 计数复位方案做了实测验证，但**可 `git apply` 的驱动源码 diff 尚未导出提交**，仓库内暂提供 DT 修改步骤、构建启动流程与修改说明（`tools/licheerv/README.md`）；此外 `starry_init.c` 调用的 `npz_first.py` 解析脚本已补入仓库（`tools/licheerv/npz_first.py`）。SG2002 测试时内核日志仍为 `Info` 级别（串口打印开销未排除）。
- **StarryOS 性能差距未归因**：RK3588 上 StarryOS 的模型加载比 Linux 慢 9–16 倍、推理慢约 2.4 倍，尚未做分段计时拆解（IO、内存映射、ioctl 或内核日志各占多少待测）。

## 与类似项目的同口径对比

以下按**同一任务、同一平台路线**与公开参考仓库对比（对方数字摘自各自公开 README，未在本地重跑对方仓库；详细口径说明见 [`docs/与类似项目对比分析.md`](docs/与类似项目对比分析.md)）：

| 任务路线 | 对比对象与测试环境 | 对方公开结果 | 本队实测 | 客观结论 |
|---|---|---|---|---|
| 任务三：QEMU ORT | `czwdysj/act-starryos-deploy`（QEMU **riscv64** + StarryOS） | 主机离线转 float32 bin；推理 16.29 s / 17.92 s；VmHWM 218,108 kB（约 213 MiB）；程序 12.75 KB | QEMU **aarch64** TCG；**板上 C 端 JPEG 解码 + PIL 缩放 + 归一化 + `stats.json` 解析**；推理约 17.0 s；VmHWM 最大约 330 MiB；双后端程序 370 KB | 推理耗时同量级（ISA 不同），本队内存和程序体积更大；**本队的机制优势是在目标 OS 内完成官方要求的完整预处理流水线**，对方 QEMU 程序依赖主机预转换输入 |
| 任务二：RK3588 NPU | `czwdysj/act-starryos-rk3588`（Orange Pi 5 Plus + StarryOS，SDK 2.4.2a2） | NPU run 均值 **33.76 ms**（fp16）/ **33.61 ms**（hybrid）；模型 **96.95 MiB / 50.23 MiB**；加载 0.89 / 0.80 s；峰值 RSS 25.1 MiB；10 图 | 鲁班猫5 V2 + StarryOS（SDK 2.5.0）：NPU 推理 **51.6–55.7 ms**，加载 **1.8–3.0 s**，模型 **97.15 MiB**，2 黄金帧；另在 Ubuntu 下测得 `rknn_run` 17–22.5 ms | **在 StarryOS 上本队时延与加载速度暂不占优**，且板卡/SDK 版本不同；本队差异在自研 C 程序板上完成 JPEG + PIL 缩放 + `stats.json` 解析（对方提交的 `main.cpp` 读 float bin 并硬编码 `action_min/max`），以及 Linux 侧 666 帧回归与临界帧分析 |
| 任务一：SG2002 TPU | `manbo1234/proj57-starryos-sg2002-act`（SG2002 + StarryOS） | BF16（96 MB）日志降级后 **84 ms**；mixed INT8/BF16 **85 MB、68–71 ms**（余弦 0.99991）；已提交 `sg2002-starryos-tpu-ion-carveout.patch`；`model_runner` + `.npz` | BF16 约 96 MB，Linux **86.2 ms** / StarryOS **91.2–92.4 ms**（日志 Info）；两帧，余弦 0.99999；`.npz` 输入；启动与解析脚本已齐 | **本队复现并验证了该路线，速度与体积暂不及对方公开结果**；增量仅在于独立实现的 bump 分配器与 `phys_to_virt` 映射细节，不能将 ION carveout 方向本身声称为本队首创 |

对比只基于公开材料，未对各参考仓库在相同板卡、相同 SDK 下复测，因此不构成严格的同条件性能评测。

## 增量贡献与复用边界

选型原则：**在方向一致性优先的前提下做系统工程取舍**——宁可保留 fp16 与原生 GELU 也不为体积或算子近似牺牲方向正确，预处理与推理链路在目标 OS 内闭环。

| 增量方向 | 内容 | 证据 / 位置 | 归属边界 |
|---|---|---|---|
| 方向优先的量化选型与分组混合候选 | 对比 w8a8、auto-hybrid、fp16，提交主模型保持 fp16；验证重参数化 ONNX + `backbone.6.1`/`backbone.7.1` INT8 其余 FP16 的当前已验证候选 | `tools/build_rknn.py`、`tools/policies/backbone_tail_int8_rest_fp16.json`、`scripts/build_candidate.sh`、`docs/metrics.md` §4.2、`docs/混合量化后续实验总结.md` | w8a8 的 0.289 余弦是在旧版 `state=0,0` 固定校准下测得，校准脚本现已改为读取 parquet 真实状态，需用新校准集重转模型后重测确认 INT8 上限；候选只覆盖两个残差块，整块骨干 INT8 不达标 |
| 任务二/三板端预处理 | 复刻 PIL 两趟三角滤波定点量化，板上完成缩放与归一化，零依赖解析 `stats.json` | `apps/act_infer/src/act_preprocess.c`、`act_stats.c` | resize 对 PIL 像素逐位一致；JPEG 解码用 stb_image（公有领域/MIT），仍有解码器差异 |
| ORT/RKNN 单程序双后端 | 一份 C11 程序（约 370 KB）支持 ORT CPU 与 RKNN NPU，零拷贝失败回退保护，严格参数校验 | `apps/act_infer/src/` | 推理运行时复用官方 ONNX Runtime（MIT）与 RKNN SDK（Rockchip 专有），不自研推理引擎 |
| 驱动与启动适配 | RK3588 rknpu 单次分配上限 64→128 MiB 补丁已入库；U-Boot `booti` 绕过流程；SG2002 carveout 修改说明与 DT 配置 | `tools/lubancat/rknpu-alloc-cap.patch`、`tools/licheerv/`、`docs/deploy.md` | SG2002 ION carveout 方向参考 manbo 已开源工作，本队为变体实现且源码 diff 待导出；rknpu 上限根因补丁为本队已入库补丁 |
| 验证与门禁 | 黄金向量门禁、666 帧回归脚本、基线感知的 CI 校验、主机端单元测试 | `scripts/`、`tools/regress.py`、`apps/act_infer/tests/` | 全部可执行脚本随仓库开源 |

## 基础版本与第三方组件

内核使用 tgoskits（`rcore-os/tgoskits`）集成的 StarryOS；`scripts/setup_starryos.sh` 默认锁定提交 **`a30dc89`**（对应上游 `dev` 分支附近版本，可用 `--revision` 覆盖）。完整来源与许可列表见 [`docs/THIRD_PARTY.md`](docs/THIRD_PARTY.md)。

| 组件 | 版本 / 提交 | 许可 | 使用方式 |
|---|---|---|---|
| `rcore-os/tgoskits`（StarryOS） | `a30dc89`（脚本默认 `REV`） | Apache-2.0 | StarryOS 内核、`cargo starry` 构建链、板级配置 |
| `chenlongos/proj57`（官方赛题材料） | 赛题仓库 | 赛题材料 | 模型定义 `modeling_act.py`、参考 notebook、checkpoint 与数据集 |
| ONNX Runtime | 1.31.1 | MIT（`third_party/onnxruntime/LICENSE`） | C API 头文件与 aarch64 运行库（随仓库附带） |
| RKNN Toolkit2 / `librknnrt.so` | 2.5.0 | Rockchip 专有（随 SDK 分发） | 模型转换与 NPU 推理（运行库随仓库附带） |
| TPU-MLIR | 1.31 | Apache-2.0 | ONNX → BF16 cvimodel（构建期容器内使用） |
| Pillow（算法参考） | `ImagingResample` | MIT-CMU | 参考其二趟双线性定点重采样与舍入规则，C 代码为本队重写，未复制源文件 |
| stb_image | 单头文件库 | 公有领域 / MIT | JPEG 解码（`apps/act_infer/third_party/stb_image.h`） |

参考仓库 `czwdysj/*`、`manbo1234/*` 均无 LICENSE 文件，本队**仅参考思路、未复制其代码**；借鉴边界见 [`docs/attribution.md`](docs/attribution.md)。

## 快速运行与验证

### 0. 仓库已附带的资产

- 已入库：`librknnrt.so`（2.5.0）、ONNX Runtime aarch64 运行库与头文件、`act_fp16.rknn` 的 **3 个分块**（每个 < 50 MB，共 101,865,934 B）及 SHA-256 清单、两帧黄金图片与全量参考 JSON。
- 未入库、需生成：`model.pt` 与 `act.onnx` / `act_4d.onnx`（用 `scripts/fetch_assets.sh` 和 `tools/export_onnx*.py` 生成）；SG2002 `act_bf16.cvimodel`（用 `scripts/tpu_task1.sh` 在 Docker 中转换生成）。`cvimodel` 不随仓库分发。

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
bash scripts/fetch_assets.sh --frames    # 拉取 666 帧 JPEG 到 apps/act_infer/assets/
bash scripts/ci.sh                       # 构建双后端 act_infer -> 黄金门禁 -> 666 帧回归
```

注意：`ci.sh` 仅在装有 NPU 的 RK3588 真板 Linux 上运行；它的通过判据是**没有基线之外的新增 mismatch / error**（当前已知基线含上述 8 个临界帧，通过时并不表示 666/666 全对）。任务二在 StarryOS 内的部署与 `booti` 启动见 [`docs/task2.md`](docs/task2.md) 与 [`docs/deploy.md`](docs/deploy.md)；4 GB 内存约束验证方法见 [`docs/deploy.md`](docs/deploy.md) 附录。

### 3.1 当前已验证混合量化候选：独立构建、评估与部署

该候选基于全部 LayerNorm 重参数化 ONNX，仅 `backbone.6.1`/`backbone.7.1` INT8、其余 FP16；不替换正式 `apps/act_infer/models/act_fp16.rknn`。完整实验数据与边界说明见 [`docs/混合量化后续实验总结.md`](docs/混合量化后续实验总结.md) 与 [`docs/metrics.md`](docs/metrics.md) §4.2。

```bash
# 1) 独立构建（需 RKNN-Toolkit2 2.5.0 Python 环境；默认读取 build/ 下重参数化 ONNX 与校准集）
RKNN_PYTHON=/path/to/rknn/python \
ONNX_REPARAM=build/act_4d_lnreparam_all.onnx \
CALIB_DATASET=build/rknn/calib/dataset.txt \
bash scripts/build_candidate.sh build/rknn/candidates/backbone_tail_int8
# 产物：build/rknn/candidates/backbone_tail_int8/model.rknn（95,812,046 B）及
#       policy.json / quantization.applied.cfg / step1/ / step2_report.json / build_info.json / 日志

# 2) 固定 PIL 666 帧评测（需 RKNN-Toolkit-Lite2）
PYTHONPATH=build/rknn/mixed_experiments/_shared/vendor/rknnlite \
python3 tools/eval_rknn_mixed.py \
  --model build/rknn/candidates/backbone_tail_int8/model.rknn \
  --out build/rknn/candidates/backbone_tail_int8/eval_report.json \
  --frames-dir official_assets/dataset/videos/observation.images.fpv/chunk-000

# 3) 板端 C 程序端到端与部署（现有二进制直接加载；不覆盖正式 /opt/act）
bash scripts/check_golden.sh ./build/act_infer rknn build/rknn/candidates/backbone_tail_int8/model.rknn
python3 tools/regress.py --binary build/act_infer --backend rknn \
  --model build/rknn/candidates/backbone_tail_int8/model.rknn \
  --frames-dir official_assets/dataset/videos/observation.images.fpv/chunk-000 \
  --reference apps/act_infer/assets/reference_all.json --stats apps/act_infer/assets/stats.json \
  --core 3 --jobs 4 --batch --require-full \
  --out build/rknn/candidates/backbone_tail_int8/regress_c.json
./build/act_infer --backend rknn --model build/rknn/candidates/backbone_tail_int8/model.rknn \
  --stats apps/act_infer/assets/stats.json --image apps/act_infer/assets/frame_000000.jpg \
  --core 3 --warmup 50 --iters 1000 --json
sudo DEST=/opt/act_candidate bash scripts/deploy_board.sh --backend rknn \
  --model build/rknn/candidates/backbone_tail_int8/model.rknn
```

已找到并验证一个可部署的分组混合量化方案：固定 PIL 666 帧方向错误 **0/666**（0/666 表示 666 帧中错误数为 0，不表示没有进行测试）、模型 95,812,046 B、板端单流约 **17.265 ms**（FP16 对照约 20.582 ms）、黄金门禁 2/2；C JPEG 回归历史 stb_image 路径为 658/666，新增 libjpeg 后端后**候选达到 666/666**，FP16 对照为 665/666（仅剩 `frame_000571` 被直行阈值判为 `straight`），原有 8 帧 JPEG 解码差异已消除，原因是解码器而非混合量化新增错误。该结论只适用于 `backbone.6.1 + backbone.7.1`，不能外推为整块视觉骨干均可 INT8。

### 4. QEMU + StarryOS 验证（任务三）

```bash
# 以下在 Linux 主机执行（脚本与编译环境为 Linux 工具链）
python3 -m pip install torch onnx onnxruntime numpy  # 导出 ONNX 所需 Python 依赖
bash scripts/fetch_assets.sh                         # 拉取 model.pt、stats 与 666 帧
python3 tools/export_onnx.py && cp build/act.onnx apps/act_infer/models/act.onnx

bash scripts/setup_starryos.sh                       # 锁定 a30dc89 编译 StarryOS 并准备 Debian rootfs
cmake -S apps/act_infer -B build -DACT_BACKEND_ORT=ON -DACT_BACKEND_RKNN=ON
cmake --build build -j"$(nproc)"                     # aarch64 Linux 原生编译；x86_64 主机需加 -DCMAKE_C_COMPILER=aarch64-linux-gnu-gcc 交叉编译
bash scripts/inject_rootfs.sh ~/tgoskits/target/axbuild/rootfs/rootfs-aarch64-debian.img --backend ort
bash scripts/run_qemu.sh --work-dir ~/tgoskits       # 自动启动并断言 pass=2 fail=0，通过返回 0
```

逐条前置条件（musl 交叉工具链、`rust-objcopy` 等）与踩坑说明见 [`docs/task3.md`](docs/task3.md)。

## 提交记录与仓库规模

赛题要求提供多次真实提交记录。本仓库自 2026-12-03 起持续提交，共 **160** 次提交，覆盖模型分块入库、驱动补丁、量化实验、板端验证与文档口径统一；提交历史中同时包含各阶段的实验分支与备份分支，可追溯每个指标结论的产出时点。

| 项 | 值 |
|---|---|
| 提交次数 | 160（2026-12-03 ~ 2026-12-25） |
| 基线锁定 | `rcore-os/tgoskits` @ `a30dc89`（`scripts/setup_starryos.sh` 默认 `REV`） |
| 随仓库分发的二进制 | `librknnrt.so` 2.5.0、ONNX Runtime aarch64 运行库、`act_fp16.rknn` 三分块（共 101,865,934 B） |
| 需自行生成的资产 | `model.pt` / ONNX（`scripts/fetch_assets.sh`、`tools/export_onnx*.py`）、SG2002 `cvimodel`（`scripts/tpu_task1.sh`） |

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
  licheerv/            SG2002 DT / FIT / 启动程序源码与 carveout 修改说明（驱动 diff 待导出）
  tpuc/                TPU-MLIR 1.31 容器构建文件
scripts/               部署、rootfs 注入、QEMU 启动断言、CI、模型拼接、候选构建与门禁脚本
third_party/onnxruntime/  ORT 头文件、aarch64 运行库与 MIT LICENSE
docs/  report/  slides/  video/   设计文档、技术报告、幻灯片与演示视频说明
patches/               预留目录（当前无内容；已入库补丁位于 tools/lubancat/）
```

## 后续工作（按优先级）

1. **补齐提交硬缺口**：录制三平台演示视频，上传百度网盘并将链接与提取码回填到本 README 和 `video/演示视频说明.md`。
2. **消除 8 帧方向差异**：已在 `act_preprocess.c` 引入 `ACT_USE_LIBJPEG=ON` 后端（找不到库自动回退 `stb_image`），候选 C JPEG 回归达 666/666；仍需导出并提交 SG2002 驱动 `.patch` 文件。
3. **补全目标 OS 数据**：在 StarryOS 内补测 RK3588 / SG2002 的运行时内存、1000 次稳定性与 666 帧回归；将 SG2002 内核日志降至 `Warn` 后重测时延；给 SG2002 增加板上 C 预处理或自研 C 推理封装。
4. **机制归因与校准重测**：当前已验证混合候选是在固定 `state=[0,0]` 校准集下得到的（见 §3.1）；`tools/make_calib_dataset.py` 已改为读取 parquet 真实 `observation.state`，需重生成校准集、重转 w8a8 / 混合量化并重测精度，并继续评估 StarryOS 上候选与 fp16 的加载/推理差距（9–16× / 约 2.4×）及分段计时归因。
5. 更长远的工程扩展（相机连续取流、流水线并发、接入机械臂闭环控制）不在本次提交范围内。

## 开源协议与 AI 使用

源代码以 Apache License 2.0 授权（`LICENSE`）；文档与答辩材料以 CC BY-SA 4.0 授权（`LICENSE-docs`，涵盖 `docs/`、`report/`、`slides/` 与 `video/`）。随仓库分发的第三方二进制和头文件遵循各自许可（见 `third_party/README.md` 与 `docs/THIRD_PARTY.md`）。

AI 辅助范围、工具与版本、代表性提示词及人工核验方式见 [`docs/AI使用说明.md`](docs/AI使用说明.md) 与 [`docs/attribution.md`](docs/attribution.md)。
