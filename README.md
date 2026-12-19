# 面向具身智能的国产操作系统 ACT 模型适配与实时推理优化

> 在 StarryOS 上以一份 C 程序承载 ACT 模型的双后端推理与三平台部署

全国大学生计算机系统能力大赛 · 操作系统设计赛 · 功能挑战赛道（中西部与华南区域赛）

| 项 | 内容 |
|---|---|
| 赛题编号 | proj57（功能挑战赛道项目编号 proj1，工程型，难度 A） |
| 目标平台 | QEMU aarch64 / RK3588（鲁班猫5）/ SG2002（LicheeRV Nano） |
| 参赛队伍 | 朝朝暮暮队（队伍 ID：T2026105649912854） |
| 参赛学校 | 华南农业大学 |
| 队　　员 | 邱子钊（队长）、吴家宝、乔馨雅 |
| 指导教师 | 王金凤 |
| 开源协议 | 源代码 Apache-2.0，文档与答辩材料 CC BY-SA 4.0 |

本工作面向具身智能场景下的动作生成任务，将 ACT（动作分块 Transformer）模型适配至以 Rust 实现的国产操作系统 StarryOS。模型由单帧相机图像与机器人关节状态经预处理后，在推理后端上输出一段动作序列。本工作以一份遵循 C11 的推理程序承载 ONNX Runtime 与 RKNN 两个后端，先后在 QEMU（任务三）、RK3588（任务二）与 SG2002（任务一）三条路径上跑通，预处理在板端完成，检测结果与 Linux 一致。在 RK3588 的片上 NPU 上，fp16 模型的单帧推理时延为 20.9 ms，666 帧全量回归的非临界帧一致率达 100%；在 SG2002 上，BF16 模型与 fp32 参考的余弦相似度达 0.99999。

## 提交材料

初赛要求的各项材料如下，其余说明文档见后文。

| 材料 | 入口 | 状态 |
|---|---|---|
| 设计方案文档 | 📄 [`docs/设计方案（区域赛）.md`](docs/设计方案（区域赛）.md) | ✅ |
| 技术报告 | 📁 [`report/sections/技术报告.md`](report/sections/技术报告.md) | ✅ |
| 进展汇报幻灯片 | 📑 [`slides/汇报幻灯片.html`](slides/汇报幻灯片.html) | ✅ |
| 作品演示视频 | 🎬 百度网盘：`<待补分享链接>`（提取码 `<待补>`），说明见 [`video/演示视频说明.md`](video/演示视频说明.md) | 待录 |

## 基础版本

本工作在若干开源项目的基础上展开，相关依赖在首次提交中即予标注。操作系统内核基于 rcore-os/tgoskits 的 dev 分支，该仓库集成了 StarryOS 与 ArceOS 的组件并提供 Debian rootfs 与板级配置；模型定义来自官方赛题仓库 chenlongos/proj57；推理运行时采用 ONNX Runtime 官方 aarch64 预编译包，NPU 与 TPU 模型分别由 rknn-toolkit2 与 TPU-MLIR 转换。

| 基础版本 | 仓库 | 基线 |
|---|---|---|
| 操作系统内核 | rcore-os/tgoskits @ `dev` | 见 [`docs/THIRD_PARTY.md`](docs/THIRD_PARTY.md) |
| 模型定义 | chenlongos/proj57 | 官方赛题仓库 |
| 推理运行时 | ONNX Runtime 1.31.1 | 官方 aarch64 预编译包 |
| NPU 模型转换 | airockchip/rknn-toolkit2 | 转换为 RKNN 格式 |
| TPU 模型转换 | sophgo/tpu-mlir | 转换为 BF16 cvimodel |

## 完成情况

本工作沿"先打通参考链路、再逐平台适配、最后对齐精度与实时性"的路径推进，三条赛题路径均已实测通过。

| 阶段 | 状态 | 说明 |
|---|---|---|
| 宿主机参考链路 | ✅ | 导出静态 ONNX，与 PyTorch 数值一致；C 程序通过黄金向量校验 |
| 任务三 QEMU aarch64 | ✅ | StarryOS 加载 Debian rootfs，CPU 跑完整推理，两帧黄金向量 PASS |
| 任务二 RK3588 NPU | ✅ | Linux 与 StarryOS 双路径跑通，NPU 推理 20.9 ms，回归非临界帧 100% |
| 任务一 SG2002 TPU | ✅ | Linux 与 StarryOS 双路径跑通，BF16 推理 86–92 ms，余弦 0.99999 |

初赛要求的各项提交物及其在本仓库中的位置如下。

| 提交物 | 位置 | 状态 |
|---|---|---|
| 设计方案等开发文档 | [`docs/设计方案（区域赛）.md`](docs/设计方案（区域赛）.md) 及 `docs/` 下各说明 | ✅ |
| 项目源代码 | `apps/act_infer/` 推理程序、`tools/` 与 `scripts/` | ✅ |
| 功能、性能与创新性分析（含类似项目对比）| [`docs/metrics.md`](docs/metrics.md) 与 [`docs/与类似项目对比分析.md`](docs/与类似项目对比分析.md) | ✅ |
| 进展汇报幻灯片（含分工、进度与 AI 使用）| [`slides/汇报幻灯片.html`](slides/汇报幻灯片.html) | ✅ |
| 演示视频 | [`video/演示视频说明.md`](video/演示视频说明.md) | 待录 |
| 多次真实提交记录 | 本仓库提交历史 | ✅ |

## 关键结果

三条路径采用同一份 C 可执行程序与同一套预处理，加载相同的模型权重，使观察到的差异尽可能归结于推理后端与操作系统本身。预处理环节复刻了 PIL 的两趟三角滤波重采样，使板上结果与 torchvision 参考的像素差异不超过 1 LSB（2.1% 像素），从源头消除预处理不一致导致的方向翻转。量化方案上，w8a8 全 int8 出现输出塌缩，混合量化余弦仅 0.979 且部分帧方向翻转，故主用 fp16；黄金向量方面，两帧期望方向在 PyTorch 参考、ORT、RKNN 与 QEMU 上均判定正确。

| 帧 | 期望 | PyTorch 参考 | ORT CPU | RKNN NPU fp16 | QEMU+StarryOS |
|---|---|---|---|---|---|
| `frame_000000` | left | `-0.001581 / +0.007236` | `-0.001611 / +0.007257` ✅ | `-0.001599 / +0.007373` ✅ | `-0.001611 / +0.007257` ✅ |
| `frame_000227` | right | `+0.006117 / -0.000452` | `+0.006096 / -0.000456` ✅ | `+0.006201 / -0.000391` ✅ | `+0.006096 / -0.000456` ✅ |

（首步 `left_vel / right_vel`，方向与参考一致）

全量 666 帧回归在板端读 JPEG 原图、预处理全部在板上完成，各后端一致率与实时性如下。

| 后端 | 一致率 | 非临界帧一致率 | 平均推理 | 内存（稳态 / 峰值） | 模型体积 |
|---|---|---|---|---|---|
| RKNN NPU fp16 | 98.80% (658/666) | 100% (623/623) | 20.9 ms | 110 / 207 MB | 98 MB |
| ORT CPU | 98.80% (658/666) | 100% (623/623) | 72 ms（稳态） | 294 / 294 MB | 194 MB |
| QEMU TCG + ORT（任务三） | 2 帧 PASS | — | 17 s | 329 MB | 194 MB |
| SG2002 BF16（任务一） | 两帧全对 | — | 86–92 ms | — | 96 MB |

需要客观指出，两个后端的 8 个误判帧完全相同，且全部落在参考 `|left−right| < 5e-4` 的临界帧上（本质接近直行），差异来自 JPEG 解码器而非量化，故非临界帧一致率为 100%；RKNN 的 207 MB 峰值来自模型加载时的临时缓冲，稳态为 110 MB，连续 1000 次推理无增长；ORT 的 72 ms 为单次稳态推理，若含 6 路并发下每帧重载模型的开销则为 411.6 ms。上述口径均记录于 [`docs/metrics.md`](docs/metrics.md) 与 [`docs/regression.md`](docs/regression.md)。

## Linux 4GB 内存约束（RK3588）

赛题任务二的 RK3588 平台为 4GB 内存，而本队测试机鲁班猫 5 V2 为 16GB。为避免在 16GB 环境下掩盖内存问题，Linux 侧验证通过内核启动参数 `mem=4G` 将可用普通内存限制为与赛题一致的 4GB（保留的 CMA 仍约 256MB）：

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

预期 `MemTotal` 从 16GB 机的约 15.6GiB 降为约 3.6–3.9GiB（扣除内核/CMA 保留内存），`CmaTotal` 仍约 256MB。在该 4GB 环境下重新运行黄金向量、666 帧回归与长跑内存测试：

```bash
export LD_LIBRARY_PATH=$PWD/third_party/onnxruntime/lib/aarch64:$PWD/apps/act_infer/third_party/rknpu2:$LD_LIBRARY_PATH
bash scripts/check_golden.sh ./build/act_infer rknn apps/act_infer/models/act_fp16.rknn
bash scripts/fetch_assets.sh --frames
bash scripts/ci.sh
```

本仓库推理程序在 RK3588 上的实测峰值为 RKNN 207MB / ORT 294MB（见 [`docs/metrics.md`](docs/metrics.md)），远低于 4GB 上限；限制后仍通过黄金向量与全量回归，证明对应代码可在赛题 4GB 内存约束下运行。如需恢复 16GB 限制，删除 `bootargs` 行中的 `mem=4G` 并重启即可。

## 增量贡献

本队在上述基础上的增量贡献见下表。内核与驱动层面的修改以补丁形式保留于 `tools/` 与 `patches/`，应用与工具链随本仓库一同提交，暂未上游合并。

| 贡献 | 位置 | 形式 |
|---|---|---|
| 双后端推理程序，ORT / RKNN 可切换，零依赖 stats 解析 | `apps/act_infer/src/` | 随仓库提交 |
| 预处理逐位对齐，复刻 PIL 两趟三角滤波 | `apps/act_infer/src/act_preprocess.c` | 随仓库提交 |
| 量化方案选型，fp16 主用、混合量化备选的三方案对照 | `tools/build_rknn.py`、`docs/metrics.md` | 随仓库提交 |
| rknpu 单次分配上限 64→128 MiB | `tools/lubancat/rknpu-alloc-cap.patch` | 补丁保留 |
| ION 105 MiB carveout 与固定区分配器（SG2002） | `tools/licheerv/` | 补丁保留 |
| U-Boot `booti` 绕过 FIT `bootm` 缺陷的启动流程 | `docs/deploy.md` | 流程与补丁保留 |
| 黄金向量门禁、666 帧回归与主机端单元测试 | `scripts/`、`apps/act_infer/tests/` | 随仓库提交 |

## 目录结构

```
apps/act_infer/           ACT 推理程序（C11，双后端）
  src/                      act_main.c / act_preprocess.c / act_backend_ort.c
                            / act_backend_rknn.c / act_stats.c
  third_party/              stb_image.h、rknn_api.h、librknnrt.so 2.5.0
  models/                   act_fp16.rknn 分块（part-00/01/02 + sha256，自动拼接；act.onnx 按需生成）
  assets/                   stats.json、黄金帧、全量参考、回归原始数据
  tests/                    主机端单元测试（core / cli / regress / inject_rootfs / build_rknn）
  scripts/build_host.sh     宿主机 / 板端一键构建
  configs/                  板级配置（基于 tgoskits）
tools/                    主机侧工具（ONNX 导出、RKNN 转换、666 帧回归、TPU 预处理）
scripts/                  门禁与部署（setup_starryos / run_qemu / inject_rootfs
                            / deploy_board / check_golden / ci）
docs/                     指标 / 回归 / 预处理 / 部署 / 任务 / 借鉴来源与 AI 说明 / 设计方案
patches/                  对 tgoskits 等的补丁
report/sections/          技术报告源
slides/                   汇报幻灯片
video/                    演示视频说明
third_party/              ONNX Runtime 头文件与 aarch64 运行库
```

## 后续工作

系统层面仍有几处可推进。RK3588 的 NPU 多核可独立工作，当前的串行点在于设备锁在整个推理期间被持有，一个以每核队列与中断组织的并发完成路径是进一步提升吞吐的结构前提；混合量化尚未达标，可结合逐层精度探针定位敏感层、以更细的混合策略在体积与精度间取得平衡；ORT 在 QEMU TCG 下的推理主要受解释执行开销限制，可评估更轻量的算子实现或纯 Rust 运行时作为对照。

应用层面规划了以下方向。

- 将三平台已跑通的单帧推理扩展为连续动作序列输出，接入真实机械臂完成闭环控制。
- 引入相机连续取流与流水线调度，把单帧时延转化为稳定的端到端控制频率。
- 完善演示视频与技术报告，补齐评审所需的全部材料。

## 其它文档

`docs/` 目录下的说明文档如下。

| 类别 | 文件 |
|---|---|
| 快速运行手册 | [`docs/快速运行手册.md`](docs/快速运行手册.md) |
| 设计方案（区域赛） | [`docs/设计方案（区域赛）.md`](docs/设计方案（区域赛）.md) |
| 指标表 | [`docs/metrics.md`](docs/metrics.md) |
| 全量回归 | [`docs/regression.md`](docs/regression.md) |
| 预处理一致性 | [`docs/preprocess.md`](docs/preprocess.md) |
| 部署指南 | [`docs/deploy.md`](docs/deploy.md) |
| 与类似项目对比分析 | [`docs/与类似项目对比分析.md`](docs/与类似项目对比分析.md) |
| 开发问题与解决记录 | [`docs/问题与解决记录.md`](docs/问题与解决记录.md) |
| 基础版本与增量贡献 | [`docs/基础版本与增量贡献.md`](docs/基础版本与增量贡献.md) |
| 借鉴来源 | [`docs/attribution.md`](docs/attribution.md) |
| 第三方组件与许可 | [`docs/THIRD_PARTY.md`](docs/THIRD_PARTY.md) |
| AI 使用说明 | [`docs/AI使用说明.md`](docs/AI使用说明.md) |

## 构建与运行

完整的工具链、编译、刷板与基准运行步骤见 [`docs/快速运行手册.md`](docs/快速运行手册.md)。主机端单元测试不依赖模型与 NPU，可在普通主机上直接运行。

```bash
# 主机端单元测试
bash apps/act_infer/tests/run_tests.sh

# 构建（ORT 与 librknnrt 已随仓库附带）
bash apps/act_infer/scripts/build_host.sh

# 黄金向量门禁（仓库自带 act_fp16.rknn，任务二开箱可用）
export LD_LIBRARY_PATH=$PWD/third_party/onnxruntime/lib/aarch64:$PWD/apps/act_infer/third_party/rknpu2:$LD_LIBRARY_PATH
bash scripts/check_golden.sh ./build/act_infer rknn apps/act_infer/models/act_fp16.rknn

# 一键复现：构建 + 门禁 + 666 帧回归
bash scripts/fetch_assets.sh --frames
bash scripts/ci.sh
```

### 模型分块与无损拼接（单文件上传限制 ≤50MB）

完整 `apps/act_infer/models/act_fp16.rknn` 约 98MB，超过部分上传渠道的单文件 50MB 限制。仓库将原模型**无损拆分**为 3 个分块提交，每个分块均小于 50MB：

```text
apps/act_infer/models/act_fp16.rknn.part-00   # 40 MiB
apps/act_infer/models/act_fp16.rknn.part-01   # 40 MiB
apps/act_infer/models/act_fp16.rknn.part-02   # 约 17 MiB
apps/act_infer/models/act_fp16.rknn.sha256    # 完整模型 SHA-256
```

拼接与校验由 `scripts/assemble_model.sh` 完成；`build_host.sh`、`check_golden.sh`、`deploy_board.sh`、`inject_rootfs.sh` 与 `selftest.sh` 会在模型缺失或被改坏时自动拼接并校验 SHA-256，也可手动执行：

```bash
bash scripts/assemble_model.sh apps/act_infer/models/act_fp16.rknn
```

拼接结果与原 98MB 模型逐字节一致（SHA-256 `7b6da13bcd8291cbdd821a2f459c1028098edb64af37dcbb4cf89b53ce2e3701`），**无任何精度损失**；拼接生成的 `act_fp16.rknn` 已在 `.gitignore` 中，不重复入库。

## 开源协议

源代码以 Apache License 2.0 授权，沿用上游 tgoskits 的协议，见 [`LICENSE`](LICENSE)。文档与答辩材料以 Creative Commons Attribution-ShareAlike 4.0 授权，涵盖 `docs/`、`report/`、`slides/` 与 `video/`，见 [`LICENSE-docs`](LICENSE-docs)。第三方组件的出处与许可逐条记录于 [`docs/THIRD_PARTY.md`](docs/THIRD_PARTY.md)。

## AI 使用

本工作系统性地使用了 AI 工具辅助开发。所用场景、AI 成果范围、人工核验与修改，以及各部分的验证方式，见 [`docs/AI使用说明.md`](docs/AI使用说明.md) 与 [`docs/attribution.md`](docs/attribution.md)。
