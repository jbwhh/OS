# act_infer —— ACT 模型在 StarryOS 上的部署（proj57）

2026 全国大学生计算机系统能力大赛 · 操作系统设计赛 · 中西部与华南区域赛
功能挑战赛道 · proj1「面向具身智能的国产操作系统 ACT 模型适配与实时推理优化」

一份 C 程序，两个推理后端。**赛题三（QEMU）已完成并实测通过**；赛题二（RK3588 NPU）
在 Linux 与 StarryOS 上均已跑通（StarryOS：两帧方向全对，55.7 / 51.6 ms）；赛题一
（SG2002 TPU）已在 LicheeRV Nano 上跑通 Linux 与 StarryOS 双路径（BF16，86–92 ms，两帧方向全对）。

## 赛题三：QEMU 中跑通 ACT（已完成）

在 QEMU aarch64 上启动 StarryOS，加载 Debian rootfs，用 CPU 跑完整推理：

```
ACT_GOLDEN_START backend=ort
kernel=Linux 10.0.0
preprocess_ms=63.4                 <- JPEG 解码 + 缩放 + 归一化，全部在客户机内
model_load_ms=45373.1
inference_ms=50743.4 (iters=3, avg=16914.5)
first_step left_vel=-0.001611 right_vel=+0.007257   -> direction=left
first_step left_vel=+0.006096 right_vel=-0.000456   -> direction=right
ACT_GOLDEN_RESULT pass=2 fail=0 backend=ort
```

一键复现：

```bash
bash scripts/setup_starryos.sh      # 工具链 + tgoskits + rootfs + 编译内核
bash scripts/inject_rootfs.sh ~/tgoskits/target/axbuild/rootfs/rootfs-aarch64-debian.img --backend ort
bash scripts/run_qemu.sh            # 启动并按 pass/fail 返回退出码
```

详见 [docs/task3.md](docs/task3.md)。

## 赛题二：RK3588 NPU

在鲁班猫5 V2（RK3588）的 Linux 上实测完成；NPU 推理 17–21 ms，666 帧回归 98.80%
（非临界帧 100%）。

**StarryOS 侧也已跑通**（2026-12-13，v1.4）：两帧方向 correct（left/right），
平均 55.7 / 51.6 ms，`rc=0`。启动需要自定义 FIT + U-Boot 手工命令（该 U-Boot
的 FIT `bootm` 路径有缺陷，用 `booti` 绕过）。根因、补丁与完整命令见
[docs/deploy.md](docs/deploy.md) §5。

## 赛题一：SG2002 TPU（Linux 已实测）

在 LicheeRV Nano（SG2002，256 MB）上跑通 ACT BF16 cvimodel：
**86.2 ms/次（11.6 FPS）**，两帧黄金向量方向全对，与 fp32 余弦相似度 **0.99999**。
关键结论：GELU 必须保留，改 ReLU 会把 `frame_000227` 判反。
转换流程与板端命令见 [docs/task1.md](docs/task1.md)。**StarryOS 侧也已跑通**：
通过 DT 预留 105 MiB carveout + 驱动固定区分配器解决 96 MB 模型的 ION 分配，
两帧方向全对（92.4 / 91.2 ms），数值与 Linux 逐位一致——见 §6 与
[`tools/licheerv/`](tools/licheerv/)。

## 核心结果

图1：官方黄金向量（`infer.ipynb` 标注，评审第一优先级）

| 帧 | 期望 | PyTorch 参考 | ORT CPU | RKNN NPU fp16 | QEMU+StarryOS |
|---|---|---|---|---|---|
| `frame_000000` | left | `-0.001581 / +0.007236` | `-0.001611 / +0.007257` ✅ | `-0.001599 / +0.007373` ✅ | `-0.001611 / +0.007257` ✅ |
| `frame_000227` | right | `+0.006117 / -0.000452` | `+0.006096 / -0.000456` ✅ | `+0.006201 / -0.000391` ✅ | `+0.006096 / -0.000456` ✅ |

图2：全量 666 帧回归（读 JPEG 原图，预处理全部在板上完成）

| 后端 | 一致率 | **非临界帧一致率** | 平均推理 | 内存（稳态 / 峰值） | 模型体积 |
|---|---|---|---|---|---|
| ORT CPU | 98.80% (658/666) | **100%** (623/623) | 411.6 ms※ | 294 / 294 MB | 194 MB |
| RKNN NPU fp16 | 98.80% (658/666) | **100%** (623/623) | **20.9 ms** | **110 / 207 MB** | 98 MB |
| QEMU TCG + ORT（赛题三） | 2 帧 PASS | — | 17 s | 329 MB | 194 MB |

> 内存为 VmRSS / VmHWM（2026-12-13 实测）。RKNN 的 207 MB 峰值来自模型加载时的
> 98 MB 临时缓冲，稳态 110 MB；连续 1000 次推理无增长（见 [指标表](docs/metrics.md) §8）。

※ 该数字包含 6 路并发下每帧重新加载 194 MB 模型的开销；单次稳态推理为 **72 ms**。

> 两个后端的 8 个误判帧**完全相同**，且全部落在参考 `|left−right| < 5e-4` 的临界帧上
> （参考值 2.6e-05 ~ 1.6e-04，本质接近直行）。差异来自 JPEG 解码器，与量化无关。
> 详见 [预处理一致性](docs/preprocess.md)。

## 目录结构

```
act_infer/                推理程序（C11）
  src/act_main.c            参数解析、计时、/proc/self/status 内存统计、JSON/文本输出
  src/act_preprocess.c      stb_image JPEG 解码 + PIL 逐位兼容缩放 + ImageNet 归一化
  src/act_backend_ort.c     ONNX Runtime C API 后端（任务三）
  src/act_backend_rknn.c    RKNN C API 后端（任务二）
  src/act_stats.c           官方 stats.json 最小解析器（零依赖）
  third_party/              stb_image.h、rknn_api.h、librknnrt.so 2.5.0
tools/                    主机侧工具
  common.py / freeze_reference.py / export_onnx.py / export_onnx4d.py
  make_calib_dataset.py     RKNN 校准集（用真实 state，非常量）
  build_rknn.py             ONNX → RKNN（fp16 / 混合量化）
  regress.py                666 帧全量回归
  prepare_tpu_onnx.py       任务一 TPU-MLIR 预处理
  fetch_frames.sh           拉取数据集 666 帧
scripts/                  门禁与部署
  setup_starryos.sh         赛题三：从零准备 tgoskits + rootfs + 内核
  run_qemu.sh               赛题三：启动 StarryOS 并按 pass/fail 断言
  inject_rootfs.sh          把程序与模型注入 rootfs（QEMU 用）
  deploy_board.sh           真板部署（写 Linux 根分区，不走镜像）
  check_golden.sh           黄金向量门禁
models/                   act_fp16.rknn (98 MB，提交版；混合量化模型按 docs/metrics.md §4 生成)
assets/                   stats.json、黄金帧、全量参考、回归原始数据
docs/                     指标 / 回归 / 预处理 / 部署 / 任务一 / 借鉴来源与 AI 说明
```

## 快速开始

```bash
# 依赖：gcc、cmake、aarch64 Linux。ORT 与 librknnrt 已随仓库附带。

# 1) 编译（可只编一个后端，缩小体积）
cmake -S act_infer -B build -DACT_BACKEND_ORT=ON -DACT_BACKEND_RKNN=ON
cmake --build build -j8

# 2) 运行库路径
export LD_LIBRARY_PATH=$PWD/third_party/onnxruntime/lib/aarch64:$PWD/act_infer/third_party/rknpu2:$LD_LIBRARY_PATH

# 3) 黄金向量门禁（方向不对即非 0 退出）
#    NPU：仓库自带模型，克隆后立即可跑
bash scripts/check_golden.sh ./build/act_infer rknn models/act_fp16.rknn

#    CPU：需先生成 models/act.onnx（见下方「模型生成」，194 MB 不入库）
bash scripts/check_golden.sh ./build/act_infer ort  models/act.onnx

# 4) 全量回归（需先拉取 666 帧：bash scripts/fetch_assets.sh --frames）
python3 tools/regress.py --binary ./build/act_infer --backend rknn \
  --model models/act_fp16.rknn --core 3 --jobs 2
```

## 模型生成

仓库**自带** `models/act_fp16.rknn`（98 MB），任务二开箱可用。

`models/act.onnx`（194 MB，任务三 CPU 路径用）不入库，按下面生成：

```bash
bash scripts/fetch_assets.sh        # 官方 checkpoint + 数据集 + 666 帧
python3 tools/freeze_reference.py --all
python3 tools/export_onnx.py        # -> build/act.onnx
python3 tools/export_onnx4d.py      # -> build/act_4d.onnx（RKNN 转换用）
cp build/act.onnx models/act.onnx   # 供 check_golden.sh / inject_rootfs.sh 使用
```

## 文档

| 文档 | 内容 |
|---|---|
| [赛题三](docs/task3.md) | QEMU 一键复现、实测输出、三个必须知道的坑 |
| [赛题二](docs/task2.md) | Linux + StarryOS 实测、rknpu 64 MiB 上限根因、booti 启动流程 |
| [指标表](docs/metrics.md) | 官方要求的 5 项指标 + 三种量化方案对照 |
| [全量回归](docs/regression.md) | 666 帧逐帧结果、临界帧分析 |
| [预处理一致性](docs/preprocess.md) | 与 torchvision 的逐位对齐与剩余差异来源 |
| [部署指南](docs/deploy.md) | 真板 / QEMU StarryOS 完整步骤 |
| [任务一](docs/task1.md) | SG2002 TPU：BF16 cvimodel、板端 86 ms、GELU 不能改 ReLU |
| [上传到 GitHub](docs/upload.md) | 体积实测、令牌认证、推送 / LFS 方案、克隆自检 |
| [借鉴来源与 AI 使用说明](docs/attribution.md) | 逐条来源 + AI/人工分工 |

## 许可

代码 Apache-2.0（`LICENSE`），文档 CC-BY-SA 4.0。
`third_party/stb_image.h` 公有领域 / MIT；`librknnrt.so`、`rknn_api.h` 版权归 Rockchip。
详见[借鉴来源](docs/attribution.md)。

## 一键复现

```bash
bash scripts/fetch_assets.sh --frames   # 拉 666 帧（只需一次）
bash scripts/ci.sh                       # 构建 + 门禁 + 全量回归
```

预期输出 `GOLDEN PASS (2/2)` 与 `accuracy: 0.987988`（非临界帧 100%）。
