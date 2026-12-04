# act_infer —— ACT 模型在 StarryOS 上的部署（proj57）

2026 全国大学生计算机系统能力大赛 · 操作系统设计赛 · 中西部与华南区域赛
功能挑战赛道 · proj1「面向具身智能的国产操作系统 ACT 模型适配与实时推理优化」

一份 C 程序，两个推理后端，覆盖**任务二（RK3588 NPU）**与**任务三（QEMU CPU）**。

## 核心结果

图1：官方黄金向量（`infer.ipynb` 标注，评审第一优先级）

| 帧 | 期望 | PyTorch 参考 | ORT CPU | RKNN NPU fp16 |
|---|---|---|---|---|
| `frame_000000` | left | `-0.001581 / +0.007236` | `-0.001611 / +0.007257` ✅ | `-0.001599 / +0.007373` ✅ |
| `frame_000227` | right | `+0.006117 / -0.000452` | `+0.006096 / -0.000456` ✅ | `+0.006201 / -0.000391` ✅ |

图2：全量 666 帧回归（读 JPEG 原图，预处理全部在板上完成）

| 后端 | 一致率 | **非临界帧一致率** | 平均推理 | 峰值 RSS | 模型体积 |
|---|---|---|---|---|---|
| ORT CPU | 98.80% (658/666) | **100%** (623/623) | 411.6 ms※ | 241 MB | 194 MB |
| RKNN NPU fp16 | 98.80% (658/666) | **100%** (623/623) | **20.9 ms** | **115 MB** | 98 MB |
| QEMU TCG + ORT | 2 帧 PASS | — | 25.7 s | 319 MB | 194 MB |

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
| [指标表](docs/metrics.md) | 官方要求的 5 项指标 + 三种量化方案对照 |
| [全量回归](docs/regression.md) | 666 帧逐帧结果、临界帧分析 |
| [预处理一致性](docs/preprocess.md) | 与 torchvision 的逐位对齐与剩余差异来源 |
| [部署指南](docs/deploy.md) | 真板 / QEMU StarryOS 完整步骤 |
| [任务一](docs/task1.md) | SG2002 TPU 可复现流程（未做板端验证） |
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
