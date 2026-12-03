# 指标表

所有数据来自同一块鲁班猫5 V2（RK3588，8 核，Ubuntu 22.04 arm64，内核 6.1.172），
同一份 C 程序 `act_infer`，同一批官方数据集帧。

## 1. 黄金向量（官方 infer.ipynb 标注，评审第一优先级）

| 帧 | 期望 | PyTorch 参考 | ORT-CPU | RKNN-NPU fp16 | RKNN-NPU 混合量化 |
|---|---|---|---|---|---|
| `frame_000000` | left | `-0.001581 / +0.007236` | `-0.001611 / +0.007257` | `-0.001599 / +0.007373` | 见 §4 |
| `frame_000227` | right | `+0.006117 / -0.000452` | `+0.006096 / -0.000456` | `+0.006201 / -0.000391` | 见 §4 |

四项方向判定全部与参考一致。

## 2. 性能

| 后端 | 预处理 | 模型加载 | 单次推理 | 峰值 RSS | 模型体积 |
|---|---|---|---|---|---|
| ORT CPU | 5 ms | 550 ms | 72 ms | 241 MB | 194 MB (fp32 ONNX) |
| RKNN NPU fp16 | 5 ms | 210 ms | **17–19 ms** | **115 MB** | 98 MB |
| RKNN NPU int8 | 5 ms | 105 ms | 12.5 ms | 66 MB | 53 MB |
| RKNN NPU auto-hybrid | 5 ms | 105 ms | 12.9 ms | 66 MB | 95 MB |
| QEMU TCG + ORT（任务三） | 60 ms | 37 s | 25.7 s | 319 MB | 194 MB |

NPU 相对 CPU 加速 **约 4 倍**；QEMU 环境无硬件加速，耗时仅作功能性验证。

## 3. 全量回归（666 帧，判据 = 与 PyTorch 参考方向一致）

见 `docs/regression.md`（由 `tools/regress.py` 生成）。

## 4. 混合量化精度取舍

RK3588 的 `w8a8` 全 int8 在本模型上输出塌缩（余弦相似度 0.29），
方向判定出错，因此**不作为可提交方案**。

RKNN 的 `build(auto_hybrid=True)` 会逐层比较，把损失大的层回退 float16，
模型体积 95 MB、速度 12.9 ms，余弦相似度提升到 0.979–0.9999。
部分帧（如 `frame_000050`，接近静止工况）仍未达 0.999，故最终提交仍以 **fp16** 为主模型。

| 方案 | 体积 | 延迟 | 最小余弦 | 方向正确 | 是否提交 |
|---|---|---|---|---|---|
| **fp16** | 98 MB | 17–19 ms | **0.99986** | ✅ | **✅ 提交版** |
| 全 int8 (`w8a8`) | 53 MB | 12.5 ms | 0.289 | ❌ | 否 |
| auto-hybrid | 95 MB | 12.9 ms | 0.979 | 部分 | 否 |

复现（需 checkpoint 与校准集）：
```bash
python3 tools/build_rknn.py fp16   --onnx build/act_4d.onnx --out models/act_fp16.rknn
python3 tools/build_rknn.py hybrid --onnx build/act_4d.onnx --out models/act_hybrid.rknn \
                                   --calib build/rknn/calib/dataset.txt
```

> 校准集的 state 必须取自 parquet 的真实值（`tools/make_calib_dataset.py`）。
> 早期版本用常量 `state=0,0` 生成校准集，int8 量化尺度严重偏窄，
> 是导致输出塌缩的原因之一。

## 6. 官方要求项对照

赛题 README 明确要求文档包含下列 5 项，逐条对应：

| 要求 | 值 | 出处 |
|---|---|---|
| 可执行文件大小 | **370 KB**（`build/act_infer`，含 ORT + RKNN 双后端） | §2 |
| 模型大小 | fp32 ONNX **194 MB** / fp16 RKNN **98 MB** / int8 **53 MB** | §2、§4 |
| 运行时内存占用 | ORT **241 MB** / RKNN fp16 **115 MB** / int8 **66 MB**（VmHWM） | §2 |
| 推理时长 | ORT **72 ms** / RKNN fp16 **17–19 ms** / int8 **12.5 ms** | §2 |
| 左转/右转标志性数据 | 两帧黄金向量数值 + 666 帧回归（98.80%，非临界帧 100%） | §1、§3 |

另附三种量化方案的精度对照（§4），以及 QEMU 环境的实测数据（§2）。

## 7. 测量方法

| 指标 | 采集方式 |
|---|---|
| 推理时长 | `clock_gettime(CLOCK_MONOTONIC)` 包住 `rknn_run` / `OrtRun`，`--iters N` 取平均；正式数据用 N=3，回归用 N=1 |
| 内存占用 | 程序内读 `/proc/self/status` 的 `VmHWM`（峰值）与 `VmRSS` |
| 模型加载 | 从 `rknn_init` / `CreateSession` 开始计时 |
| 预处理 | JPEG 解码 + 缩放 + 归一化，单帧计时 |
| 方向判定 | `|left-right| > 1e-6` 时比较大小；相等判 `straight`（本数据集 666 帧无此情况） |
