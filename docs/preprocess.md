# 板上预处理与 torchvision 的一致性（适用于任务二 / 任务三的 `act_infer`）

评审第一条要求「在目标平台上完成完整的推理流水线：图像预处理 → 模型推理 → 动作后处理」。
在任务三（QEMU）与任务二（RK3588，`act_infer`）中，JPEG 解码、缩放、归一化与 `stats.json` 解析均在目标系统内完成，未使用主机预生成的 float 数组替代。
（例外：**任务一 SG2002 当前使用 `model_runner` 读取主机生成的 `.npz`**，板上 JPEG 预处理尚未在任务一实现，详见 `docs/task1.md`。）

## 1. 实现

`apps/act_infer/src/act_preprocess.c` 做了三件事：

1. **JPEG 解码**：默认优先使用系统 `libjpeg` / `libjpeg-turbo`（与 Pillow/libjpeg 对齐）；找不到库时自动回退 `stb_image`（单头文件，公有领域 / MIT）。
   通过 CMake 的 `-DACT_USE_LIBJPEG=ON|OFF` 控制，默认 `ON`；`-DACT_USE_LIBJPEG=OFF` 可强制使用 stb_image 回退。
2. **缩放 320×240 → 224×224**：参考 PIL `ImagingResample` 的两趟三角滤波规则，C 代码重写。
3. **ImageNet 归一化**：`(v/255 - mean) / std`。

libjpeg 错误路径使用自定义 `error_exit`，坏 JPEG 或读取失败返回 `NULL`，不终止进程；输出形状仍严格校验，方向和 dtype 判据未改动。

## 2. 缩放算子的定点复刻

`torchvision.transforms.Resize` 对 PIL 图像调用 `img.resize(..., BILINEAR)`，即 PIL 的两趟三角滤波。缩放核一致的关键在于以下 6 个细节：

| 细节 | 取值 |
|---|---|
| `filterscale` | `max(1, in/out)`，缩小时支撑域放大（抗锯齿） |
| `support` | `1.0 * filterscale`（bilinear 的 support = 1） |
| `ksize` | `ceil(support) * 2 + 1` |
| 系数归一化 | 每行除以权重和，用 `double` |
| 定点量化 | `PRECISION_BITS = 32 - 8 - 2 = 22`；`kk = (int)(±0.5 + w * (1<<22))`，负数侧用 `-0.5` |
| 累加舍入 | `ss` 从 `1 << (PRECISION_BITS-1)` 起（0.5 的定点表示），`clip8 = ss >> 22` |

## 3. 实测一致性

缩放层历史上已用 4 帧官方数据对比 `torchvision`（PIL）路径：

| 测试项 | 结果 |
|---|---|
| **C resize 作用在 PIL 解码结果上** | **100.00% 逐位一致，max diff = 0** |
| C resize 作用在 stb_image 解码结果上（对比 torchvision 端到端） | **97.6–98.1% 像素一致，max diff = 2** |
| stb_image 解码 vs libjpeg 解码（缩放前） | 98.2% 像素一致，max diff = 2 |

**结论必须分两层说**：
- **缩放层**：当输入像素相同时，自研 C resize 与 PIL **逐位一致（max diff = 0）**。
- **端到端预处理**：使用 stb_image 时，由于 JPEG 解码器不同，最终归一化前的 uint8 图像存在**最大 2 LSB** 的像素差（约 1.9–2.4% 像素不完全相同），不能笼统写成“端到端 ≤ 1 LSB 或逐位对齐”。

新增 libjpeg 后端在板上实测：关键帧 `frame_000000`、`frame_000227` 及此前出现方向差异的帧，**解码后的 RGB 像素与 Pillow `convert('RGB')` 逐字节一致（max diff = 0）**。同时通过 `test_libjpeg_backend.c` 固定 Pillow 输出校验和坏文件错误路径测试。

## 4. 解码器差异的来源与消除实现

JPEG 规范不约束唯一的 IDCT 实现：libjpeg/libjpeg-turbo 的整数近似与 stb_image 的实现都属于合法解码器，stb_image 路径的输入像素差异可达 ±2 个 8-bit LSB。

本次已将消除方案落实为可配置实现：
- `ACT_USE_LIBJPEG=ON`（默认）：`find_package(JPEG QUIET)` 找到系统 libjpeg 时编译 libjpeg 后端并链接 `libjpeg.so`；
- 找不到 libjpeg：保留 stb_image 回退，不阻塞构建；
- `ACT_USE_LIBJPEG=OFF`：显式回退 stb_image。
- 没有为了通过测试而修改 dtype、形状校验或 `1e-6` 直行方向判据。

## 5. 对方向判定的实际影响：新旧路径结果

666 帧回归均在 RK3588 Ubuntu、`state=[0,0]`、C 程序直接读取 JPEG 原图下完成。

| 解码路径 | 分组混合量化候选（`backbone.6.1 + backbone.7.1` INT8，其余 FP16） | 正式 fp16 基线 |
|---|---:|---:|
| stb_image（历史结果） | **658/666**（8 个差异帧与 fp16 基线相同） | 658/666 |
| **libjpeg（本次实测）** | **666/666（100%）** | **665/666** |

- 历史 stb_image 路径的 8 个不一致帧为 `frame_000008..11`、`frame_000219..221`、`frame_000379`，来自 stb_image 与参考解码器的像素差异，不是混合量化新增错误。
- 新 libjpeg 路径下，**候选模型消除了这 8 帧既有 JPEG 解码差异，达到 666/666**。
- fp16 基线在新路径下仅剩 `frame_000571`：期望 `left`，程序输出 `straight`。该帧首步左右轮速差落在 `1e-6` 直行阈值内，**不是方向翻转**，也不是混合量化新增错误；候选模型在同一帧仍通过。
- 实测报告：`build_libjpeg/reports/regress_candidate.json`（候选 666/666）、`build_libjpeg/reports/regress_fp16.json`（fp16 665/666）。

## 6. 复现

```bash
# 构建（默认启用 libjpeg；无 libjpeg 时回退 stb_image）
cmake -S apps/act_infer -B build_libjpeg -DACT_BACKEND_ORT=ON -DACT_BACKEND_RKNN=ON
cmake --build build_libjpeg -j"$(nproc)"

# 666 帧 C JPEG 回归
python3 tools/regress.py --binary ./build_libjpeg/act_infer --backend rknn \
  --model build/rknn/candidates/backbone_tail_int8/model.rknn \
  --frames-dir official_assets/dataset/videos/observation.images.fpv/chunk-000 \
  --reference apps/act_infer/assets/reference_all.json --stats apps/act_infer/assets/stats.json \
  --core 3 --jobs 4 --batch --require-full \
  --out build_libjpeg/reports/regress_candidate.json

# 主机端测试（包含 libjpeg 对齐与错误路径）
bash apps/act_infer/tests/run_tests.sh
```

`5e-4` 临界带仍只是误差分析口径，不是官方豁免线；本次结果按官方方向判据记录，不因候选达到 666/666 就外推到整块视觉骨干 INT8。
