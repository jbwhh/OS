# 板上预处理与 torchvision 的一致性

评审第一条要求「在目标平台上完成完整的推理流水线：图像预处理 → 模型推理 → 动作后处理」，
所以 JPEG 解码与缩放必须在板上完成，不能用主机预处理好的 float32 文件替代。

## 1. 实现

`apps/act_infer/src/act_preprocess.c` 做了三件事：

1. **JPEG 解码**：`stb_image`（单头文件，公有领域）
2. **缩放 320×240 → 224×224**：逐位复刻 PIL `ImagingResample` 的双线性滤波
3. **ImageNet 归一化**：`(v/255 - mean) / std`

## 2. 缩放的逐位复刻

`torchvision.transforms.Resize` 对 PIL 图像直接调用 `img.resize(..., BILINEAR)`，
即 PIL 的两趟三角滤波。要逐位一致必须复刻这 6 个细节：

| 细节 | 取值 |
|---|---|
| `filterscale` | `max(1, in/out)`，连接缩小时支撑域放大（抗锯齿） |
| `support` | `1.0 * filterscale`（bilinear 的 support = 1） |
| `ksize` | `ceil(support) * 2 + 1` |
| 系数归一化 | 每行除以权重和，用 `double` |
| 定点量化 | `PRECISION_BITS = 32 - 8 - 2 = 22`；`kk = (int)(±0.5 + w * (1<<22))`，**负数用 -0.5** |
| 累加舍入 | `ss` 从 `1 << (PRECISION_BITS-1)` 起（即 0.5 的定点表示），`clip8 = ss >> 22` |

漏掉任何一项都会产生 ±1~2 个 uint8 LSB 的偏差。

## 3. 实测一致性

用 4 帧官方数据对比 `torchvision`（PIL）路径：

| 测试 | 结果 |
|---|---|
| **C resize 作用在 PIL 解码结果上** | **100.00% 逐位一致，max diff = 0** |
| C resize 作用在 stb_image 解码结果上 | 97.6–98.1% 像素一致，max diff = 2 |
| stb_image 解码 vs libjpeg 解码 | 98.2% 像素一致，max diff = 2 |

**结论：缩放环节已完全对齐；剩余差异 100% 来自 JPEG 解码器。**

## 4. 为什么解码器差异无法消除

JPEG 的 IDCT 有多个合法实现（libjpeg 的整数近似、stb_image 的浮点实现、
AAN 快速算法等），规范只约束到「视觉等价」，不约束到逐 bit。
stb_image 与 libjpeg 的差异在 ±2 个 8-bit LSB 内，两者都是正确解码器。

要彻底消除只需换成 libjpeg 及其 IDCT 配置——但那会引入 200 KB+ 的依赖，
与"单头文件、零构建依赖"的取舍冲突，且收益仅是 1.9% 像素的 ±1 LSB。

## 5. 这个差异对判定的实际影响

用全量 666 帧量化（见 `docs/regression.md`）：

- 一致率 **98.80%**（658/666）
- **非临界帧一致率 100%**（623/623），零误判
- 8 个误判帧全部落在参考 `|left-right| < 5e-4` 的**临界帧**（共 43 帧）
- **CPU 与 NPU 后端的 8 个误判帧完全相同** —— 证明差异来自预处理，
  而不是 RKNN 量化

若要进一步提高临界帧一致率，可选做法（按收益排序）：

1. **改用 libjpeg 解码**（`stb_image` → `libjpeg-turbo`，`jpeg_read_scanlines`）
2. **在板上做预处理后，把中间的 uint8 224×224 结果与主机对比并校准**
3. 接受现状：临界帧本质是"接近直行"，方向翻转的物理影响可忽略
