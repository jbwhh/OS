# 第三方组件与许可

本仓库源码采用 Apache-2.0（`LICENSE`），文档采用 CC BY-SA 4.0（`LICENSE-docs`）。
下列第三方组件版权归原权利人，其许可独立于本仓库。

## 随仓库附带

| 组件 | 路径 | 用途 | 许可 |
|---|---|---|---|
| ONNX Runtime（头文件 + aarch64 运行库） | `third_party/onnxruntime/` | 任务三 CPU 推理后端 | MIT（Microsoft），许可全文见 `third_party/onnxruntime/LICENSE` |
| stb_image.h | `apps/act_infer/third_party/stb_image.h` | JPEG 解码 | 公有领域 / MIT |
| RKNN 运行时 + 头文件 | `apps/act_infer/third_party/rknpu2/` | 任务二 NPU 推理后端 | Rockchip 专有（随 SDK 分发） |

## 构建期使用（不随仓库分发）

| 组件 | 用途 | 许可 |
|---|---|---|
| [tgoskits](https://github.com/rcore-os/tgoskits)（脚本锁定提交 `a30dc89`） | StarryOS 内核、rootfs、`cargo starry` 构建链、板级配置 | Apache-2.0 |
| [官方 proj57](https://github.com/chenlongos/proj57) | `modeling_act.py` / `configuration_act.py`，加载 checkpoint 与导出 ONNX | 赛题材料 |
| [rknn-toolkit2](https://github.com/airockchip/rknn-toolkit2) | ONNX → RKNN 转换 | Rockchip |
| [TPU-MLIR](https://github.com/sophgo/tpu-mlir) | ONNX → MLIR → BF16 cvimodel（任务一） | Apache-2.0 |
| [libjpeg-turbo](https://github.com/libjpeg-turbo/libjpeg-turbo) | `act_preprocess.c` 的 libjpeg JPEG 解码后端（系统 `libjpeg.so`；不随仓库分发，找不到时回退 stb_image） | BSD 风格许可（以系统包版权文件为准） |

## 算法参考（未复制源文件）

- [Pillow (PIL fork)](https://github.com/python-pillow/Pillow)（许可：**MIT-CMU**，版权归 Secret Labs AB、Fredrik Lundh 及贡献者）：
  `apps/act_infer/src/act_preprocess.c` 参考其 `ImagingResample` 两趟三角滤波、抗锯齿支撑域与 22 位定点舍入规则，用 C 独立编写实现。
  该文件源码头部已注明 Pillow 算法来源与许可，同时注明所链接的 `stb_image.h`（公有领域 / MIT）出处，满足技术方案 3.2 的源码头部标注要求。

## 算法参考（未复制源文件）

- [Pillow (PIL fork)](https://github.com/python-pillow/Pillow)（许可：**MIT-CMU**，版权归 Secret Labs AB、Fredrik Lundh 及贡献者）：
  `apps/act_infer/src/act_preprocess.c` 参考其 `ImagingResample` 两趟三角滤波、抗锯齿支撑域与 22 位定点舍入规则，用 C 独立编写实现。
  该文件源码头部已注明 Pillow 算法来源与许可，同时注明所链接的 `stb_image.h`（公有领域 / MIT）出处，满足技术方案 3.2 的源码头部标注要求。

## 仅参考思路（未复制代码）

以下仓库**无 LICENSE**，本团队仅阅读其思路，未复制任何代码：

- `czwdysj/act-starryos-rk3588`：混合量化流程、`core_mask` 用法、板端 benchmark 设计。
- `czwdysj/act-starryos-deploy`：QEMU ORT 路线、rootfs 注入方式；其 `stats.json` 仅用于**校验**归一化参数。
- `manbo1234/proj57-starryos-sg2002-act`：BF16 cvimodel 路线、ION carveout 预留思路（对方仓库已公开 `sg2002-starryos-tpu-ion-carveout.patch`）、热路径日志降级经验。本队 SG2002 carveout 为其思路下的分配器变体验证，非首次提出。
- `zysxmu/IaS-ViT`（无 LICENSE；TPAMI 2025，arXiv:2311.10126）：参考 post-LayerNorm 通道尺度重参数化（Stage 2）公式，本仓库独立实现，未复制代码。
- `zkkli/RepQ-ViT`（Apache-2.0；ICCV 2023）：scale reparameterization 公式对照，未复制代码。

## 备选未采用

- `maekawatoshiki/altius`（MIT/Apache）：备选纯 Rust ONNX 运行时。
- `tonyzhaozh/act`（MIT）：ACT 论文原始实现，用于理解模型结构。

详细出处见 [`attribution.md`](attribution.md) 与 [`../third_party/README.md`](../third_party/README.md)。
