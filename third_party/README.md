# 第三方组件说明

本目录存放随仓库附带、便于开箱复现的第三方运行时与头文件。
各组件版权归原权利人所有，其许可证独立于本仓库（源码 Apache-2.0 / 文档 CC BY-SA 4.0）。

| 组件 | 路径 | 用途 | 来源 / 许可 |
|---|---|---|---|
| ONNX Runtime 头文件与 aarch64 运行库 | `third_party/onnxruntime/`（MIT 许可全文已附于 `third_party/onnxruntime/LICENSE`） | 任务三 CPU 推理后端（C API） | Microsoft，MIT |
| stb_image.h | `apps/act_infer/third_party/stb_image.h` | JPEG 解码 | 公有领域 / MIT |
| RKNN 运行时与头文件 | `apps/act_infer/third_party/rknpu2/` | 任务二 NPU 推理后端 | Rockchip，专有（随 SDK 分发） |

## 说明

- ONNX Runtime aarch64 预编译库来自官方发布，用于在 QEMU / 板端免下载复现。
- `librknnrt.so`、`rknn_api.h` 版权归 Rockchip，仅用于比赛目标的 RK3588 平台推理，
  再分发需遵循 Rockchip SDK 条款。
- 上述组件均为二进制或单头文件，不参与本仓库源码的 Apache-2.0 授权。
- JPEG 解码默认优先使用系统 `libjpeg` / `libjpeg-turbo`（`ACT_USE_LIBJPEG=ON`，不随仓库分发），
  找不到库时自动回退随仓库附带的 `stb_image.h`；`ACT_USE_LIBJPEG=OFF` 可强制回退。

详细借鉴与出处逐条记录见 [`docs/attribution.md`](../docs/attribution.md)
与 [`docs/THIRD_PARTY.md`](../docs/THIRD_PARTY.md)。
