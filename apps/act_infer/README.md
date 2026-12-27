# act_infer — ACT 模型推理程序（任务二 / 任务三）

中西部与华南区域赛 proj1（难度 B） · 面向具身智能的国产操作系统 ACT 模型适配与实时推理优化

一份 C11 程序承载两个推理后端（ONNX Runtime CPU / RKNN NPU），覆盖任务三（QEMU + StarryOS）与任务二（RK3588 NPU）。**任务一（SG2002 TPU）不使用本程序**，而是通过 `TPU-MLIR` 转换的 `cvimodel` 与系统工具 `model_runner` 验证，见仓库根目录 `docs/task1.md`。

## 目录（相对本目录）

| 路径 | 说明 |
|---|---|
| `src/act_main.c` | 参数解析、计时、`/proc/self/status` 内存统计、JSON/文本输出 |
| `src/act_preprocess.c` | libjpeg/libjpeg-turbo 优先 JPEG 解码（找不到回退 stb_image）+ PIL 兼容缩放 + ImageNet 归一化 |
| `src/act_backend_ort.c` | ONNX Runtime C API 后端（任务三） |
| `src/act_backend_rknn.c` | RKNN C API 后端（任务二） |
| `src/act_stats.c` | 官方 `stats.json` 最小解析器（零第三方依赖） |
| `third_party/` | stb_image.h（公有领域/MIT）、rknn_api.h、librknnrt.so 2.5.0（Rockchip 专有） |
| `models/` | `act_fp16.rknn` 的 3 个分块（part-00/01/02）与 `.sha256`（完整文件 101,865,934 B = 97.15 MiB，自动拼接）；`act.onnx` 不入库，按需导出 |
| `assets/` | `stats.json`、黄金帧、`reference_all.json`、回归原始 JSON、`logs/` 实测日志 |
| `tests/` | 主机端单元测试（不依赖模型 / NPU） |
| `scripts/build_host.sh` | 宿主机 / 板端一键构建 |

## 构建（在仓库根执行，需 aarch64 环境或配置交叉编译）

```bash
bash apps/act_infer/scripts/build_host.sh
# 或手动：
cmake -S apps/act_infer -B build -DACT_BACKEND_ORT=ON -DACT_BACKEND_RKNN=ON
cmake --build build -j8
# JPEG 解码默认优先 libjpeg（与 Pillow/libjpeg 对齐）；找不到库自动回退 stb_image。
# 强制使用 stb_image：-DACT_USE_LIBJPEG=OFF
```

## 运行（RK3588 Ubuntu 下黄金向量门禁，在仓库根执行）

```bash
export LD_LIBRARY_PATH=$PWD/third_party/onnxruntime/lib/aarch64:$PWD/apps/act_infer/third_party/rknpu2:$LD_LIBRARY_PATH
bash scripts/check_golden.sh ./build/act_infer rknn apps/act_infer/models/act_fp16.rknn
```

注意：`--core N` 参数中 `1` = 单核（core 0）、`2` = 双核（core 0_1）、`3` = 三核（core 0_1_2），缺省 `0` 表示由驱动自动选择。

## 单元测试（在仓库根执行）

```bash
# Linux 可直接运行；macOS 需先 brew install coreutils（依赖 GNU timeout）
bash apps/act_infer/tests/run_tests.sh
```

完整指标、回归与部署见仓库根 `README.md` 与 `docs/`。
