# act_infer — ACT 模型推理程序

proj57 · 面向具身智能的国产操作系统 ACT 模型适配与实时推理优化

一份 C11 程序，两个推理后端（ONNX Runtime CPU / RKNN NPU），覆盖赛题一 / 二 / 三。

## 目录（相对本目录）

| 路径 | 说明 |
|---|---|
| `src/act_main.c` | 参数解析、计时、`/proc/self/status` 内存统计、JSON/文本输出 |
| `src/act_preprocess.c` | stb_image JPEG 解码 + PIL 逐位兼容缩放 + ImageNet 归一化 |
| `src/act_backend_ort.c` | ONNX Runtime C API 后端（赛题三） |
| `src/act_backend_rknn.c` | RKNN C API 后端（赛题二） |
| `src/act_stats.c` | 官方 stats.json 最小解析器（零依赖） |
| `third_party/` | stb_image.h、rknn_api.h、librknnrt.so 2.5.0 |
| `models/` | act_fp16.rknn（98 MB，提交版；act.onnx 按需生成，不入库） |
| `assets/` | stats.json、黄金帧、全量参考、回归原始数据 |
| `tests/` | 主机端单元测试（不依赖模型 / NPU） |
| `scripts/build_host.sh` | 宿主机 / 板端一键构建 |
| `configs/` | 板级配置（基于 tgoskits，注明来源） |

## 构建（在仓库根执行）

```bash
bash apps/act_infer/scripts/build_host.sh
# 或手动：
cmake -S apps/act_infer -B build -DACT_BACKEND_ORT=ON -DACT_BACKEND_RKNN=ON
cmake --build build -j8
```

## 运行（黄金向量门禁，在仓库根执行）

```bash
export LD_LIBRARY_PATH=$PWD/third_party/onnxruntime/lib/aarch64:$PWD/apps/act_infer/third_party/rknpu2:$LD_LIBRARY_PATH
bash scripts/check_golden.sh ./build/act_infer rknn apps/act_infer/models/act_fp16.rknn
```

## 单元测试（在仓库根执行）

```bash
bash apps/act_infer/tests/run_tests.sh
```

完整指标、回归与部署见仓库根 `README.md` 与 `docs/`。
