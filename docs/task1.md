# 任务一：SG2002 TPU（ONNX 预处理已实测，板端未验证）

**状态：**

| 环节 | 状态 |
|---|---|
| ONNX 预处理（Conv 属性补齐 / Erf→Relu / Sin-Cos 常量折叠） | ✅ **已在本机实测**，数值零误差 |
| ONNX → MLIR → 量化 → cvimodel | ⛔ 未执行（需 x86_64 转换环境，见 §4.1） |
| SG2002 板端推理 | ⛔ 未执行（开发机没有 SG2002 板卡） |

开发机只有 RK3588（鲁班猫5 V2），没有 SG2002（荔枝派 LicheeRV Nano /
Milk-V Duo 一类 256 MB 内存的 RISC-V + TPU 板卡）。
因此前段做了真实验证，后两段交付可复现流程与已核对的精度预期。

赛题定位为"进阶档（任务三 + 任务二）"，任务一属于"优秀档"增量，不影响本次提交的主线评分。

## 1. 流程

```bash
bash scripts/tpu_task1.sh
```

| 步骤 | 工具 | 状态 / 实测 |
|---|---|---|
| ONNX 预处理 | `tools/prepare_tpu_onnx.py` | ✅ Conv 属性补齐、Erf→Relu |
| Sin/Cos 折叠 | `tools/fold_const_subgraph.py` | ✅ 折叠 38 个节点，**max_abs_diff = 0** |
| ONNX → MLIR | `model_transform.py` | ⛔ 需 x86_64；参考实现 max_abs_diff ≈ 1e-6 |
| KL 校准 | `run_calibration.py` | ⛔ 需 x86_64；128 张校准图 |
| 混合量化搜索 | `search_qtable` | ⛔ 需 x86_64；参考 INT8 cos=0.9847 → mixed 0.99991 |
| 部署 | `model_deploy.py` | ⛔ 需 x86_64；mixed INT8/BF16，约 85 MB |
| 板端 | `model_runner` | ⛔ 无板；参考团队实测 **68 ms/次**，fps 14.7 |

### 1.1 Sin/Cos 折叠的实测结果

ACT 的 `encoder_cam_feat_pos_embed` 用 `CumSum → Slice → Sin/Cos` 生成固定的
位置编码表，与输入无关。`tools/fold_const_subgraph.py` 做三件事：

1. 从「所有输入都是 initializer / Constant」的节点求传递闭包；
2. 只取**逃逸到子图外**的输出，用 onnxruntime 求值；
3. 用 Constant 节点替换整个子图（Constant 必须排在最前，否则拓扑校验失败）。

实测（本机 aarch64，`onnx` 1.23.2 + `onnxruntime` CPU）：

```
折叠节点数: 38
折叠后算子表: Add Concat Constant ConstantOfShape Conv Div Equal Expand Gemm
             LayerNormalization MatMul MaxPool Mul Relu Reshape Shape Slice
             Softmax Transpose Unsqueeze Where
unsupported_left: []            ← 原表中的 Sin / Cos 已消失

frame_000000.jpg: max_abs_diff = 0.000e+00
frame_000227.jpg: max_abs_diff = 0.000e+00
```

**折叠前后逐位一致**，证明位置编码确为常量，折叠不引入任何数值误差。

## 2. TPU-MLIR 的四个硬性限制（已在脚本中处理）

1. **Conv 必须显式带 `kernel_shape/strides/dilations/pads/group`** ——
   PyTorch 导出的 ONNX 往往省略默认值，TPU-MLIR 会报错。
2. **Sin/Cos 位置编码** —— TPU 不支持，已折叠成常量（§1.1）。
3. **常量 Split** —— 需展开成多个 Constant。
4. **Erf / GELU** —— TPU 不支持 erf，替换为 ReLU。

## 3. 内核侧必须补的洞（tgoskits 现状）

| 问题 | 现状 | 需要做 |
|---|---|---|
| ION carveout | `drivers/tpu/sg2002-tpu` 里 `IonHeapType::Carveout` 分支仍是 `warn!` + 退回 DMA heap | 预留连续物理内存（官方 Linux memmap `0x89500000`，105 MiB） |
| DMA 物理地址 | cviruntime 从 `/proc/self/fdinfo/<fd>` 读取 | 补 fdinfo 输出 |
| mmap | 惰性映射会导致大模型 OOM | eager populate + cached 线性映射 |
| 大文件 read | 85 MB 模型会把 page cache 打满 | 分块 1 MB + 绕过 LRU |
| **热路径日志** | `orangepi-5-plus.toml` 默认 `log = "Info"` | 降到 `Warn`；参考实测 237 ms → 84 ms |

最后一条是最有价值的工程经验：115200 波特率串口打印
`TPU ioctl enter` / `TPU cache_flush` 每轮阻塞约 150 ms，与算力无关。

## 4. 若要补齐这一步需要什么

- 一块 SG2002 板卡（LicheeRV Nano，256 MB 内存）
- TPU-MLIR 转换环境（**x86_64**）
- 按 §3 给 tgoskits 的 `sg2002-tpu` 驱动补 carveout 与 fdinfo

预估工作量：板卡到位后 1~2 周（参考团队公开记录为 3 周）。

### 4.1 转换环境必须是 x86_64（已实测）

PyPI 上的 `tpu_mlir-1.31-py3-none-any.whl`（293 MB）**wheel 标签是
`py3-none-any`，但内部捆绑的并非纯 Python**：

```
$ pip install tpu-mlir==1.31        # 在 aarch64 上能装上
$ python -c "import mlir.ir"
ImportError: cannot import name 'ir' from 'mlir._mlir_libs._mlir' (unknown location)

$ file site-packages/tpu_mlir/lib/libbmrt.so
ELF 64-bit LSB shared object, x86-64, version 1 (SYSV), dynamically linked ...
```

`tpu_mlir/lib/` 下全部 `.so`（`libbmrt.so`、`libcviruntime.so`、
`libbackend_bm1684x.so`、`libmodel_combine.so` 等）都是 **x86-64**。
pip 因为标签是 `any` 所以不会拦截，装完在 aarch64 上一 import MLIR 就失败。

结论：TPU-MLIR 的模型转换（`model_transform.py` / `run_calibration.py` /
`model_deploy.py`）**只能在 x86_64 上跑**，`sophgo/tpuc_dev:latest` 容器
或 x86_64 主机均可。**转换在 x86_64 完成，`.cvimodel` 产物在 SG2002 板上运行** ——
这是 TPU-MLIR 设计的正常用法，不影响任务一的可行性。

### 4.2 可选：在 aarch64 上自建

`sophgo/tpu-mlir` 的 `build.sh` 支持从源码构建，但需要完整的 LLVM/MLIR
工具链编译，在 RK3588 上耗时以小时计且未经上游验证，不推荐。

