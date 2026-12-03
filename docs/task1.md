# 任务一：SG2002 TPU（可复现流程，未在本仓库验证）

**状态：未完成板端验证。** 开发机只有 RK3588（鲁班猫5 V2），没有 SG2002
（荔枝派 LicheeRV Nano / Milk-V Duo 一类 256 MB 内存的 RISC-V + TPU 板卡）。
因此本仓库交付的是**完整可复现流程**与已核对的精度预期，而不是实测数据。

赛题定位为"进阶档（任务三 + 任务二）"，任务一属于"优秀档"增量，不影响本次提交的主线评分。

## 1. 流程

```bash
bash scripts/tpu_task1.sh
```

| 步骤 | 工具 | 参考实现实测 |
|---|---|---|
| ONNX 预处理 | `tools/prepare_tpu_onnx.py` | Conv 属性补齐 / Erf→Relu / Sin-Cos 常量折叠 |
| ONNX → MLIR | `model_transform.py` | max_abs_diff ≈ 1e-6 |
| KL 校准 | `run_calibration.py` | 128 张校准图 |
| 混合量化搜索 | `search_qtable` | 纯 INT8 cos=0.9847 → mixed cos=0.99991 |
| 部署 | `model_deploy.py` | mixed INT8/BF16 cvimodel，约 85 MB |
| 板端 | `model_runner` | **68 ms/次**，fps 14.7（参考团队实测） |

## 2. TPU-MLIR 的四个硬性限制（已在脚本中处理）

1. **Conv 必须显式带 `kernel_shape/strides/dilations/pads/group`** ——
   PyTorch 导出的 ONNX 往往省略默认值，TPU-MLIR 会报错。
2. **Sin/Cos 位置编码** —— TPU 不支持，必须折叠成常量
   （ACT 的 `encoder_pos_embed` 是固定的 sin/cos 表）。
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
- TPU-MLIR docker 镜像 `sophgo/tpuc_dev:latest`（x86_64，或自行在 aarch64 上编译）
- 按 §3 给 tgoskits 的 `sg2002-tpu` 驱动补 carveout 与 fdinfo

预估工作量：板卡到位后 1~2 周（参考团队公开记录为 3 周）。
