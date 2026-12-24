# 全量回归（666 帧）

判据：推理程序 `act_infer` 输出的 `direction` 与 PyTorch 参考（`tools/freeze_reference.py --all`）逐帧比对是否一致。
**运行环境**：本报告 666 帧回归在鲁班猫5（RK3588）的 **Ubuntu Linux** 上运行（不在 StarryOS 内核内）；命令直接读取 JPEG 原图，解码与缩放在本进程内完成。所有帧的状态输入固定为 `state=[0,0]`（与官方 `infer.ipynb` 默认 `STATE=None` 一致，未遍历真实 `observation.state` 变化）。

## 最新修复结果：libjpeg 后端（本次实测）

`act_preprocess.c` 现支持 `ACT_USE_LIBJPEG=ON`（默认，找到系统 libjpeg 时使用，找不到自动回退 stb_image；`OFF` 可强制 stb）。新增 libjpeg 后端没有修改 dtype、形状校验或 `1e-6` 直行方向判据。

| 解码路径 | 分组混合量化候选（仅 `backbone.6.1 + backbone.7.1` INT8，其余 FP16） | 正式 fp16 基线 |
|---|---:|---:|
| stb_image（历史） | 658/666（8 个差异帧与 fp16 相同） | 658/666 |
| **libjpeg（本次）** | **666/666（100%）** | **665/666** |

- 新路径消除了历史 8 帧 JPEG 解码差异，**候选达到 666/666**；fp16 仅剩 `frame_000571`（期望 `left`，输出 `straight`，落在 `1e-6` 直行阈值内，非方向翻转）。
- 实测报告：`build_libjpeg/reports/regress_candidate.json`（候选 666/666）、`build_libjpeg/reports/regress_fp16.json`（fp16 665/666）。
- `test_libjpeg_backend.c` 固定 Pillow 输出校验和坏文件错误路径；`bash apps/act_infer/tests/run_tests.sh` 全通过。
- 该结果只验证 `backbone.6.1 + backbone.7.1` 的分组混合量化候选，**不能外推为整块视觉骨干均可 INT8**。[StarryOS 真板](task2.md) §3.5 另测黄金帧 2/2，尚未在该系统执行 666 帧回归。

## 历史 stb_image 结论

| 后端（Ubuntu 环境） | 总帧 | 一致 | 一致率 | 非临界帧一致率 | 临界帧一致率 | 回归报告内平均 `inference_ms` | 内存（稳态/峰值） |
|---|---|---|---|---|---|---|---|
| ORT CPU fp32 | 666 | 658 | 98.80% | 100.00% | 81.40% | 411.6 ms* | 294 / 294 MB |
| RKNN NPU fp16 | 666 | 658 | 98.80% | 100.00% | 81.40% | 20.9 ms | 110.2 / 206.9 MiB |

\* **计时口径提醒**：`regress_ort.json` 中 ORT 的 411.6 ms（min 94.8 / max 802.4 ms）来自**未启用 `--batch`** 的并发运行，每帧单独启动进程并重建推理会话，包含了进程调度、多路并发争抢与重复加载开销；它**不能**与批量模式下的推理时延直接对比。同条件稳态后端速度对比应以 [`metrics.md`](metrics.md) §2 的 Ubuntu 测量（ORT `OrtRun` 72 ms vs RKNN `rknn_run` 17–22.5 ms）为准。

两个后端（fp32 的 ORT 与 fp16 的 RKNN）的 **8 个不一致帧完全相同**。fp32 的 ORT 没有经过 RKNN 量化也翻转了同样的帧，说明**这 8 帧翻转不是 fp16 量化造成的**，而是两者共用的 C 端预处理（`stb_image` 解码 JPEG）与 PyTorch 参考（PIL/libjpeg 解码）输入像素差异所致。

## 「临界帧」口径及其边界

参考结果中，第一步左右轮速差满足 `|left-right| < 5e-4` 的帧共 **43** 帧（6.5%）。这 43 帧的左右轮速接近相等，整车运动趋势接近直行。

| 指标 | 值 |
|---|---|
| `|L−R| < 5e-4` 帧总数 | 43 / 666 |
| 其中发生方向翻转的帧数 | 8 |
| 其中方向一致的帧数 | 35 |
| `|L−R| >= 5e-4` 帧中发生方向翻转的帧数 | **0**（623/623 一致） |

**必须说明的两点边界**：
1. `5e-4` 是本报告为分析误差分布采用的参考带宽，**不是官方规定的容差或豁免线**。8 个翻转帧实际的参考 `|L−R|` 都在 **2.64e-5 ～ 1.56e-4** 之间；阈值取 5e-4 会把 43 帧圈入“临界带”。按赛题“输出动作的决策方向与参考一致”的要求，官方口径只看方向是否一致，因此本项目的如实总成绩是 **658/666（98.80%）**，不能只拿“非临界帧 100%”代替。
2. 轮速差极小说明物理上接近直行，**但不等于可以忽视评分判据**。这 8 帧差异已通过新增 libjpeg 后端消除；当前实测结果见上方“最新修复结果”，本节以下为历史 stb_image 基线记录，不再代表当前 libjpeg 路径的结论。

## 不一致帧明细

| 帧 | 参考 L−R | 板端 L−R（ORT 口径） | 参考方向 | 板端方向 |
|---|---|---|---|---|
| `frame_000008` | +4.78e-05 | -3.86e-05 | right | left |
| `frame_000009` | +4.78e-05 | -3.86e-05 | right | left |
| `frame_000010` | +4.78e-05 | -3.86e-05 | right | left |
| `frame_000011` | +4.78e-05 | -3.86e-05 | right | left |
| `frame_000219` | +1.56e-04 | -3.37e-05 | right | left |
| `frame_000220` | +1.56e-04 | -3.37e-05 | right | left |
| `frame_000221` | +1.56e-04 | -3.37e-05 | right | left |
| `frame_000379` | +2.64e-05 | -5.28e-05 | right | left |

注：表中“板端 L−R”取自 ORT 报告的 `first_step` 差值并四舍五入展示，精确小数见原始 JSON。

原始 JSON：[`apps/act_infer/assets/regress_ort.json`](../apps/act_infer/assets/regress_ort.json)、[`apps/act_infer/assets/regress_rknn_fp16.json`](../apps/act_infer/assets/regress_rknn_fp16.json)。

## 复现方式与 CI 门禁语义

在 RK3588 Ubuntu 上复现（推荐加 `--batch` 避免每帧重建模型会话）：

```bash
# 默认启用 libjpeg；无 libjpeg 时自动回退 stb_image
cmake -S apps/act_infer -B build_libjpeg -DACT_BACKEND_ORT=ON -DACT_BACKEND_RKNN=ON
cmake --build build_libjpeg -j"$(nproc)"
python3 tools/regress.py --binary ./build_libjpeg/act_infer --backend rknn \
  --model apps/act_infer/models/act_fp16.rknn --core 3 --jobs 2 --batch \
  --require-full
```

当前已验证候选的完整构建、PIL 评估、C 黄金门禁、C JPEG 回归、benchmark 和独立目录部署命令见 [`混合量化后续实验总结.md`](混合量化后续实验总结.md)。

全量门禁（CI 使用）加 `--require-full`：参考必须精确为 `frame_000000.jpg`..`frame_000665.jpg`，且禁止与 `--limit` 同时使用。

`scripts/ci.sh` 每次用 `mktemp` 生成独立的临时报告路径并清除旧 `regress_ci.json`，调用 `tools/validate_regress_report.py` 校验报告内部总数、错误数、逐帧列表与进程退出码的一致性，并以 `apps/act_infer/assets/regress_rknn_fp16.json` 的已知临界帧 mismatch 作为基线：**只有出现新增 mismatch 或推理 error 时 CI 才失败**；已知的 8 帧基线本身不会让 `ci.sh` 报错。因此“CI 通过”指“无新增退化”，不等于“666 帧方向 100% 一致”。
