# 指标表

本文数据均来自官方数据集帧，但**不同行的运行系统不同**，请勿跨系统混用：
- **StarryOS 目标环境**：任务三为 QEMU 6.2 aarch64 TCG + StarryOS（Debian 13 rootfs）；任务二真板为鲁班猫5 V2（RK3588）+ StarryOS v1.4；任务一真板为 LicheeRV Nano（SG2002，256 MB）+ StarryOS。
- **Ubuntu / Buildroot Linux 对照环境**：任务二/三对照程序在鲁班猫5 V2（RK3588，Ubuntu 22.04 arm64，内核 6.1.172）上测得；任务一 Linux 对照在 SG2002 Buildroot Linux 5.10.4 上测得。

> 说明：此前文档把 Linux 下的 17–20.9 ms 直接写成任务二主指标、并混入 QEMU 早期离线输入阶段的 25.7 s 数据，容易造成“StarryOS 也跑出该数值”的误读。本表已按**运行操作系统**逐行标明，并统一采用仓库内归档日志佐证的数值。

## 1. 黄金向量（官方 `infer.ipynb` 标注，评审第一优先级）

| 帧 | 期望 | PyTorch 参考 | ORT CPU（Ubuntu 与 QEMU StarryOS 同值） | RKNN NPU fp16（StarryOS 与 Ubuntu 同值） | SG2002 TPU BF16（Linux 与 StarryOS 同值） |
|---|---|---|---|---|---|
| `frame_000000` | left | `-0.001581 / +0.007236` | `-0.001611 / +0.007257` ✅ | `-0.001599 / +0.007373` ✅ | `-0.000684 / +0.007422` ✅ |
| `frame_000227` | right | `+0.006117 / -0.000452` | `+0.006096 / -0.000456` ✅ | `+0.006201 / -0.000391` ✅ | `+0.006641 / -0.000781` ✅ |

PyTorch 参考行取自 `reference_all.json` 的黄金帧；ORT / RKNN / SG2002 数值为归档实测记录。SG2002 BF16 与 ORT 的余弦相似度为 **0.999993 / 0.999992**，最大绝对误差 0.0087。RKNN fp16 的 666 帧参考最小余弦为 **0.99986**（见 §4，与 SG2002 的 0.99999 区分）。

![666 帧方向错误对比](figures/fig_accuracy_666.png)

> 图：666 帧方向错误数对比（越低越好）；RK3588 为 Ubuntu 对照，SG2002 为主机 PIL 输入，混合量化为实验候选；详见 [`figures/README.md`](figures/README.md)。

## 2. 性能（按运行环境逐行区分）

| 运行环境 | 后端 | 预处理位置 | 模型加载 | 单次推理 | 内存（稳态 / 峰值） | 模型体积 |
|---|---|---|---|---|---|---|
| **QEMU aarch64 TCG + StarryOS** | ORT CPU fp32 | 板上 JPEG 解码 + PIL 缩放 | **44.3 s（首帧）/ 23.8 s（第二帧）** | **17.06 s / 17.02 s**（各 3 次均值，约 17.0 s） | VmHWM **329,332 kB / 337,756 kB**（最大约 330 MiB） | 193.26 MiB（202,647,626 B） |
| **RK3588 + StarryOS v1.4** | RKNN NPU fp16 | 板上 JPEG 解码 + PIL 缩放 | **3.0 s / 1.8 s**（3015.1 / 1796.4 ms） | **55.7 / 51.6 ms**（各 3 次均值） | — | 97.15 MiB（101,865,934 B） |
| **SG2002 + Linux** | TPU BF16 | **主机 PIL 预处理 raw 流**（未计板上预处理） | **8.703 s**（666 帧批量一次加载；单次 `model_runner` 进程约 9.1 s） | **86.2 ms**（`model_runner --count 1`）；666 帧批量均值 **86.342 ms**（min 86.293 / max 86.953） | VmPeak **115,704 kB**；稳态 VmRSS/VmHWM **14,288 kB**（批量脚本） | 约 96 MB（ION 申请约 94.2 MiB） |
| **SG2002 + StarryOS** | TPU BF16 | **主机预处理 raw 流**（未计板上预处理） | **18.359 s**（666 帧批量一次加载） | **92.4 / 91.2 ms**（两帧单次，`Info` 日志未降级）；666 帧批量均值 **90.691 ms**（min 90.394 / max 106.229） | 模型 98,766,992 B 分配于 carveout `0x89500000`；进程 RSS 未单独采集 | 约 96 MB |
| **RK3588 + Ubuntu（对照）** | RKNN NPU fp16 | 板上 JPEG 解码 + PIL 缩放 | 210 ms | `rknn_run`：**17–19 ms**（短跑）/ **22.5 ms**（1000 次连续）/ **20.9 ms**（批量回归均值） | **110.2 MiB 稳态 / 206.9 MiB 峰值** | 97.15 MiB |
| **RK3588 + Ubuntu（对照）** | ORT CPU fp32 | 板上 JPEG 解码 + PIL 缩放 | 550 ms | `OrtRun` 稳态 **72 ms** | **294 MB**（原记录口径） | 193.26 MiB |
| RK3588 + Ubuntu（早期量化产物，未采用） | w8a8 int8 / auto-hybrid | 板上 JPEG 解码 + PIL 缩放 | 105 ms | 12.5 ms / 12.9 ms | 66 MB（历史测量） | 53 MB / 95 MB |

QEMU 数据全部取自归档原始日志 [`apps/act_infer/assets/logs/task3_qemu_pass.log`](../apps/act_infer/assets/logs/task3_qemu_pass.log)（commit `ca1c664`，2026-12-05）。每帧由 `run_guest.sh` 独立启动一次 `act_infer` 进程（`--iters 3`），因此日志中两次 `model_load_ms` 分别对应两次进程启动。早期 `deploy.md` §3.3 记录过 `avg=25786.4 ms`（25.8 s）的数值，那是**主机预转换 float32 输入**阶段的旧运行（当时 `first_step` 为 `-0.001581` 的参考精确值），不与当前板上 JPEG 预处理归档日志混用。

内存测量：自研程序读 `/proc/self/status` 的 `VmRSS` 与 `VmHWM`。RKNN 峰值 206.9 MiB 来自模型加载时的约 97 MiB 临时缓冲，稳态为 110.2 MiB。SG2002 Linux 批量回归的 `VmPeak`/`VmRSS` 来自同一 `/proc/self/status` 口径（Python 批量脚本）；StarryOS 进程级 RSS 尚未采集，仅记录 ION carveout 分配 `0x89500000` / 98,766,992 B。内存按环境分列采集，不以其他环境数值替代。

性能差距分析：RK3588 StarryOS v1.4 两帧方向与 Linux 完全一致，但模型加载慢 **9–16×**、推理慢 **约 2.4×**。**该差距的具体原因尚未做分段计时归因**（文件 IO、内存映射、ioctl 往返、页表/缓存维护或内核日志开销均待排查），此前“瓶颈在 IO/内存路径”仅为推测，现更正为待验证假设。启动需 `docs/deploy.md` §5.3 的 `booti` 流程。

在 **Ubuntu Linux 同环境内**比较，RKNN NPU 相对 ORT CPU 加速约 **3.2–4 倍**（17–22.5 ms vs 72 ms）；QEMU TCG 无硬件加速，17 s 仅证明功能正确（官方 FAQ 不设实时性指标）。

## 3. 全量回归（666 帧，判据 = 与 PyTorch 参考方向一致）

666 帧回归已在 **RK3588 Ubuntu Linux（ORT/RKNN）** 与 **SG2002 Buildroot Linux / StarryOS（TPU BF16）** 完成，所有帧 `state` 固定为 `[0,0]`（与官方 `infer.ipynb` 默认 `STATE=None` 一致）。

- RK3588 历史 stb_image 路径 RKNN fp16 与 ORT CPU 均为 **658/666（98.80%）**，误判帧完全重合；新增 libjpeg 后端后，分组混合量化候选为 **666/666**，fp16 为 **665/666**（仅剩 `frame_000571` 被 `1e-6` 直行阈值判为 `straight`，非方向翻转），原有 8 帧 JPEG 解码差异已消除。
- SG2002 BF16 在 Linux 与 StarryOS 上均为 **642/666（96.40%）**，两环境 666 帧原始输出逐字节一致（SHA-256 `ac863ae6...d162b6d`）：24 帧错误（20 帧 `left→right`、4 帧 `left→straight`，参考均为 `left`；临界带 `|L-R|<5e-4` 内 16/43，非临界带 8/623）；归一化动作余弦均值 0.999990、最小 0.999843，反归一化动作 MAE 2.435e-4，首步 `L-R` 平均偏差 `+5.57e-4`。详见 [`task1.md`](task1.md) §1.1、[`regression.md`](regression.md) 与 [`preprocess.md`](preprocess.md)。

![SG2002 BF16 666 帧误差分析](figures/fig_sg2002_error_analysis.png)

> 图：SG2002 BF16 666 帧误差分析。红色点为 24 个方向错误帧；`|L-R|<5e-4` 临界带只是分析口径，不是官方豁免线。逐帧数据见 `docs/figures/data/sg2002_666_frames.csv`。

## 4. 混合量化精度取舍（含校准集局限更正）

**核心选型结论**：fp16 不做 INT8 校准，其精度不受校准集影响；在本模型与当前校准产物下，fp16 精度明显优于 auto-hybrid，因此作为提交主模型是稳妥选择。后续在固定校准集下完成分组验证的混合量化候选（重参数化 ONNX + `backbone.6.1`/`backbone.7.1` INT8，其余 FP16）见 §4.2；它仍是实验候选，尚未替换 fp16 提交模型，且**不代表整块视觉骨干都适合 INT8**。

| 方案 | 体积 | 延迟（Ubuntu） | 最小余弦 | 方向正确情况 | 是否提交 |
|---|---|---|---|---|---|
| **fp16** | **97.15 MiB**（101,865,934 B） | `rknn_run` 17–19 ms（1000 次单流 20.7 ms 量级） | **0.99986** | 黄金帧全对；PIL 固定输入 1/666；C JPEG 回归 658/666 | **✅ 提交版** |
| auto-hybrid | 95 MB | 12.9 ms | 0.979（另一记录最高 0.9999，部分帧低于 0.999） | 部分帧方向翻转（如 `frame_000050`） | 否 |
| w8a8 全 int8 | 53 MB | 12.5 ms | 0.289（早期校准产物） | 输出塌缩，方向错误 | 否 |
| **当前已验证候选**：重参数化 ONNX + `backbone.6.1`/`backbone.7.1` INT8，其余 FP16 | **95,812,046 B**（约 91.37 MiB） | stb_image 路径 1000 次单流 **17.265 ms**；libjpeg 路径本次 **19.135 ms**（FP16 对照约 20.582 ms） | 0.999879（666 帧最小余弦） | 固定 PIL 666 帧 **0/666**（实际完成 666 帧测试、错误数为 0）；C JPEG 回归 stb 路径 658/666、libjpeg 路径 **666/666**；黄金门禁 2/2 | 否（实验候选，未替换 fp16） |

> **校准集口径更正（脚本已修正，模型待重测）**：上文原写“`tools/make_calib_dataset.py` 的校准集 state 取自 parquet 真实值”。经核查，旧版脚本第 35 行确为 `state = normalize_state([0.0, 0.0], stats)`，即用常量 `[0,0]` 作为全部校准样本的状态输入，导致 `state` 分布偏窄，是造成 w8a8 量化尺度失配（输出塌缩）的可能原因之一。**该脚本现已修正**：默认按帧文件名从官方 parquet 匹配真实 `observation.state`（在官方 666 行 parquet 上验证 666/666 精确对应，真实 `state` 范围 `[-0.1,-0.1]`～`[0.2,0.2]`），旧行为保留 `--constant-zero-state` 仅供复现历史实验。因此 **0.289 与 0.979 仍是旧零状态校准条件下的历史实测产物，不能作为 INT8 或混合量化精度上限的定论**；表中精度数字对应旧模型产物，需用新校准集重转模型后更新。在重测完成前，本队不宣称“INT8 在本模型上必然不可用”，只陈述“当前已测产物不达标，故提交 fp16”。

复现命令（校准产物需先用 `tools/make_calib_dataset.py` 生成；若改读真实 state 请同步重生成校准集）：

```bash
python3 tools/build_rknn.py fp16   --onnx build/act_4d.onnx --out apps/act_infer/models/act_fp16.rknn
python3 tools/build_rknn.py int8   --onnx build/act_4d.onnx --out build/rknn/act_int8.rknn \
                                   --calib build/rknn/calib/dataset.txt
python3 tools/build_rknn.py hybrid --onnx build/act_4d.onnx --out apps/act_infer/models/act_hybrid.rknn \
                                   --calib build/rknn/calib/dataset.txt
```

![RK3588 量化消融](figures/fig_quantization_ablation.png)

> 图：RK3588 Ubuntu 固定 PIL 输入下的量化消融；混合候选（91.37 MiB、0/666）仅命中 `backbone.6.1`/`backbone.7.1`，未替换正式 fp16 提交模型；w8a8/auto-hybrid 行为旧零状态校准产物。

### 4.1 post-LayerNorm 通道尺度重参数化实验（I&S-ViT / RepQ-ViT）

参考 I&S-ViT（IEEE TPAMI 2025）与 RepQ-ViT（ICCV 2023）的 Stage 2 思路，本仓库
新增了严格等价的离线重参数化工具与板端 A/B 流程，用于验证“把 post-LayerNorm 激活的
per-channel 尺度折叠为 layer-wise 尺度”能否改善 RK3588 的全 int8 精度。
完整实验记录见 [`docs/重参数化实验总结.md`](重参数化实验总结.md)。

- `tools/reparam_layernorm.py`：在 ONNX 上做等价仿射折叠（LayerNorm affine +
  后续 Linear/MHA 权重偏置 + 位置编码 Add 常量），支持 `--scope final`
  （仅 `decoder.norm -> action_head`）与 `--scope all`（22 个 LayerNorm / 45 个投影 /
  13 处位置编码 Add）；改写前后黄金帧 FP32 最大绝对变化 **8.34e-7**。
- `tools/probe_action_head_quant.py`：离线动作头激活 8-bit 探针（16 帧均匀校准，
  650 帧评估，方向以同输入 FP32 第一步左右轮速为参考）。
- `tools/build_rknn.py int8`：同一配置（`kl_divergence` + channel weight）生成全 int8 RKNN。

离线动作头探针（仅动作头输入激活 int8，权重与其余网络保持 FP32）：

| 650 帧离线探针 | 常规 per-tensor int8 | 重参数化后 per-tensor int8 |
|---|---|---|
| 归一化 8×3 动作 MAE | 0.023069 | **0.002085**（与 per-channel 量化一致） |
| 首步方向翻转 | 175 / 650 | **9 / 650** |
| 其中临界帧（`abs(left-right) < 5e-4`） | 25 / 43 | 8 / 43 |
| 其中非临界帧 | 150 / 607 | **1 / 607** |

RK3588 板端全 int8 A/B（同一 128 帧校准集、`kl_divergence`、channel weight、core 3，
666 帧 PIL 预处理输入，RKNN-Toolkit-Lite2 实测）：

| 模型 | 体积 | 666 帧方向翻转 | 临界帧翻转 | 非临界帧翻转 | 动作 MAE（反归一化） |
|---|---|---|---|---|---|
| fp16（提交版） | 98 MB | 1/666* | 1/43 | 0/623 | 0.000084 |
| 全 int8 原始 ONNX | 51 MB | 294/666 | 22/43 | 272/623 | 0.015806 |
| 全 int8 + final LN 重参数化 | 51 MB | 254/666 | 24/43 | 230/623 | 0.014285 |
| 全 int8 + 全部 22 个 LN 重参数化 | 51 MB | 225/666 | 23/43 | 202/623 | 0.014787 |
| auto-hybrid + 全部 LN 重参数化（默认阈值） | 59 MB | 193/666 | 16/43 | 177/623 | 0.014531 |

\* 本表用 PIL 预处理固定输入；C 程序板端 JPEG 解码回归的 fp16 为 8/666（全为临界帧），
差异来自 JPEG 解码器，与量化无关（见 `docs/regression.md`）。`act_infer` 的 RKNN
后端按现有契约只接受 FLOAT16/FLOAT32 输入的模型，因此 int8 A/B 只用于精度评估，
不作为可提交部署路径。

PyTorch 仿真中仅把全部 LayerNorm 输出按 per-channel int8 量化、其余保持 FP32 时，
动作 MAE 5.6e-5、方向翻转 1/666（与 FP32 基线相同），说明重参数化在离线数学上有效；
但 RK3588 全 int8 模型还会对权重、注意力/Softmax、GELU、残差与输入激活做量化，
剩余误差主要由这些量化点主导。**结论：仅 Stage 2 重参数化不能使全 int8 达标，
提交仍用 fp16**；若继续推进需要 I&S-ViT 的 Stage 1/3 通道量化优化与权重量化，
或保留混合量化 fp16 回退策略。

### 4.2 已找到并验证一个可部署的分组混合量化方案：重参数化 ONNX + backbone.6.1/backbone.7.1 INT8（其余 FP16）

状态：**已找到并验证一个可部署的分组混合量化方案**（当前已验证候选，未替换正式 fp16 提交模型，未提交/推送 Git）。
详细实验矩阵、日志与复现命令见 [`docs/混合量化后续实验总结.md`](混合量化后续实验总结.md)。

统一结论：
- PIL 固定输入 666 帧方向错误 **0/666**；0/666 表示 666 帧中错误数为 0，不表示没有进行测试。
- 该结论只适用于 `backbone.6.1 + backbone.7.1`，不能外推为整块视觉骨干均可 INT8。
- 历史 stb_image 路径的 C JPEG 回归为 **658/666**，8 个差异帧与 FP16 基线相同，原因是 JPEG 解码差异，而非混合量化新增错误；新增 libjpeg 后端后，**候选 C JPEG 回归为 666/666**，FP16 对照为 **665/666**（仅剩 `frame_000571` 被直行阈值判为 `straight`，非方向翻转）。

- 策略：`tools/policies/backbone_tail_int8_rest_fp16.json` 基于全部 LayerNorm 重参数化
  ONNX，仅将 `backbone.6.1`（5 个张量）与 `backbone.7.1`（11 个张量）共 16 个目标张量设为
  INT8，其余 280 个张量经 default float16 覆盖；`step2_report.json` 记录规则命中数量与名单。
- 编译图已核实（非仅看体积）：`compiled_graph_summary.json` 显示输入 image/state 与输出
  action 均为 FLOAT16，编译图 230 个 FLOAT16 算子 + 10 个 INT8 算子（共 240 个）；INT8 算子全部位于
  `backbone.6.1`/`backbone.7.1` 内（含块输出 INT8→FLOAT16 边界转换），其它模块无 INT8。
- 固定 PIL 666 帧复测：**0/666 方向错误**（临界 0/43、非临界 0/623；校准 0/128、非校准 0/538），
  反归一化 MAE 0.0001186484、归一化 MAE 0.0012891068、最小余弦 0.99987856。
- 模型精确字节数 **95,812,046**；独立构建
  `RKNN_PYTHON=... bash scripts/build_candidate.sh` 产物位于
  `build/rknn/candidates/backbone_tail_int8/model.rknn`（SHA-256
  `8d05a4d79cb0e6610e54bceb35a4f9dd50469517568f143b2585189a8748715d`；保留的历史实验产物
  字节数相同、逐帧输出一致，SHA-256 `b4b7ab...`，差异来自 SDK 导出元数据）。
- 现有 C/RKNN 程序可直接加载候选（输入 image/state FP16、输出 action FP16、zero-copy 启用，
  未放宽 dtype/形状/方向判据）：黄金门禁 **2/2**；历史 stb_image 路径 C JPEG 回归 **658/666**，8 个差异帧
  （`frame_000008..11,000219..221,000379`）与 fp16 基线完全相同，非临界帧 623/623；
  新增 libjpeg 后端后**候选 C JPEG 回归为 666/666**，FP16 对照为 **665/666**（仅剩 `frame_000571` 被直行阈值判为 `straight`），
  原有 8 帧 JPEG 解码差异已消除；1000 次单流实测 **17.265 ms**（历史同口径 17.821 ms；独立重建 17.436 ms，
  FP16 基线 20.582–20.747 ms），VmRSS 约 105.5–109.2 MB、VmHWM 约 195.9–198.4 MB。
- 边界：整块视觉骨干 INT8 不达标（B0 11/666、B1 6/666 方向错误；stem/layer1–4 单独 INT8
  均引入新增临界错误），本候选只验证了两个残差块，不能外推为整块视觉骨干适合 INT8。
- 解码器修复：`apps/act_infer` 新增 `ACT_USE_LIBJPEG`（默认 ON，找到系统 libjpeg 时使用，
  找不到自动回退 stb_image），实测候选 libjpeg 回归 666/666；历史 stb_image 的 8 帧差异已消除。
  回归报告：`build_libjpeg/reports/regress_candidate.json`、`build_libjpeg/reports/regress_fp16.json`。
- 部署：`scripts/deploy_board.sh --model <candidate.rknn>` 可部署到独立目录（临时 DEST
  自检 `pass=2 fail=0`）；[StarryOS 真板](task2.md) §3.5 另测黄金帧 2/2，推理均值分别为 70.3 / 42.3 ms（各 3 次）。

> 校准集说明：上述 int8 / 混合量化 / 重参数化数据均基于**旧版**固定 `state=[0,0]` 校准集生成的
> 模型产物（与推理默认输入一致）。`tools/make_calib_dataset.py` 现已改为默认按帧文件名
> 从官方 parquet 匹配真实 `observation.state`（保留 `--constant-zero-state` 供历史复现），
> 因此需重新生成校准集、重转模型后复测，才能更新上表精度数字。

## 6. 官方要求五项指标对照（StarryOS 目标值 + Ubuntu 对照值分列）

| 官方要求项 | StarryOS 目标环境实测 | Ubuntu / Linux 对照实测 |
|---|---|---|
| 可执行文件大小 | 任务三/二自研 `act_infer`（双后端同一 aarch64 二进制）**370 KB**；任务一使用系统工具 `/usr/bin/model_runner` 及批量回归脚本 `tools/licheerv/tpu_ctypes_batch.py`（脚本大小约 7 KB） | 同一 `act_infer` 二进制 **370 KB**；SG2002 批量回归脚本同左 |
| 模型大小 | 任务三 ONNX **193.26 MiB**；任务二 RKNN fp16 **97.15 MiB**；任务一 BF16 cvimodel **约 96 MB**（99,919,944 B） | 同左（int8 早期产物 53 MB，精度不达标未采用） |
| 运行时内存占用 | 任务三 QEMU VmHWM 最大 **337,756 kB（约 330 MiB）**；任务二 StarryOS 真板以 Ubuntu 对照值口径参考（见右列）；任务一 SG2002 StarryOS 模型分配于 ION carveout `0x89500000`（98,766,992 B），进程 RSS 未单独采集 | RKNN fp16 **110.2 MiB 稳态 / 206.9 MiB 峰值**；ORT **294 MB**（Ubuntu 值，不代表 StarryOS）；SG2002 Linux 批量脚本 VmPeak **115,704 kB**、稳态 RSS **14,288 kB** |
| 推理时长 | 任务三 QEMU **约 17.0 s**（TCG）；任务二 RK3588 StarryOS **51.6–55.7 ms**；任务一 SG2002 StarryOS 两帧单次 **91.2–92.4 ms**，666 帧均值 **90.691 ms/帧**（一次加载 18.359 s） | 任务二 Ubuntu `rknn_run` **17–19 ms**（长跑 22.5 ms）；ORT **72 ms**；SG2002 Linux `model_runner` **86.2 ms**，666 帧均值 **86.342 ms/帧**（一次加载 8.703 s） |
| 左转/右转标志性数据 | 三平台 StarryOS 两帧黄金向量全部方向正确；SG2002 StarryOS 另完成 666 帧全量回归 **642/666（96.40%）**，与 Linux 原始输出逐字节一致（详见 §3、`docs/regression.md`） | RK3588 666 帧 stb_image 基线 **658/666（98.80%）**、libjpeg 候选 **666/666**、fp16 **665/666**；SG2002 Linux 666 帧 **642/666（96.40%）** |

## 7. 测量方法

| 指标 | 采集方式 |
|---|---|
| 推理时长 | `clock_gettime(CLOCK_MONOTONIC)` 包住 `rknn_run` / `OrtRun`，`--iters N` 取平均；黄金门禁与 StarryOS 自检用 N=3，批量回归用 N=1；SG2002 单次用 `model_runner --enable-timer` 输出，666 帧批量回归用 `tpu_ctypes_batch.py` 在每次 `CVI_NN_Forward` 前后计时取均值/极值（不含模型加载与文件 IO） |
| 内存占用 | 自研 C 程序内读 `/proc/self/status` 的 `VmHWM`（峰值）与 `VmRSS`（当前常驻）；SG2002 Linux 批量脚本同样读取该接口；SG2002 StarryOS 仅记录内核 ION carveout 分配地址/长度 |
| 模型加载 | 从 `rknn_init` / `CreateSession` 前后计时；SG2002 批量脚本从 `CVI_NN_RegisterModel` 前后计时 |
| 预处理 | `act_infer` 内 JPEG 解码 + 缩放 + 归一化计时（`preprocess_ms`）；SG2002 当前输入为主机生成的 `.npz` 或 602,120 B/帧 raw 流，无板上预处理计时 |
| 方向判定 | `|left-right| >= 1e-6` 时比较大小（`left < right` 为 left，否则 right）；`|left-right| < 1e-6` 判 `straight`（本数据集 666 帧参考无此情况） |

## 8. 长时间运行稳定性（RK3588 Ubuntu Linux 实测）

2026-12-13，RK3588 **Ubuntu Linux** 下 NPU fp16，单进程连续 1000 次推理（warmup 50）：

| 项 | 结果 |
|---|---|
| 平均单次 | **22.5 ms**（短跑 17–19 ms；持续负载下变慢） |
| VmHWM | **206.9 MiB**（与单次测量一致，不随推理次数增长） |
| 结束 VmRSS | **110.2 MiB**（与单次测量一致） |
| 输出 | 第 1000 次仍为 `direction=left` |

结论：在该 1000 次测试中**未观察到进程 RSS/VmHWM 增长**。峰值 206.9 MiB 来自模型加载临时缓冲，稳态 110.2 MiB。持续负载下平均耗时从 ~18 ms 升至 22.5 ms（约 +20%），未测温度与频率，不作热节流定论。**该测试在 Ubuntu 下完成，StarryOS 内尚未做同等时长压力测试。**

复现：

```bash
./build/act_infer --backend rknn --model apps/act_infer/models/act_fp16.rknn \
  --stats apps/act_infer/assets/stats.json --image apps/act_infer/assets/frame_000000.jpg \
  --state 0,0 --core 3 --warmup 50 --iters 1000 --json
```

## 9. 重启后自检证据（Ubuntu Linux 与 StarryOS）

Ubuntu Linux 冷启动首次登录自动触发 `/etc/profile.d/act_golden.sh`（2026-12-13）：

```
ACT_GOLDEN_RESULT pass=2 fail=0 backend=rknn
STARRY_ACT_NPU_BOOT_OK
```

原始日志：[`apps/act_infer/assets/logs/task2_ubuntu_freshboot.log`](../apps/act_infer/assets/logs/task2_ubuntu_freshboot.log)。StarryOS 侧实测片段与部署说明见 [`task2.md`](task2.md) 与 [`task1.md`](task1.md)。
