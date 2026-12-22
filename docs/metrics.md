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

## 2. 性能（按运行环境逐行区分）

| 运行环境 | 后端 | 预处理位置 | 模型加载 | 单次推理 | 内存（稳态 / 峰值） | 模型体积 |
|---|---|---|---|---|---|---|
| **QEMU aarch64 TCG + StarryOS** | ORT CPU fp32 | 板上 JPEG 解码 + PIL 缩放 | **44.3 s（首帧）/ 23.8 s（第二帧）** | **17.06 s / 17.02 s**（各 3 次均值，约 17.0 s） | VmHWM **329,332 kB / 337,756 kB**（最大约 330 MiB） | 193.26 MiB（202,647,626 B） |
| **RK3588 + StarryOS v1.4** | RKNN NPU fp16 | 板上 JPEG 解码 + PIL 缩放 | **3.0 s / 1.8 s**（3015.1 / 1796.4 ms） | **55.7 / 51.6 ms**（各 3 次均值） | **未记录（待补测）** | 97.15 MiB（101,865,934 B） |
| **SG2002 + Linux** | TPU BF16 | **主机生成 `.npz`**（未计板上预处理） | — | **86.2 ms**（`model_runner --count 1`） | 待测 | 约 96 MB（ION 申请约 94.2 MiB） |
| **SG2002 + StarryOS** | TPU BF16（`model_runner`） | **主机生成 `.npz`** | — | **92.4 / 91.2 ms**（单次，`Info` 日志未降级） | 待测 | 约 96 MB |
| **RK3588 + Ubuntu（对照）** | RKNN NPU fp16 | 板上 JPEG 解码 + PIL 缩放 | 210 ms | `rknn_run`：**17–19 ms**（短跑）/ **22.5 ms**（1000 次连续）/ **20.9 ms**（批量回归均值） | **110.2 MiB 稳态 / 206.9 MiB 峰值** | 97.15 MiB |
| **RK3588 + Ubuntu（对照）** | ORT CPU fp32 | 板上 JPEG 解码 + PIL 缩放 | 550 ms | `OrtRun` 稳态 **72 ms** | **294 MB**（原记录口径） | 193.26 MiB |
| RK3588 + Ubuntu（早期量化产物，未采用） | w8a8 int8 / auto-hybrid | 板上 JPEG 解码 + PIL 缩放 | 105 ms | 12.5 ms / 12.9 ms | 66 MB（历史测量） | 53 MB / 95 MB |

QEMU 数据全部取自归档原始日志 [`apps/act_infer/assets/logs/task3_qemu_pass.log`](../apps/act_infer/assets/logs/task3_qemu_pass.log)（commit `ca1c664`，2026-12-05）。每帧由 `run_guest.sh` 独立启动一次 `act_infer` 进程（`--iters 3`），因此日志中两次 `model_load_ms` 分别对应两次进程启动。早期 `deploy.md` §3.3 记录过 `avg=25786.4 ms`（25.8 s）的数值，那是**主机预转换 float32 输入**阶段的旧运行（当时 `first_step` 为 `-0.001581` 的参考精确值），不与当前板上 JPEG 预处理归档日志混用。

内存测量：自研程序读 `/proc/self/status` 的 `VmRSS` 与 `VmHWM`。RKNN 峰值 206.9 MiB 来自模型加载时的约 97 MiB 临时缓冲，稳态为 110.2 MiB。StarryOS 真板（RK3588 与 SG2002）的内存指标尚未采集入库，不以 Ubuntu 数值替代。

性能差距分析：RK3588 StarryOS v1.4 两帧方向与 Linux 完全一致，但模型加载慢 **9–16×**、推理慢 **约 2.4×**。**该差距的具体原因尚未做分段计时归因**（文件 IO、内存映射、ioctl 往返、页表/缓存维护或内核日志开销均待排查），此前“瓶颈在 IO/内存路径”仅为推测，现更正为待验证假设。启动需 `docs/deploy.md` §5.3 的 `booti` 流程。

在 **Ubuntu Linux 同环境内**比较，RKNN NPU 相对 ORT CPU 加速约 **3.2–4 倍**（17–22.5 ms vs 72 ms）；QEMU TCG 无硬件加速，17 s 仅证明功能正确（官方 FAQ 不设实时性指标）。

## 3. 全量回归（666 帧，判据 = 与 PyTorch 参考方向一致）

目前 666 帧回归**仅在 RK3588 Ubuntu Linux 上完成**，且所有帧 `state` 固定为 `[0,0]`（与官方 `infer.ipynb` 默认 `STATE=None` 一致）。结果：RKNN fp16 与 ORT CPU 均为 **658/666（98.80%）**，误判帧完全重合。详见 [`regression.md`](regression.md)。

## 4. 混合量化精度取舍（含校准集局限更正）

**核心选型结论**：fp16 不做 INT8 校准，其精度不受校准集影响；在本模型与当前校准产物下，fp16 精度明显优于 auto-hybrid，因此作为主模型是稳妥选择。

| 方案 | 体积 | 延迟（Ubuntu） | 最小余弦 | 方向正确情况 | 是否提交 |
|---|---|---|---|---|---|
| **fp16** | **97.15 MiB** | `rknn_run` 17–19 ms | **0.99986** | 黄金帧全对；666 帧 98.80%（差异来自 JPEG 解码而非量化） | **✅ 提交版** |
| auto-hybrid | 95 MB | 12.9 ms | 0.979（另一记录最高 0.9999，部分帧低于 0.999） | 部分帧方向翻转（如 `frame_000050`） | 否 |
| w8a8 全 int8 | 53 MB | 12.5 ms | 0.289（早期校准产物） | 输出塌缩，方向错误 | 否 |

> **重要更正（校准集口径）**：上文原写“`tools/make_calib_dataset.py` 的校准集 state 取自 parquet 真实值”，与代码不符。经核查，**当前 `tools/make_calib_dataset.py` 第 35 行仍是 `state = normalize_state([0.0, 0.0], stats)`**，即用常量 `[0,0]` 作为全部校准样本的状态输入，导致 `state` 分布偏窄，是造成 w8a8 量化尺度失配（输出塌缩）的可能原因之一。因此 **0.289 与 0.979 均是固定 `state=[0,0]` 校准条件下得到的实测值，不能作为 INT8 或混合量化精度上限的定论**。在把校准脚本改为读取 parquet 真实 `observation.state` 并重新转换模型重测之前，本队不宣称“INT8 在本模型上必然不可用”，只陈述“当前已测产物不达标，故提交 fp16”。重测已列入后续计划。

复现命令（校准产物需先用 `tools/make_calib_dataset.py` 生成；若改读真实 state 请同步重生成校准集）：

```bash
python3 tools/build_rknn.py fp16   --onnx build/act_4d.onnx --out apps/act_infer/models/act_fp16.rknn
python3 tools/build_rknn.py hybrid --onnx build/act_4d.onnx --out apps/act_infer/models/act_hybrid.rknn \
                                   --calib build/rknn/calib/dataset.txt
```

## 6. 官方要求五项指标对照（StarryOS 目标值 + Ubuntu 对照值分列）

| 官方要求项 | StarryOS 目标环境实测 | Ubuntu / Linux 对照实测 |
|---|---|---|
| 可执行文件大小 | 任务三/二自研 `act_infer`（双后端同一 aarch64 二进制）**370 KB**；任务一使用系统工具 `/usr/bin/model_runner`（大小未记录） | 同一 `act_infer` 二进制 **370 KB** |
| 模型大小 | 任务三 ONNX **193.26 MiB**；任务二 RKNN fp16 **97.15 MiB**；任务一 BF16 cvimodel **约 96 MB** | 同左（int8 早期产物 53 MB，精度不达标未采用） |
| 运行时内存占用 | 任务三 QEMU VmHWM 最大 **337,756 kB（约 330 MiB）**；任务二 RK3588 StarryOS **待补测**；任务一 SG2002 StarryOS **待补测** | RKNN fp16 **110.2 MiB 稳态 / 206.9 MiB 峰值**；ORT **294 MB**（Ubuntu 值，不代表 StarryOS） |
| 推理时长 | 任务三 QEMU **约 17.0 s**（TCG）；任务二 RK3588 StarryOS **51.6–55.7 ms**；任务一 SG2002 StarryOS **91.2–92.4 ms** | 任务二 Ubuntu `rknn_run` **17–19 ms**（长跑 22.5 ms）；ORT **72 ms**；SG2002 Linux **86.2 ms** |
| 左转/右转标志性数据 | 三平台 StarryOS 两帧黄金向量全部方向正确（数值见 §1） | 666 帧回归 **658/666（98.80%）**，临界帧分析见 `regression.md` |

## 7. 测量方法

| 指标 | 采集方式 |
|---|---|
| 推理时长 | `clock_gettime(CLOCK_MONOTONIC)` 包住 `rknn_run` / `OrtRun`，`--iters N` 取平均；黄金门禁与 StarryOS 自检用 N=3，批量回归用 N=1；SG2002 用 `model_runner --enable-timer` 输出（含 cviruntime 内部开销） |
| 内存占用 | 自研 C 程序内读 `/proc/self/status` 的 `VmHWM`（峰值）与 `VmRSS`（当前常驻） |
| 模型加载 | 从 `rknn_init` / `CreateSession` 前后计时 |
| 预处理 | `act_infer` 内 JPEG 解码 + 缩放 + 归一化计时（`preprocess_ms`）；SG2002 当前输入为主机生成的 `.npz`，无此项 |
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
