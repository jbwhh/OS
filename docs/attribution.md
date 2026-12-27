# 借鉴来源与 AI 使用说明

## 1. 本仓库原创部分

| 文件 | 说明 |
|---|---|
| `apps/act_infer/src/act_main.c` | 参数解析、计时、`/proc/self/status` 内存统计、JSON/文本双输出 |
| `apps/act_infer/src/act_preprocess.c` | 调用 stb_image 解码 + **自写 C 代码复刻 PIL 兼容两趟三角滤波重采样**（算法规则参考 Pillow，未复制源文件）+ ImageNet 归一化 |
| `apps/act_infer/src/act_backend_ort.c` | ONNX Runtime C API 封装（零拷贝张量输入/输出、输入名解析） |
| `apps/act_infer/src/act_backend_rknn.c` | RKNN C API 封装（多输入 `rknn_inputs_set`、`core_mask`、SDK 版本查询） |
| `apps/act_infer/src/act_stats.c` | 官方 `stats.json` 的最小 JSON 解析（无第三方依赖） |
| `apps/act_infer/CMakeLists.txt` | 单文件双后端开关：`-DACT_BACKEND_ORT=ON/OFF`、`-DACT_BACKEND_RKNN=ON/OFF` |
| `tools/*.py` | ONNX 导出、校准集生成、RKNN 转换、666 帧回归、逐层精度探针 |
| `scripts/check_golden.sh` | 黄金向量门禁 |

## 2. 外部来源（逐条注明）

| 来源 | 许可 | 使用方式 |
|---|---|---|
| [tgoskits](https://github.com/rcore-os/tgoskits) | Apache-2.0 | 使用其 StarryOS 内核、`rootfs-aarch64-debian.img`、`cargo starry` 构建链、板级配置；`scripts/setup_starryos.sh` 默认锁定提交 `a30dc89` |
| [官方 proj57](https://github.com/chenlongos/proj57) | 赛题材料（组委会提供） | `act/modeling_act.py`、`configuration_act.py` 用于加载 checkpoint 与 ONNX 导出 |
| [ONNX Runtime](https://github.com/microsoft/onnxruntime) | MIT | 预编译 `libonnxruntime.so.1.31.1`（PyPI aarch64 wheel 提取）+ C API 头文件 |
| [RKNN Toolkit2 / rknpu2](https://github.com/airockchip/rknn-toolkit2) | Rockchip 随 SDK 发布 | `librknnrt.so` 2.5.0、`rknn_api.h`；转换流程参考其官方示例 |
| [TPU-MLIR](https://github.com/sophgo/tpu-mlir) | Apache-2.0 | 1.31 wheel（GitHub Release）用于 ONNX → MLIR → BF16 cvimodel（cv181x） |
| [stb_image.h](https://github.com/nothings/stb) | 公有领域 / MIT | JPEG 解码单头文件库（已随仓库附带于 `apps/act_infer/third_party/stb_image.h`） |
| [Pillow (PIL fork)](https://github.com/python-pillow/Pillow) | MIT-CMU | 算法规则参考：`act_preprocess.c` 参考其 `ImagingResample` 两趟双线性抗锯齿与 22 位定点舍入规则重写 C 代码，未复制 Pillow 源文件；出处已在该源文件头部注明 |
| [libjpeg-turbo](https://github.com/libjpeg-turbo/libjpeg-turbo) | BSD 风格许可（以系统包版权文件为准） | `act_preprocess.c` 的可选 libjpeg JPEG 解码后端（系统 `libjpeg.so`，不随仓库分发；找不到自动回退 stb_image），实测与 Pillow 解码逐字节一致 |
| [czwdysj/act-starryos-rk3588](https://github.com/czwdysj/act-starryos-rk3588) | **无 LICENSE** | **仅参考思路**（混合量化流程、`core_mask` 用法、板端 benchmark 设计），未复制任何代码 |
| [czwdysj/act-starryos-deploy](https://github.com/czwdysj/act-starryos-deploy) | **无 LICENSE** | **仅参考思路**（QEMU ORT 路线、rootfs 注入方式）；其一并提供的 `stats.json` 用于**校验**归一化参数，本仓库 `apps/act_infer/assets/stats.json` 为官方数据集元数据同值副本 |
| [manbo1234/proj57-starryos-sg2002-act](https://github.com/manbo1234/proj57-starryos-sg2002-act) | **无 LICENSE** | **仅参考思路**（BF16 cvimodel 路线、StarryOS 上运行 model_runner、**ION carveout 内存预留思路与缺口（对方仓库已公开同名 `.patch`）**、热路径日志降级经验），未复制代码；本队在 carveout 分配器上实现了独立的 bump + `live` 计数复位变体 |
| [maekawatoshiki/altius](https://github.com/maekawatoshiki/altius) | MIT/Apache 双许可 | 备选纯 Rust ONNX 运行时，未采用 |
| [tonyzhaozh/act](https://github.com/tonyzhaozh/act) | MIT | ACT 论文原始实现，用于理解模型结构 |
| [I&S-ViT](https://arxiv.org/abs/2311.10126) / [zysxmu/IaS-ViT](https://github.com/zysxmu/IaS-ViT) | 论文（TPAMI 2025）；代码仓库无 LICENSE | 参考 post-LayerNorm 通道尺度重参数化公式（Stage 2），独立实现 `tools/reparam_layernorm.py`，未复制代码 |
| [RepQ-ViT](https://github.com/zkkli/RepQ-ViT) | Apache-2.0 | 参考 scale reparameterization 公式对照，未复制代码 |

> 所有外部仓库的完整副本存放在开发机 `repos/` 目录（不随交付仓库上传），
> 仅作对照阅读，交付代码不包含其内容。

## 3. AI 使用说明

按赛题要求，本节说明 AI 参与部分与人工参与部分。详细提示词与验证方式见
[`AI使用说明.md`](AI使用说明.md)。

### 3.1 AI 工具与用途

| 环节 | AI 工具 | 具体使用目的 |
|---|---|---|
| 代码骨架与工具脚本 | DeepSeek | 生成 C11 推理程序与 Python 工具链初版 |
| 代码评审与修复 | DeepSeek | 按代码评审的 P1/P2/P3 清单修复并补单元测试 |
| 文档撰写 | DeepSeek | 设计方案、指标表、部署手册等文档初稿 |
| 跨平台调试 | DeepSeek | 辅助定位 SG2002 ION carveout 缺口、预处理量化差异等工程问题 |
| 报告事实核对 | OpenAI Codex | 文档修订阶段按现有文件校正表述，未新增板测结果 |
| 需求梳理与批量修改 | Zcode | 任务拆分、本地代码检索与定位、批量重复性修改 |
| 架构讨论与问题排查 | Claude | 方案对比、代码解释、复杂问题排查思路 |
| 局部编码与测试补充 | GLM | 测试用例补充、文档初稿 |
| 中文文档润色 | Minimax | 注释与说明文字的表述规范化 |

### 3.2 AI 生成

- `apps/act_infer/src/*.c` 的初版代码骨架（接口设计、CMake 双后端开关、参数解析）
- `tools/export_onnx.py`、`export_onnx4d.py`、`make_calib_dataset.py`、`build_rknn.py`、`regress.py`、`reparam_layernorm.py`、`probe_action_head_quant.py`
- 文档初稿（本文件、`metrics.md`、`deploy.md`）

`tools/` 目录递归共 **24 个脚本**（23 个 `.py` + 1 个 `.sh`），
Python 合计约 4838 行，均属上述「工具链脚本」范围，其中绝大多数由 AI 生成。

### 3.3 人工完成

- 全部**数值判据的确认**：黄金向量的期望值、`stats.json` 归一化参数的取舍、
  `frame_000227` 方向翻转问题的根因定位
- **预处理分层误差定位**：确认 C resize 在相同解码像素下与 PIL 逐位一致（max diff = 0），
  并定位端到端残余差异（最大 2 LSB）来自 stb_image 与 libjpeg 解码器不同
- **量化方案决策**：识别出 RK3588 `w8a8` 全 int8 输出塌缩，改为 fp16/auto-hybrid 并给出精度对照
- **系统级问题定位与修复决策**：rknpu 单次分配上限、SG2002 ION carveout、U-Boot FIT `bootm` 缺陷的根因判断与方案选择
- 所有板端实测与结果判读

### 3.4 每部分的验证方式

| AI 产出 | 验证 |
|---|---|
| 推理程序 | 两帧黄金向量必须与 PyTorch 参考方向一致，且数值差 < 1e-3 |
| 预处理实现 | 分层验证：C resize 作用于 PIL 解码像素时 100% 一致（max diff = 0）；完整链路（含 stb_image）对比 torchvision 最大差 2 LSB（97.6–98.1% 像素完全一致），并在 666 帧回归中如实报告 8 帧方向不一致 |
| ONNX 导出 | `onnx.checker` + ORT 推理对比 PyTorch，最大绝对误差 5.2e-08（4D）/ 7.2e-07（5D） |
| RKNN 转换 | 同帧对比 ORT fp32 输出，计算余弦相似度与最大绝对差 |
| 回归脚本 | 666 帧全量跑通，输出与实际 `act_infer` 行为一致 |
| LayerNorm 重参数化工具 | 黄金帧 ONNX 改写前后 FP32 最大绝对差 8.34e-7；主机单测；板端全 int8 A/B 复测 |
