# AI 使用说明

按赛题要求，说明本项目 AI 参与部分与人工参与部分，以及每部分的验证方式。
逐条来源与更细的分工见 [`attribution.md`](attribution.md)。

## AI 工具与用途

| 环节 | AI 工具 | 具体使用目的 |
|---|---|---|
| 代码骨架与工具脚本 | DeepSeek | 生成 C11 推理程序与 Python 工具链初版（`act_main.c` / `act_preprocess.c` / 两个后端封装 / `tools/*.py`） |
| 代码评审与修复 | DeepSeek | 按代码评审的 P1/P2/P3 清单逐项修复，并补主机端单元测试 |
| 文档撰写 | DeepSeek | 设计方案、指标表、部署手册、各任务说明等文档初稿 |
| 跨平台调试与问题定位 | DeepSeek | 辅助定位 SG2002 ION carveout 缺口、预处理量化差异、跨后端输出比对等工程问题 |
| 报告事实核对 | OpenAI Codex | 文档修订阶段按现有文件校正表述，未新增板测结果 |
| 需求梳理与批量修改 | Zcode | 任务拆分、本地代码检索与定位、批量重复性修改 |
| 架构讨论与问题排查 | Claude | 方案对比、代码解释、复杂问题排查思路 |
| 局部编码与测试补充 | GLM | 测试用例补充、文档初稿 |
| 中文文档润色 | Minimax | 注释与说明文字的表述规范化 |

> 所有 AI 产出均经人工编译、板端实测与数值核对后才计入最终结果，
> **未直接采纳任何未经实测的 AI 输出**。

## 主要提示词 / 交互方式

采用「任务描述 + 接口契约 + 验收标准」的提示方式，多轮迭代。以下为代表性提示词（已脱去敏感路径与个人信息）：

**① 生成推理程序骨架**

> 用 C11 实现一个 ACT 模型推理程序，单文件双后端（ONNX Runtime / RKNN）通过 CMake 开关切换。
> 输入契约：单帧 JPEG（任意宽高）+ 2 维轮速状态向量（[left_vel, right_vel]）；输出契约：8×3 动作 chunk（t=8 步，每步 3 维）。
> 缩放需与 torchvision 的 `Resize`（PIL 双线性）对齐（设定目标容差 uint8 ≤ 1 LSB）。
> 要求：零拷贝喂入张量、输出同时支持 JSON 与纯文本、支持 `/proc/self/status` 统计稳态与峰值内存。
> 验收标准：给定两帧黄金向量，输出方向须与参考一致且数值差 < 1e-3。

**② 代码评审与修复**

> 以代码评审的 P1/P2/P3 清单为输入逐项修复，要求补主机端单元测试，
> 且不得改动模型文件与基准数据；修复后 `apps/act_infer/tests/run_tests.sh` 须全部通过。

**③ 精度问题定位**

> 板端预处理结果与 torchvision 存在约 2.1% 像素的 uint8 差异，定位到 PIL 两趟三角滤波的量化行为；
> 给出可复现的对比脚本与量化舍入修正方案，并说明为什么该差异不会影响动作方向判定。

**④ 量化方案决策**

> RK3588 上 `w8a8` 全 int8 量化导致动作输出塌缩，给出 fp16 / auto-hybrid / int8 三方案的
> 精度与时延对照，并说明选择 fp16 的理由。

**交互节奏**：AI 生成 → 人工核对数值判据 → 板端实测验证 → 反馈修正。
每一轮 AI 产出都必须通过下列验证方式中至少一项才会被接受。

## AI 生成

- `apps/act_infer/src/*.c` 的初版代码骨架（接口设计、CMake 双后端开关、参数解析）。
- `tools/` 下的 `export_onnx.py`、`export_onnx4d.py`、`make_calib_dataset.py`、`build_rknn.py`、`regress.py`。
- 文档初稿（`attribution.md`、`metrics.md`、`deploy.md` 等）。
- 按代码评审 P1/P2/P3 清单完成的修复与主机端单元测试。

`tools/` 目录递归共 **24 个脚本**（23 个 `.py` + 1 个 `.sh`），合计约 4838 行 Python，
均属上述范围，其中绝大多数由 AI 生成。逐条归属见 [`attribution.md`](attribution.md)。

## 人工完成

- **数值判据确认**：黄金向量期望值、`stats.json` 归一化参数取舍、`frame_000227` 方向翻转的根因定位。
- **预处理分层误差定位**：复刻 PIL 两趟三角滤波量化行为，使 resize 算子在相同输入像素下与 PIL 逐位一致（max diff = 0）；复核确认端到端 stb_image 链路与 torchvision 最大差为 2 LSB，而非提示词设定的 ≤1 LSB 目标。
- **量化方案决策**：识别 RK3588 `w8a8` 全 int8 输出塌缩，改为 fp16 / auto-hybrid 并给出精度对照。
- **系统级问题定位与修复决策**：rknpu 单次分配上限、SG2002 ION carveout、U-Boot FIT `bootm` 缺陷的根因判断与方案选择。
- 全部板端实测与结果判读。

## 验证方式

| AI 产出 | 验证 |
|---|---|
| 推理程序 | 两帧黄金向量与 PyTorch 参考方向一致，数值差 < 1e-3 |
| 预处理实现 | 分层对比：C resize 单独验证 100% 逐位一致（max diff = 0）；端到端因 stb_image 与 libjpeg 差异最大 2 LSB。提示词原定目标 ≤1 LSB 未在端到端完全达成，人工核验后按实测最大差 2 LSB 如实披露，未改写数据 |
| ONNX 导出 | `onnx.checker` + ORT 对比 PyTorch，最大绝对误差 5.2e-08（4D）/ 7.2e-07（5D） |
| RKNN 转换 | 同帧对比 ORT fp32 输出，计算余弦相似度与最大绝对差 |
| 回归脚本 | 666 帧全量跑通，输出与实际 `act_infer` 行为一致 |
| 代码修复 | `apps/act_infer/tests/run_tests.sh` 主机端单元测试（core / cli / regress / build_rknn） |

评审发现的问题与修复记录见 [`工程问题与修复.md`](工程问题与修复.md)。
