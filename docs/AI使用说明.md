# AI 使用说明

按赛题要求，说明本项目 AI 参与部分与人工参与部分，以及每部分的验证方式。
逐条来源与更细的分工见 [`attribution.md`](attribution.md)。

## AI 工具与版本

| 环节 | AI 工具 | 模型 / 版本 | 具体使用目的 |
|---|---|---|---|
| 代码骨架与工具脚本 | <工具名，如 Kimi / ZCode> | <模型与版本> | 生成 C 推理程序与 Python 工具初版 |
| 代码评审与修复 | <工具名> | <模型与版本> | 按 CODE_REVIEW 清单修复 P1/P2/P3 并补单测 |
| 文档撰写 | <工具名> | <模型与版本> | 设计方案、指标、部署等文档初稿 |

> 请按实际使用情况填写工具名称与版本（赛题要求必须列明）。

## 主要提示词 / 交互方式

采用"任务描述 + 接口契约 + 验收标准"的提示方式，多轮迭代：
- 推理程序：给定 ACT 模型结构、输入输出契约（单帧 JPEG + 2 维状态 → 8×3 动作 chunk）
  与"预处理需与 torchvision 对齐"的验收标准，让 AI 生成 C11 双后端推理程序。
- 代码修复：以 `CODE_REVIEW_FIXES.md` 的 P1/P2/P3 清单为输入，要求修复并补主机端单元测试，
  且不改动模型与基准数据。
- 交互节奏：AI 生成 → 人工核对数值判据 → 板端实测验证 → 反馈修正。

## AI 生成

- `apps/act_infer/src/*.c` 的初版代码骨架（接口设计、CMake 双后端开关、参数解析）。
- `tools/` 下的 `export_onnx.py`、`export_onnx4d.py`、`make_calib_dataset.py`、`build_rknn.py`、`regress.py`。
- 文档初稿（`attribution.md`、`metrics.md`、`deploy.md` 等）。
- 按 `CODE_REVIEW_FIXES.md` 清单完成的 P1/P2/P3 修复与主机端单元测试（见 `修改报告.md`）。

## 人工完成

- **数值判据确认**：黄金向量期望值、`stats.json` 归一化参数取舍、`frame_000227` 方向翻转的根因定位。
- **预处理精度对齐**：发现 PIL 两趟三角滤波的量化行为，把与 torchvision 的差异压到 ±1 LSB（2.1% 像素）。
- **量化方案决策**：识别 RK3588 `w8a8` 全 int8 输出塌缩，改为 fp16 / auto-hybrid 并给出精度对照。
- 全部板端实测与结果判读。

## 验证方式

| AI 产出 | 验证 |
|---|---|
| 推理程序 | 两帧黄金向量与 PyTorch 参考方向一致，数值差 < 1e-3 |
| 预处理实现 | 与 `torchvision.transforms.Resize` 逐元素对比，uint8 差异 ≤ 1（2.1% 像素），float 相关系数 0.99999 |
| ONNX 导出 | `onnx.checker` + ORT 对比 PyTorch，最大绝对误差 5.2e-08（4D）/ 7.2e-07（5D） |
| RKNN 转换 | 同帧对比 ORT fp32 输出，计算余弦相似度与最大绝对差 |
| 回归脚本 | 666 帧全量跑通，输出与实际 `act_infer` 行为一致 |
| 代码修复 | `apps/act_infer/tests/run_tests.sh` 主机端单元测试（core / cli / regress / build_rknn） |
