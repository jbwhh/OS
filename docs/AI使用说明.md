# AI 使用说明

按赛题要求，说明本项目 AI 参与部分与人工参与部分，以及每部分的验证方式。
逐条来源与更细的分工见 [`attribution.md`](attribution.md)。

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
