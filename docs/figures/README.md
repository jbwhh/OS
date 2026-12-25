# 可视化图与演示 GIF

本目录保存仓库内直接引用的论文风格指标图、演示 GIF 及其数据源。所有图均由**真实归档日志/逐帧结果**生成，不手工修改数值；生成脚本在 `tools/` 下，主机侧重新生成即可。

## 文件清单

| 文件 | 内容 | 数据来源 |
|---|---|---|
| `demo_sg2002_starryos.gif` | SG2002 StarryOS 666 帧回归的终端回放动画（17 帧、8.4 s、约 56 KB） | `apps/act_infer/assets/logs/task1_starryos_666.log`；Linux/StarryOS 原始输出逐字节一致（SHA-256 `ac863ae6...d162b6d`） |
| `fig_perf_overview.png` | 三平台单次推理时延 / 运行时内存 / 模型体积三联横条图（对数横轴，StarryOS 与对照环境分色） | `README.md`「性能与资源」表与 `docs/metrics.md`；数据在 `tools/make_perf_overview.py` 中内置，仅渲染不重新测量 |
| `fig_accuracy_666.png` | 各后端/预处理在 666 帧上的方向错误数与一致率对比 | `docs/regression.md`、`docs/task1.md` §1.1、`docs/metrics.md` |
| `fig_sg2002_error_analysis.png` | SG2002 BF16 666 帧误差分析：参考/预测首步 `L-R` 散点、临界/非临界错误率、`L-R` 偏差分布 | `data/sg2002_666_frames.csv`（由 SG2002 666 帧逐帧输出与 `reference_all.json` 生成） |
| `fig_quantization_ablation.png` | RK3588 Ubuntu 固定 PIL 输入下的量化消融（模型体积 vs 666 帧方向错误） | `docs/metrics.md` §4.1/§4.2、`docs/混合量化后续实验总结.md` |
| `data/sg2002_666_frames.csv` | SG2002 666 帧逐帧参考/候选首步 `L-R`、方向与错误标记 | 归档结果 `build/sg2002_regress_666/report.json`（构建产物不入库；CSV 入库供复现） |

## 生成方式

依赖主机 Python 的 `matplotlib`、`numpy`、`Pillow`（板端无需安装）：

```bash
python3 tools/make_paper_figures.py    # 生成 3 张 220-dpi PNG
python3 tools/make_perf_overview.py       # 生成性能总览三联图
python3 tools/make_demo_gif.py         # 从归档日志生成 GIF 回放
```

两张生成脚本只读取已入库的 CSV / 日志，不访问网络或开发板。

## 口径与边界（引用图时请保留）

- **GIF 是日志回放动画，不是实时录屏**：数值与文本从已归档串口日志解析生成，窗口标题和右上角均标注 `LOG REPLAY`；末尾的 SHA-256 一致性与“Linux == StarryOS 原始输出”来自实际文件比对。
- **不同环境不直接跨平台横比性能**：RK3588 图为 Ubuntu Linux 对照（板上 JPEG 解码，stb_image 或 libjpeg）；SG2002 图为主机 PIL 预处理输入（Buildroot Linux / StarryOS）。该图比较的是各自口径下的方向错误数，不是同硬件时延排名。
- **混合量化是实验候选**：`RKNN mixed INT8` 为 `backbone.6.1`/`backbone.7.1` INT8、其余 FP16 的候选模型，未替换正式 FP16 提交模型；`w8a8`/`auto-hybrid` 行为旧固定 `state=[0,0]` 校准产物。
- **`|L-R| < 5e-4` 只是分析口径**：不是官方容差或豁免线；SG2002 官方方向判据下如实为 **642/666（96.40%）**，其中 8 个错误帧不在临界带内。
- 图中标签使用英文以便跨平台渲染，正文/图注以中文说明为准。
