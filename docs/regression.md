# 全量回归（666 帧）

判据：板端 `act_infer` 输出的 `direction` 与 PyTorch 参考（`tools/freeze_reference.py --all`）一致。
两条命令都读 JPEG 原图，预处理全部在板上完成。

## 结论

| 后端 | 总帧 | 一致 | 一致率 | **非临界帧一致率** | 临界帧一致率 | 平均推理 | 内存（稳态/峰值） |
|---|---|---|---|---|---|---|---|
| ORT CPU | 666 | 658 | 98.80% | **100.00%** | 81.40% | 411.6 ms | 294 / 294 MB |
| RKNN NPU fp16 | 666 | 658 | 98.80% | **100.00%** | 81.40% | 20.9 ms | 110 / 207 MB |

两个后端的 **8 个误判帧完全相同**，说明差异来自预处理（JPEG 解码器的 ±1~2 LSB），而非 RKNN 量化。

## 「临界帧」的定义

官方 666 帧里，PyTorch 参考的第一步左右轮速差 `|left-right| < 5e-4` 的帧共 **43** 帧（6.5%），
本质上接近直行。在这类帧上，预处理里 ±1 个 uint8 LSB 的差异就足以翻转符号。

| 指标 | 值 |
|---|---|
| 临界帧总数 | 43 / 666 |
| 临界帧误判 | 8 |
| **非临界帧误判** | **0** |

临界帧的参考值本身只有 2.6e-05 ~ 1.6e-04，方向判定的物理意义是「几乎直行」，
翻转对控制的影响可忽略。详见 `docs/preprocess.md` 的分析。

## 误判帧明细

| 帧 | 参考 L−R | 板端 L−R | 参考方向 | 板端方向 |
|---|---|---|---|---|
| `frame_000008` | +4.78e-05 | -3.86e-05 | right | left |
| `frame_000009` | +4.78e-05 | -3.86e-05 | right | left |
| `frame_000010` | +4.78e-05 | -3.86e-05 | right | left |
| `frame_000011` | +4.78e-05 | -3.86e-05 | right | left |
| `frame_000219` | +1.56e-04 | -3.37e-05 | right | left |
| `frame_000220` | +1.56e-04 | -3.37e-05 | right | left |
| `frame_000221` | +1.56e-04 | -3.37e-05 | right | left |
| `frame_000379` | +2.64e-05 | -5.28e-05 | right | left |

原始 JSON：`apps/act_infer/assets/regress_ort.json`、`apps/act_infer/assets/regress_rknn_fp16.json`。

复现：
```bash
python tools/regress.py --binary ./build/act_infer --backend rknn \
  --model apps/act_infer/models/act_fp16.rknn --core 3 --jobs 2
```

全量门禁（CI 使用）加 `--require-full`：参考必须精确为 `frame_000000.jpg`..`frame_000665.jpg`，
且禁止与 `--limit` 同时使用；`scripts/ci.sh` 每次使用独立报告路径，调用
`tools/validate_regress_report.py` 校验总数/错误数/逐帧列表与退出码一致性，并按
`apps/act_infer/assets/regress_rknn_fp16.json` 的已知临界帧基线判定新增 mismatch。
