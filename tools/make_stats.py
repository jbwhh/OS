"""从数据集 parquet 计算归一化统计量，替代缺失的 meta/stats.json。

官方数据集只提供 video/parquet，stats.json 在镜像上取不到时用本脚本重建。
q01/q99 的计算方式与 LeRobot 一致：对全部帧逐维取 1%/99% 分位数。
"""

import json
from pathlib import Path

import numpy as np
import pyarrow.parquet as pq

ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = ROOT / "official_assets" / "dataset" / "data" / "chunk-000"
OUT = ROOT / "build" / "stats_computed.json"


def column_array(files, column):
    chunks = []
    for f in files:
        table = pq.read_table(f, columns=[column])
        col = table.column(column).to_pylist()
        chunks.extend(col)
    arr = np.asarray(chunks, dtype=np.float32)
    # 校验二维、非零行、数值有限，避免异常形状/NaN 静默进入统计量（M6）
    if arr.ndim != 2 or arr.shape[0] == 0:
        raise SystemExit(f"{column}: 期望非空二维数组，实际 shape={arr.shape}")
    if not np.all(np.isfinite(arr)):
        raise SystemExit(f"{column}: 含 NaN/Inf，拒绝生成统计量")
    return arr


def main():
    files = sorted(DATA_DIR.glob("*.parquet"))
    if not files:
        raise SystemExit(f"没有找到 parquet: {DATA_DIR}")

    state = column_array(files, "observation.state")
    action = column_array(files, "action")
    if state.shape[0] != action.shape[0]:
        raise SystemExit(f"state 与 action 行数不一致: {state.shape[0]} vs {action.shape[0]}")
    print(f"frames={state.shape[0]} state_dim={state.shape[1]} action_dim={action.shape[1]}")

    def stats(x):
        q01, q99 = np.quantile(x, [0.01, 0.99], axis=0)
        return {
            "mean": x.mean(axis=0).tolist(),
            "std": x.std(axis=0).tolist(),
            "min": x.min(axis=0).tolist(),
            "max": x.max(axis=0).tolist(),
            "q01": q01.tolist(),
            "q99": q99.tolist(),
        }

    result = {
        "observation.state": stats(state),
        "action": stats(action),
        "_source": f"computed from {len(files)} parquet files",
        "_frames": int(state.shape[0]),
    }
    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(json.dumps(result, indent=2, allow_nan=False))
    print(f"written {OUT}")
    print("state q01/q99:", result["observation.state"]["q01"], result["observation.state"]["q99"])
    print("action q01/q99:", result["action"]["q01"], result["action"]["q99"])


if __name__ == "__main__":
    main()
