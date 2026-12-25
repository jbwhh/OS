"""SG2002 StarryOS 启动自检辅助脚本：解析 model_runner 输出的 .npz 并打印首步动作方向。

由 tools/licheerv/starry_init.c 在 StarryOS 内通过以下命令调用：
    /usr/bin/python3 /root/act/npz_first.py <out.npz> <stats.json>

正常输出格式（两行，与归档日志 tools/licheerv/README.md 中格式一致）：
    first_step_denorm left=-0.000684 right=0.007422
    DIRECTION left

约定：
  - 读取 model_runner 输出的动作张量（形状可能为 [1,8,3] 或 [1,8,3,1]），取第 0 个时间步；
  - 按 stats.json 的 action.q01 / q99 做 QUANTILES 反归一化：(a+1)/2*(q99-q01)+q01；
  - 方向判据与主机 tools/common.py 保持一致：left < right 为 left，left > right 为 right，
    |left-right| < 1e-6 为 straight；任何输入/数值异常均以非零退出码退出。
"""
import argparse
import json
import math
import sys

import numpy as np

DIRECTION_EPS = 1e-6


def load_first_step_norm(npz_path: str) -> np.ndarray:
    """从 model_runner 输出的 npz 中提取 [8,3] 动作块并返回首步 3 维归一化向量。"""
    with np.load(npz_path, allow_pickle=False) as data:
        keys = list(data.files)
        if not keys:
            raise ValueError(f"{npz_path}: npz 内没有数组")
        if "action" in keys:
            key = "action"
        elif len(keys) == 1:
            key = keys[0]
        else:
            act_keys = sorted(k for k in keys if k.startswith("action"))
            if not act_keys:
                raise ValueError(f"{npz_path}: 多个数组且无法识别 action 键: {keys}")
            key = act_keys[0]
        arr = np.asarray(data[key], dtype=np.float64)

    chunk = np.squeeze(arr)
    if chunk.ndim != 2 or chunk.shape[1] != 3 or chunk.shape[0] < 1:
        raise ValueError(f"{npz_path}: 期望动作块形状 [1,8,3] 或 [8,3]，实际为 {arr.shape}（squeeze 后 {chunk.shape}）")
    first = chunk[0]
    if not np.all(np.isfinite(first)):
        raise ValueError(f"{npz_path}: 首步动作含 NaN/Inf: {first.tolist()}")
    return first


def load_action_stats(stats_path: str):
    with open(stats_path, "r", encoding="utf-8") as f:
        raw = json.load(f)
    raw_q01 = raw["action"]["q01"]
    raw_q99 = raw["action"]["q99"]
    # 先校验长度再取值：若先 [:3] 切片再查 shape，超长数组会被静默截断，
    # “必须恰好 3 维”的检查对 4 维以上数组永远不会触发。
    if not (isinstance(raw_q01, list) and len(raw_q01) == 3
            and isinstance(raw_q99, list) and len(raw_q99) == 3):
        raise ValueError(f"{stats_path}: action.q01/q99 必须是长度 3 的数组")
    q01 = np.asarray(raw_q01, dtype=np.float64)
    q99 = np.asarray(raw_q99, dtype=np.float64)
    if not (np.all(np.isfinite(q01)) and np.all(np.isfinite(q99))):
        raise ValueError(f"{stats_path}: action.q01/q99 必须是长度 3 的有限数值数组")
    return q01, q99


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description="解析 SG2002 model_runner 输出并打印首步反归一化方向")
    ap.add_argument("npz", help="model_runner --output 生成的 .npz 路径")
    ap.add_argument("stats", help="官方 stats.json 路径")
    args = ap.parse_args(argv)

    try:
        first_norm = load_first_step_norm(args.npz)
        q01, q99 = load_action_stats(args.stats)
        d = np.where(q99 - q01 == 0, 1e-8, q99 - q01)
        denorm = (first_norm + 1.0) / 2.0 * d + q01
        l, r = float(denorm[0]), float(denorm[1])
        if not (math.isfinite(l) and math.isfinite(r)):
            raise ValueError("反归一化结果非有限数值")
        if abs(l - r) < DIRECTION_EPS:
            direction = "straight"
        elif l < r:
            direction = "left"
        else:
            direction = "right"
    except Exception as exc:  # 向串口输出简洁错误并返回非零退出码
        print(f"npz_first: ERROR: {exc}", file=sys.stderr)
        return 1

    print(f"first_step_denorm left={l:.6f} right={r:.6f}")
    print(f"DIRECTION {direction}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
