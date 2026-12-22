"""生成 RKNN 校准集：从数据集抽 N 帧，预处理成 ONNX 输入形状的 npy。

rknn-toolkit2 多输入模型的 dataset.txt 格式是「每行一个样本，各输入路径用空格分隔」：
    sample_000_image.npy sample_000_state.npy
每个 npy 直接对应一个 ONNX 输入，不能用 np.object 数组打包
（RKNN 内部用 allow_pickle=False 读取）。

校准状态来源：默认从数据集 parquet 的 `observation.state` 列按帧文件名精确匹配
（官方数据集 parquet 的 `observation.image` 字段记录形如
`videos/observation.images.fpv/chunk-000/frame_000123.jpg` 的相对路径字符串）。
如需复现早期固定零状态校准的历史实验，显式加 `--constant-zero-state`。
"""
import argparse
import math
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import (  # noqa: E402
    DATASET_DIR,
    frame_path,
    load_stats,
    normalize_state,
    process_image,
    resolve_frames_dir,
)


def _frame_basename(image_field) -> str:
    """从 parquet 的 observation.image 字段提取帧文件名。"""
    if isinstance(image_field, str) and image_field.strip():
        return Path(image_field).name
    if isinstance(image_field, dict) and isinstance(image_field.get("path"), str):
        return Path(image_field["path"]).name
    raise ValueError(f"无法从 observation.image 解析帧文件路径: {type(image_field).__name__} {image_field!r:.80}")


def load_state_by_frame(data_dir: Path) -> dict:
    """读取 data_dir 下所有 parquet，返回 {帧文件名: [s0, s1]} 映射。

    按文件名关联而非按 parquet 行序硬套序号，避免不同分片顺序或缺帧导致状态错配。
    """
    parquets = sorted(Path(data_dir).rglob("*.parquet"))
    if not parquets:
        raise SystemExit(
            f"未在 {data_dir} 找到 *.parquet 校准状态文件。\n"
            "请先执行 bash scripts/fetch_assets.sh 拉取官方数据，或用 --data-dir 指定数据目录；\n"
            "若仅需复现早期固定零状态的历史实验，可显式加 --constant-zero-state。"
        )
    try:
        import pyarrow.parquet as pq
    except ImportError as exc:
        raise SystemExit(f"读取 parquet 需要 pyarrow，请先安装：python3 -m pip install pyarrow ({exc})")

    state_map = {}
    for pf in parquets:
        table = pq.read_table(pf, columns=["observation.image", "observation.state"])
        for row in table.to_pylist():
            name = _frame_basename(row["observation.image"])
            st = row["observation.state"]
            if not isinstance(st, (list, tuple)) or len(st) != 2 or not all(
                isinstance(v, (int, float)) and math.isfinite(float(v)) for v in st
            ):
                raise SystemExit(f"{pf} 中 {name} 的 observation.state 非法: {st!r}")
            pair = [float(st[0]), float(st[1])]
            if name in state_map and state_map[name] != pair:
                raise SystemExit(f"parquet 中帧 {name} 对应多个不同 observation.state")
            state_map[name] = pair
    return state_map


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description="生成 RKNN 多输入校准集（image + state）")
    ap.add_argument("--out", default="build/rknn/calib")
    ap.add_argument("--count", type=int, default=128)
    ap.add_argument("--stride", type=int, default=5)
    ap.add_argument("--data-dir", default=str(DATASET_DIR / "data"),
                    help="parquet 所在目录（默认 official_assets/dataset/data）")
    ap.add_argument("--constant-zero-state", action="store_true",
                    help="调试用：全部样本强制使用 state=[0,0]（仅用于复现旧实验，不建议用于正式量化）")
    args = ap.parse_args(argv)
    if args.count <= 0:
        ap.error("--count 必须 > 0")
    if args.stride <= 0:
        ap.error("--stride 必须 > 0")

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    for old in out.glob("sample_*.npy"):
        old.unlink()

    stats = load_stats()
    frames_dir = resolve_frames_dir()
    names = sorted(p.name for p in frames_dir.glob("frame_*.jpg"))
    if not names:
        raise SystemExit(f"数据目录没有 frame_*.jpg: {frames_dir}")
    picked = names[:: args.stride][: args.count]
    # 拒绝空抽样，避免生成空校准集被当作有效输入（M5）
    if not picked:
        raise SystemExit(f"抽样结果为空（count={args.count} stride={args.stride}）")

    state_map = {} if args.constant_zero_state else load_state_by_frame(Path(args.data_dir))
    raw_states = []
    lines = []
    for i, name in enumerate(picked):
        if args.constant_zero_state:
            raw_state = [0.0, 0.0]
        else:
            if name not in state_map:
                raise SystemExit(
                    f"校准帧 {name} 在 {args.data_dir} 的 parquet 中找不到对应 observation.state，"
                    "拒绝用错配或默认零状态静默代替"
                )
            raw_state = state_map[name]
        raw_states.append(raw_state)
        image = process_image(frame_path(name, frames_dir)).squeeze(1).numpy().astype(np.float32)  # [1,3,224,224]
        state = normalize_state(raw_state, stats).numpy().astype(np.float32).reshape(1, 2)
        img_path = out / f"sample_{i:03d}_image.npy"
        st_path = out / f"sample_{i:03d}_state.npy"
        np.save(img_path, image)
        np.save(st_path, state)
        lines.append(f"{img_path.resolve()} {st_path.resolve()}")

    txt = out / "dataset.txt"
    txt.write_text("\n".join(lines) + "\n")
    arr = np.asarray(raw_states, dtype=np.float32)
    src_desc = "constant [0,0] (legacy debug)" if args.constant_zero_state else "parquet observation.state (matched by filename)"
    print(f"wrote {len(lines)} calib samples -> {txt}")
    print(f"state source: {src_desc}; raw state min={arr.min(axis=0).tolist()}, max={arr.max(axis=0).tolist()}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
