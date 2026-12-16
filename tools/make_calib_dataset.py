"""生成 RKNN 校准集：从数据集抽 N 帧，预处理成 ONNX 输入形状的 npy。

rknn-toolkit2 多输入模型的 dataset.txt 格式是「每行一个样本，各输入路径用空格分隔」：
    sample_000_image.npy sample_000_state.npy
每个 npy 直接对应一个 ONNX 输入，不能用 np.object 数组打包
（RKNN 内部用 allow_pickle=False 读取）。
"""
import argparse
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import DATASET_DIR, frame_path, load_stats, normalize_state, process_image  # noqa: E402


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="build/rknn/calib")
    ap.add_argument("--count", type=int, default=128)
    ap.add_argument("--stride", type=int, default=5)
    args = ap.parse_args()
    if args.count <= 0:
        ap.error("--count 必须 > 0")
    if args.stride <= 0:
        ap.error("--stride 必须 > 0")

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    for old in out.glob("sample_*.npy"):
        old.unlink()

    stats = load_stats()
    state = normalize_state([0.0, 0.0], stats).numpy().astype(np.float32).reshape(1, 2)

    frames_dir = DATASET_DIR / "videos/observation.images.fpv/chunk-000"
    names = sorted(p.name for p in frames_dir.glob("frame_*.jpg"))
    if not names:
        raise SystemExit(f"数据目录没有 frame_*.jpg: {frames_dir}")
    picked = names[:: args.stride][: args.count]
    # 拒绝空抽样，避免生成空校准集被当作有效输入（M5）
    if not picked:
        raise SystemExit(f"抽样结果为空（count={args.count} stride={args.stride}）")
    lines = []
    for i, name in enumerate(picked):
        image = process_image(frame_path(name)).squeeze(1).numpy().astype(np.float32)  # [1,3,224,224]
        img_path = out / f"sample_{i:03d}_image.npy"
        st_path = out / f"sample_{i:03d}_state.npy"
        np.save(img_path, image)
        np.save(st_path, state)
        lines.append(f"{img_path.resolve()} {st_path.resolve()}")

    txt = out / "dataset.txt"
    txt.write_text("\n".join(lines) + "\n")
    print(f"wrote {len(lines)} calib samples -> {txt}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
