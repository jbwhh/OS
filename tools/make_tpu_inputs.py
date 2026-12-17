"""生成 TPU-MLIR / cviruntime model_runner 用的 npz 测试输入。

与官方 infer.ipynb 的预处理一致：
    Resize(224,224, BILINEAR) -> ToTensor -> ImageNet Normalize
状态按 stats.json 的 q01/q99 归一到 [-1, 1]。

用法:
    python3 tools/make_tpu_inputs.py apps/act_infer/assets/frame_000000.jpg apps/act_infer/assets/frame_000227.jpg
    # -> build/tpu/act_test_frame_000000.npz, build/tpu/act_test_frame_000227.npz

npz 内两个数组的名字必须与 ONNX 输入名一致（image / state），
model_runner 按名字取输入。
"""

import argparse
import json
from pathlib import Path

import numpy as np
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
MEAN = np.array([0.485, 0.456, 0.406], dtype=np.float32)
STD = np.array([0.229, 0.224, 0.225], dtype=np.float32)


def preprocess_image(path: Path, size: int = 224) -> np.ndarray:
    """JPEG -> [1,3,H,W] float32（NCHW，已归一化）。"""
    im = Image.open(path).convert("RGB").resize((size, size), Image.BILINEAR)
    x = np.asarray(im, dtype=np.float32) / 255.0
    x = (x - MEAN) / STD
    return np.transpose(x, (2, 0, 1))[None]


def normalize_state(state, stats) -> np.ndarray:
    s = stats["observation.state"]
    q01 = np.asarray(s["q01"], dtype=np.float32)
    q99 = np.asarray(s["q99"], dtype=np.float32)
    x = np.asarray(state, dtype=np.float32)
    # 状态维度必须与 stats 一致，拒绝单值广播（M10）
    if x.shape != q01.shape:
        raise ValueError(f"state 维度 {x.shape} 与 stats {q01.shape} 不一致")
    # 零宽保护：常量维分母用 1e-8，避免除零产生 NaN/Inf（M10）
    d = q99 - q01
    d = np.where(d == 0, np.float32(1e-8), d)
    out = (2 * (x - q01) / d - 1)[None]
    if not np.all(np.isfinite(out)):
        raise ValueError("归一化状态含 NaN/Inf")
    return out


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("frames", nargs="+", help="JPEG paths")
    ap.add_argument("--stats", default=str(ROOT / "apps/act_infer/assets/stats.json"))
    ap.add_argument("--out-dir", default=str(ROOT / "build/tpu"))
    ap.add_argument("--state", default="0,0", help="原始状态 l,r（默认 0,0，与黄金门禁一致）")
    args = ap.parse_args()

    stats = json.loads(Path(args.stats).read_text())
    state = [float(v) for v in args.state.split(",")]
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    for frame in args.frames:
        p = Path(frame)
        tag = p.stem  # 用完整 stem，避免不同前缀的同名帧互相覆盖（L3）
        img = preprocess_image(p)
        st = normalize_state(state, stats)
        # 使用完整 stem（含输入前缀），避免不同前缀同名帧互相覆盖
        out = out_dir / f"act_test_{tag}.npz"
        np.savez(out, image=img, state=st)
        print(f"{out}  image={img.shape} state={st.tolist()}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
