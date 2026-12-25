#!/usr/bin/env python3
"""生成 SG2002 cviruntime 666 帧批量回归用的原始输入流。

每帧记录固定为：
    image: 3*224*224 float32 (NCHW, 已按 ImageNet 归一化) = 602112 B
    state: 2 float32 (按 stats.json 归一化) = 8 B
共 602120 B/帧，666 帧按 reference_all.json 顺序写入一个文件，避免板端一次加载
全部输入或逐个读取 npz。

用法（主机，安装 numpy + Pillow）:
    python3 tools/licheerv/make_raw_inputs_666.py \
        --out build/tpu/sg2002_inputs666.bin
"""

import argparse
import hashlib
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "tools"))

from make_tpu_inputs import normalize_state, preprocess_image  # noqa: E402

FRAME_SUBDIR = (Path("official_assets") / "dataset" / "videos" /
                "observation.images.fpv" / "chunk-000")
_CANDIDATES = [ROOT / FRAME_SUBDIR, ROOT.parent / FRAME_SUBDIR]
DEFAULT_FRAMES_DIR = next((p for p in _CANDIDATES if p.is_dir()), _CANDIDATES[0])
DEFAULT_REFERENCE = ROOT / "apps/act_infer/assets/reference_all.json"
DEFAULT_STATS = ROOT / "apps/act_infer/assets/stats.json"


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=str(ROOT / "build/tpu/sg2002_inputs666.bin"))
    ap.add_argument("--frames-dir", default=str(DEFAULT_FRAMES_DIR))
    ap.add_argument("--reference", default=str(DEFAULT_REFERENCE))
    ap.add_argument("--stats", default=str(DEFAULT_STATS))
    ap.add_argument("--state", default="0,0")
    args = ap.parse_args()

    frames_dir = Path(args.frames_dir)
    ref = json.loads(Path(args.reference).read_text(encoding="utf-8"))
    stats = json.loads(Path(args.stats).read_text(encoding="utf-8"))
    names = [f["frame"] for f in ref["frames"]]
    if len(names) != 666 or len(set(names)) != 666:
        raise SystemExit(f"reference_all.json 必须精确包含 666 个唯一帧，实际 {len(names)}")
    state = normalize_state([float(v) for v in args.state.split(",")], stats)
    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    digest = hashlib.sha256()
    with out_path.open("wb") as f:
        for name in names:
            img = np.ascontiguousarray(preprocess_image(frames_dir / name), dtype=np.float32)
            if img.shape != (1, 3, 224, 224) or state.shape != (1, 2):
                raise SystemExit(f"预处理形状异常: image={img.shape} state={state.shape}")
            for blob in (img.tobytes(), state.tobytes()):
                f.write(blob)
                digest.update(blob)
    print(f"wrote {out_path} frames={len(names)} bytes={out_path.stat().st_size} "
          f"sha256={digest.hexdigest()}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
