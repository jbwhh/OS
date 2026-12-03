"""冻结 PyTorch 确定性参考输出 -> build/reference.json。

latent 固定为零（infer_cvae=False），保证可复现、可导出静态 ONNX。
"""

import argparse
import json
from pathlib import Path

import torch

from common import (BUILD_DIR, GOLDEN, MODEL_PATH, direction_of, frame_path,
                    load_checkpoint, load_stats, process_image, normalize_state,
                    denormalize_action)

OUT = BUILD_DIR / "reference.json"


def infer(model, config, stats, img_path):
    image = process_image(img_path)
    state = normalize_state([0.0] * config["state_dim"], stats)
    with torch.no_grad():
        output = model.forward(image, state, action_target=None, infer_cvae=False)
    chunk = denormalize_action(output["action"][0], stats).cpu()
    return chunk, chunk[0].tolist()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--frames", nargs="*", help="指定帧文件；默认两个黄金帧")
    ap.add_argument("--all", action="store_true", help="处理数据集全部帧")
    args = ap.parse_args()

    model, config = load_checkpoint(MODEL_PATH)
    stats = load_stats()
    print(f"torch={torch.__version__} state_dim={config['state_dim']} "
          f"action_dim={config['action_dim']} chunk={config['action_chunk_size']}")

    if args.all:
        frames = sorted(p.name for p in frame_path("").parent.glob("*.jpg"))
    elif args.frames:
        frames = args.frames
    else:
        frames = list(GOLDEN)

    records = []
    ok = True
    for name in frames:
        path = frame_path(name)
        if not path.exists():
            raise SystemExit(f"缺少帧: {path}")
        chunk, first = infer(model, config, stats, path)
        got = direction_of(first)
        expected = GOLDEN.get(name)
        mark = "" if expected is None else ("OK" if got == expected else "MISMATCH")
        if expected is not None and got != expected:
            ok = False
        print(f"{name}: left={first[0]:+.6f} right={first[1]:+.6f} "
              f"dir={got} expected={expected or '-'} {mark}")
        records.append({
            "frame": name,
            "first_step": first,
            "action_chunk": chunk.tolist(),
            "direction": got,
            "expected": expected,
        })

    BUILD_DIR.mkdir(parents=True, exist_ok=True)
    OUT.write_text(json.dumps({
        "torch": torch.__version__,
        "checkpoint": str(MODEL_PATH),
        "infer_cvae": False,
        "stats": stats,
        "frames": records,
    }, indent=2))
    print(f"written {OUT}")
    if not ok:
        raise SystemExit("黄金向量不一致")
    print("GOLDEN PASS")


if __name__ == "__main__":
    main()
