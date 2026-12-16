"""冻结 PyTorch 确定性参考输出 -> build/reference.json。

latent 固定为零（infer_cvae=False），保证可复现、可导出静态 ONNX。
"""

import argparse
import json
import math
import os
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
    ap.add_argument("--out", default="",
                    help="输出路径；--all 默认 assets/reference_all.json，否则 build/reference.json")
    args = ap.parse_args()

    model, config = load_checkpoint(MODEL_PATH)
    stats = load_stats()
    print(f"torch={torch.__version__} state_dim={config['state_dim']} "
          f"action_dim={config['action_dim']} chunk={config['action_chunk_size']}")

    if args.all:
        frames = sorted(p.name for p in frame_path("").parent.glob("*.jpg"))
        # 拒绝空目录与不完整数据集：空集/缺黄金帧会在后续被误判为 GOLDEN PASS
        if not frames:
            raise SystemExit("--all：数据目录没有任何 .jpg 帧，拒绝生成空参考")
        missing_golden = [g for g in GOLDEN if g not in frames]
        if missing_golden:
            raise SystemExit(f"--all：缺少必需黄金帧 {missing_golden}")
        if len(frames) != 666:
            print(f"警告：--all 帧数为 {len(frames)}，非预期 666，参考可能不是全集")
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

    # 写前校验：非空、帧名唯一、全部数值有限，避免空/损坏参考被当作有效基线
    if not records:
        raise SystemExit("未生成任何参考记录")
    names = [r["frame"] for r in records]
    if len(set(names)) != len(names):
        raise SystemExit("参考记录存在重复帧名")
    for r in records:
        if not all(math.isfinite(v) for v in r["first_step"]):
            raise SystemExit(f"{r['frame']}: first_step 含 NaN/Inf")
        if not all(math.isfinite(v) for v in r["action_chunk"]):
            raise SystemExit(f"{r['frame']}: action_chunk 含 NaN/Inf")

    # 统一参考路径（M3）：--all 默认写回归读取的 assets/reference_all.json，
    # 黄金帧参考写 build/reference.json（export_onnx 用），避免重新生成后回归误用旧基线。
    if args.out:
        out_path = Path(args.out)
    elif args.all:
        out_path = BUILD_DIR.parent / "apps/act_infer/assets/reference_all.json"
    else:
        out_path = OUT
    out_path.parent.mkdir(parents=True, exist_ok=True)
    # 原子写：先写临时文件再替换，allow_nan=False 兜底拒绝非有限值
    payload = {
        "torch": torch.__version__,
        "checkpoint": str(MODEL_PATH),
        "infer_cvae": False,
        "stats": stats,
        "frames": records,
    }
    tmp = out_path.with_suffix(".json.part")
    tmp.write_text(json.dumps(payload, indent=2, allow_nan=False))
    os.replace(tmp, out_path)
    print(f"written {out_path}")
    if not ok:
        raise SystemExit("黄金向量不一致")
    print("GOLDEN PASS")


if __name__ == "__main__":
    main()
