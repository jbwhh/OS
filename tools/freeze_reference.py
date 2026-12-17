"""冻结 PyTorch 确定性参考输出。

默认（未传 --all）生成黄金帧参考 -> build/reference.json；
--all 生成全量 666 帧参考 -> apps/act_infer/assets/reference_all.json（回归/导出器默认读取）。
latent 固定为零（infer_cvae=False），保证可复现、可导出静态 ONNX。
"""

import argparse
import json
import os
from pathlib import Path

import torch

from common import (BUILD_DIR, DEFAULT_REFERENCE_ALL, EXPECTED_FRAME_NAMES,
                    GOLDEN, MODEL_PATH, direction_of, frame_path,
                    load_checkpoint, load_stats, process_image, normalize_state,
                    denormalize_action, resolve_frames_dir,
                    validate_action_chunk, validate_first_step,
                    validate_reference_document)

OUT = BUILD_DIR / "reference.json"


def infer(model, config, stats, img_path):
    image = process_image(img_path)
    state = normalize_state([0.0] * config["state_dim"], stats)
    with torch.no_grad():
        output = model.forward(image, state, action_target=None, infer_cvae=False)
    chunk = denormalize_action(output["action"][0], stats).cpu()
    return chunk, chunk[0].tolist()


def _list_frames(frames_dir: Path):
    return sorted(p.name for p in frames_dir.glob("*.jpg"))


def _check_full_frames(frames):
    expected = set(EXPECTED_FRAME_NAMES)
    actual = set(frames)
    missing = sorted(expected - actual)
    extra = sorted(actual - expected)
    if missing or extra:
        parts = []
        if missing:
            parts.append(f"缺少 {len(missing)} 帧（例如 {missing[0]}）")
        if extra:
            parts.append(f"多出 {len(extra)} 帧（例如 {extra[0]}）")
        raise SystemExit(
            "--all：全量参考必须精确包含 frame_000000.jpg..frame_000665.jpg，"
            + "，".join(parts))


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--frames", nargs="*", help="指定帧文件；默认两个黄金帧")
    ap.add_argument("--all", action="store_true", help="处理数据集全部帧（必须精确 666 帧）")
    ap.add_argument("--frames-dir", default="",
                    help="帧 JPEG 目录；留空自动选官方数据集目录或 apps/act_infer/assets")
    ap.add_argument("--out", default="",
                    help="输出路径；--all 默认 apps/act_infer/assets/reference_all.json，"
                         "否则 build/reference.json")
    args = ap.parse_args(argv)

    frames_dir = resolve_frames_dir(args.frames_dir)
    model, config = load_checkpoint(MODEL_PATH)
    stats = load_stats()
    print(f"torch={torch.__version__} state_dim={config['state_dim']} "
          f"action_dim={config['action_dim']} chunk={config['action_chunk_size']}")

    if args.all:
        frames = _list_frames(frames_dir)
        # 拒绝空目录与不完整数据集：必须精确 0..665 全集
        if not frames:
            raise SystemExit(f"--all：帧目录 {frames_dir} 没有任何 .jpg 帧，拒绝生成空参考")
        _check_full_frames(frames)
    elif args.frames:
        frames = args.frames
    else:
        frames = list(GOLDEN)

    records = []
    ok = True
    for name in frames:
        path = frame_path(name, frames_dir)
        if not path.exists():
            raise SystemExit(f"缺少帧: {path}")
        chunk, first = infer(model, config, stats, path)
        chunk_list = chunk.tolist() if hasattr(chunk, "tolist") else chunk
        # 写前逐字段校验：first_step 3 个有限数，action_chunk 必须为 [8,3] 有限数
        validate_first_step(first, f"{name}.first_step")
        validate_action_chunk(chunk_list, frame=name)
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
            "action_chunk": chunk_list,
            "direction": got,
            "expected": expected,
        })

    if not records:
        raise SystemExit("未生成任何参考记录")
    # 写前统一校验：非空、帧名唯一、形状与全部数值有限；--all 精确 666 帧集合
    validate_reference_document({"frames": records}, require_full=args.all)
    # 黄金不一致必须在替换旧参考前失败，保证失败不会把旧参考覆盖为坏结果
    if not ok:
        raise SystemExit("黄金向量不一致")

    if args.out:
        out_path = Path(args.out)
    elif args.all:
        out_path = DEFAULT_REFERENCE_ALL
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
    try:
        tmp.write_text(json.dumps(payload, indent=2, allow_nan=False))
        os.replace(tmp, out_path)
    except Exception:
        if tmp.exists():
            tmp.unlink()
        raise
    print(f"written {out_path}")
    print("GOLDEN PASS")


if __name__ == "__main__":
    main()
