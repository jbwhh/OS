"""导出静态 ONNX（latent 固定为零）+ 数值校验。

默认读取全量参考 apps/act_infer/assets/reference_all.json（含黄金帧）；
如需仅含黄金帧的 build/reference.json，可显式传 --reference。
"""

import argparse
from pathlib import Path

import numpy as np
import onnx
import onnxruntime as ort
import torch

from common import (BUILD_DIR, GOLDEN, MODEL_PATH, frame_path, load_checkpoint,
                    load_reference, load_stats, process_image, normalize_state,
                    denormalize_action, resolve_frames_dir)

OUT = BUILD_DIR / "act.onnx"


class ExportWrapper(torch.nn.Module):
    def __init__(self, model):
        super().__init__()
        self.model = model

    def forward(self, image, state):
        return self.model.forward(image, state, action_target=None,
                                  infer_cvae=False)["action"]


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--frames-dir", default="",
                    help="帧 JPEG 目录；留空自动选官方数据集目录或 apps/act_infer/assets")
    ap.add_argument("--reference", default="",
                    help="参考 JSON；默认 apps/act_infer/assets/reference_all.json")
    args = ap.parse_args(argv)

    frames_dir = resolve_frames_dir(args.frames_dir)
    _, ref_by_frame = load_reference(args.reference, required_frames=list(GOLDEN))
    model, config = load_checkpoint(MODEL_PATH)
    stats = load_stats()
    wrapper = ExportWrapper(model).eval()

    dummy_image = torch.zeros(1, 1, 3, 224, 224)
    dummy_state = torch.zeros(1, config["state_dim"])

    BUILD_DIR.mkdir(parents=True, exist_ok=True)
    torch.onnx.export(
        wrapper, (dummy_image, dummy_state), str(OUT),
        input_names=["image", "state"], output_names=["action"],
        opset_version=17, do_constant_folding=True, dynamo=False,
    )
    print(f"exported {OUT} ({OUT.stat().st_size} bytes)")

    m = onnx.load(str(OUT))
    onnx.checker.check_model(m)
    print(f"onnx.checker OK ir={m.ir_version} opset={m.opset_import[0].version}")
    print("inputs :", [(i.name, [d.dim_value for d in i.type.tensor_type.shape.dim]) for i in m.graph.input])
    print("outputs:", [(o.name, [d.dim_value for d in o.type.tensor_type.shape.dim]) for o in m.graph.output])

    sess = ort.InferenceSession(str(OUT), providers=["CPUExecutionProvider"])

    max_diff = 0.0
    for name in GOLDEN:
        if name not in ref_by_frame:
            raise RuntimeError(f"参考文件缺少 {name}")
        ref_chunk = np.asarray(ref_by_frame[name]["action_chunk"], dtype=np.float32)
        image = process_image(frame_path(name, frames_dir))
        state = normalize_state([0.0] * config["state_dim"], stats)
        out = sess.run(["action"], {
            "image": image.numpy(), "state": state.numpy()})[0]
        # 参考文件存的是反归一化后的动作
        chunk = denormalize_action(torch.from_numpy(out[0]), stats).numpy()
        # 显式拒绝 NaN/Inf：否则 np.max/max 会静默保留旧值而误判 PASS
        if not np.all(np.isfinite(chunk)):
            raise RuntimeError(f"{name}: 模型输出含 NaN/Inf，数值无效")
        diff = float(np.max(np.abs(chunk - ref_chunk)))
        if not np.isfinite(diff):
            raise RuntimeError(f"{name}: 输出与参考的差异为 NaN/Inf")
        max_diff = max(max_diff, diff)
        print(f"{name}: max_abs_diff={diff:.3e}")
    # 永久生效的阈值检查（替代 assert，python -O 不会删除）
    if not (max_diff < 1e-3):
        raise RuntimeError(f"ONNX 与 PyTorch 差异过大: {max_diff}")
    print("ONNX VERIFY PASS")


if __name__ == "__main__":
    main()
