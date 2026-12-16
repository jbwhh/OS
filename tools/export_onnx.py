"""导出静态 ONNX（latent 固定为零）+ 数值校验。"""

import json
from pathlib import Path

import numpy as np
import onnx
import onnxruntime as ort
import torch

from common import (BUILD_DIR, GOLDEN, MODEL_PATH, frame_path, load_checkpoint,
                    load_stats, process_image, normalize_state,
                    denormalize_action)
from freeze_reference import infer

OUT = BUILD_DIR / "act.onnx"
REF = BUILD_DIR / "reference.json"


class ExportWrapper(torch.nn.Module):
    def __init__(self, model):
        super().__init__()
        self.model = model

    def forward(self, image, state):
        return self.model.forward(image, state, action_target=None,
                                  infer_cvae=False)["action"]


def main():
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
    ref = json.loads(REF.read_text())
    ref_by_frame = {r["frame"]: np.asarray(r["action_chunk"], dtype=np.float32)
                    for r in ref["frames"]}

    max_diff = 0.0
    for name in GOLDEN:
        image = process_image(frame_path(name))
        state = normalize_state([0.0] * config["state_dim"], stats)
        out = sess.run(["action"], {
            "image": image.numpy(), "state": state.numpy()})[0]
        # reference.json 存的是反归一化后的动作
        chunk = denormalize_action(torch.from_numpy(out[0]), stats).numpy()
        diff = float(np.max(np.abs(chunk - ref_by_frame[name])))
        max_diff = max(max_diff, diff)
        print(f"{name}: max_abs_diff={diff:.3e}")
        assert name in ref_by_frame, f"reference.json 缺少 {name}"
    # NOTE(test, CODE_REVIEW H1): assert 在 python -O 下被删除；且 diff 为 NaN 时
    # max() 保留旧值，均可导致误判 PASS。应改 if...raise 并显式检查 np.isfinite。
    assert max_diff < 1e-3, f"ONNX 与 PyTorch 差异过大: {max_diff}"
    print("ONNX VERIFY PASS")


if __name__ == "__main__":
    main()
