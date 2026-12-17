"""导出 RKNN 友好的 4D ONNX：image [1,3,224,224] + state [1,2]。

任务三用的 5D 版本（[1,1,3,224,224]）是为对齐官方 notebook 的 [B,num_cam, C,H,W]；
RKNN 工具链与 rknn_api 的 NCHW 输入更倾向 4D，且省一层 reshape。
数值上与 5D 版本等价（squeeze/unsqueeze 各一次）。

默认读取全量参考 apps/act_infer/assets/reference_all.json（含黄金帧）；
如需仅含黄金帧的 build/reference.json，可显式传 --reference。
"""
import argparse

import numpy as np
import onnx
import onnxruntime as ort
import torch

from common import (BUILD_DIR, GOLDEN, MODEL_PATH, frame_path, load_checkpoint,
                    load_reference, load_stats, process_image, normalize_state,
                    denormalize_action, resolve_frames_dir)

OUT = BUILD_DIR / "act_4d.onnx"


class ExportWrapper4D(torch.nn.Module):
    def __init__(self, model):
        super().__init__()
        self.model = model

    def forward(self, image, state):
        return self.model.forward(image.unsqueeze(1), state, action_target=None,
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
    wrapper = ExportWrapper4D(model).eval()

    dummy_image = torch.zeros(1, 3, 224, 224)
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
    print("inputs :", [(i.name, [d.dim_value for d in i.type.tensor_type.shape.dim]) for i in m.graph.input])
    print("outputs:", [(o.name, [d.dim_value for d in o.type.tensor_type.shape.dim]) for o in m.graph.output])

    sess = ort.InferenceSession(str(OUT), providers=["CPUExecutionProvider"])
    max_diff = 0.0
    for name in GOLDEN:
        if name not in ref_by_frame:
            raise RuntimeError(f"参考文件缺少 {name}")
        ref_chunk = np.asarray(ref_by_frame[name]["action_chunk"], dtype=np.float32)
        image = process_image(frame_path(name, frames_dir)).squeeze(1)  # [1,3,224,224]
        state = normalize_state([0.0] * config["state_dim"], stats)
        out = sess.run(["action"], {"image": image.numpy(), "state": state.numpy()})[0]
        chunk = denormalize_action(torch.from_numpy(out[0]), stats).numpy()
        # 显式拒绝 NaN/Inf，避免 max() 静默保留旧值误判 PASS
        if not np.all(np.isfinite(chunk)):
            raise RuntimeError(f"{name}: 模型输出含 NaN/Inf，数值无效")
        diff = float(np.max(np.abs(chunk - ref_chunk)))
        if not np.isfinite(diff):
            raise RuntimeError(f"{name}: 输出与参考的差异为 NaN/Inf")
        max_diff = max(max_diff, diff)
        print(f"{name}: max_abs_diff={diff:.3e}")
    # 永久生效的阈值检查（替代 assert，python -O 不会删除）
    if not (max_diff < 1e-3):
        raise RuntimeError(f"4D ONNX 与参考差异过大: {max_diff}")
    print("4D ONNX VERIFY PASS")


if __name__ == "__main__":
    main()
