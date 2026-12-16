"""官方 ACT 推理链路的共享工具。

与 chenlongos/proj57 的 infer.ipynb 对齐：
- 图像: Resize(224,224) -> ToTensor -> ImageNet Normalize
- 状态: 2*(x-q01)/(q99-q01)-1
- 动作: (a+1)/2*(q99-q01)+q01
"""

import hashlib
import json
import math
import os
import sys
from pathlib import Path

import torch
from PIL import Image
from torchvision import transforms

ROOT = Path(__file__).resolve().parents[1]
PROJ57_REPO = ROOT / "repos" / "chenlongos__proj57"
if str(PROJ57_REPO) not in sys.path:
    sys.path.insert(0, str(PROJ57_REPO))

from act.configuration_act import ACTConfig  # noqa: E402
from act.modeling_act import ACTModel  # noqa: E402

ASSETS = ROOT / "official_assets"
DATASET_DIR = ASSETS / "dataset"
MODEL_PATH = ASSETS / "train" / "model.pt"
BUILD_DIR = ROOT / "build"

IMAGE_TRANSFORM = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.ToTensor(),
    transforms.Normalize(mean=[0.485, 0.456, 0.406],
                         std=[0.229, 0.224, 0.225]),
])

# 官方 notebook 标注的黄金向量
GOLDEN = {
    "frame_000000.jpg": "left",
    "frame_000227.jpg": "right",
}


def load_checkpoint(path=MODEL_PATH, device="cpu"):
    # 计算并打印 checkpoint SHA-256；设 ACT_CHECKPOINT_SHA256 可强制校验（供应链安全）。
    digest = hashlib.sha256(Path(path).read_bytes()).hexdigest()
    expect = os.environ.get("ACT_CHECKPOINT_SHA256", "").strip().lower()
    if expect and digest != expect:
        raise RuntimeError(
            f"checkpoint SHA-256 不匹配: 实际 {digest} != 预期 {expect}（{path}）")
    print(f"checkpoint sha256={digest}")
    # 优先 weights_only=True（安全）；若 checkpoint 含不兼容类型则回退并显式警告。
    try:
        ckpt = torch.load(str(path), map_location=device, weights_only=True)
    except Exception:
        print("警告：checkpoint 无法用 weights_only=True 加载，回退到 "
              "weights_only=False（请确认来源可信并已校验哈希）", file=sys.stderr)
        ckpt = torch.load(str(path), map_location=device, weights_only=False)
    if "model_state_dict" in ckpt:
        state_dict = ckpt["model_state_dict"]
        config_dict = ckpt.get("config", {})
        inf_mu = ckpt.get("inference_latent_mu")
        inf_log_sigma = ckpt.get("inference_latent_log_sigma")
    else:
        state_dict, config_dict = ckpt, {}
        inf_mu = inf_log_sigma = None

    config = ACTConfig(**config_dict)
    model = ACTModel(config)
    model.load_state_dict(state_dict)
    if inf_mu is not None:
        model.set_inference_latent(inf_mu, inf_log_sigma)
    model = model.to(device).eval()
    return model, config_dict


def load_stats(stats_path=None):
    """读取 stats.json；未显式指定时回退到数据集/计算得到的统计量。"""
    candidates = [stats_path] if stats_path else []
    candidates += [DATASET_DIR / "meta" / "stats.json",
                   BUILD_DIR / "stats_computed.json"]
    for i, p in enumerate(candidates):
        if not p:
            continue
        p = Path(p)
        if not p.exists() or p.stat().st_size == 0:
            continue
        try:
            with open(p) as f:
                raw = json.load(f)
        except json.JSONDecodeError as exc:
            # 显式指定的文件损坏必须报错，不能静默换用其他统计量（M1）
            if i == 0 and stats_path:
                raise ValueError(f"显式指定的 stats 已损坏: {p}: {exc}") from exc
            continue
        return {
            "state_q01": raw["observation.state"]["q01"],
            "state_q99": raw["observation.state"]["q99"],
            "action_q01": raw["action"]["q01"],
            "action_q99": raw["action"]["q99"],
        }
    raise FileNotFoundError(
        "找不到 stats.json，请先运行 tools/make_stats.py 从 parquet 计算")


def process_image(path, device="cpu"):
    img = Image.open(path).convert("RGB")
    t = IMAGE_TRANSFORM(img)
    return t.unsqueeze(0).unsqueeze(0).to(device)  # [1,1,3,224,224]


def normalize_state(state, stats, device="cpu"):
    q01 = torch.tensor(stats["state_q01"], dtype=torch.float32, device=device)
    q99 = torch.tensor(stats["state_q99"], dtype=torch.float32, device=device)
    s = torch.tensor(state, dtype=torch.float32, device=device).unsqueeze(0)
    d = q99 - q01
    d = torch.where(d == 0, torch.tensor(1e-8, device=device), d)
    return 2 * (s - q01) / d - 1


def denormalize_action(action, stats, device="cpu"):
    q01 = torch.tensor(stats["action_q01"], dtype=torch.float32, device=device)
    q99 = torch.tensor(stats["action_q99"], dtype=torch.float32, device=device)
    d = q99 - q01
    d = torch.where(d == 0, torch.tensor(1e-8, device=device), d)
    return (action + 1) / 2 * d + q01


def direction_of(first_step):
    """差速小车：左轮慢/右轮快 = 左转。返回 left/right/straight。"""
    left, right = float(first_step[0]), float(first_step[1])
    # NaN/Inf 必须显式报错，否则两个比较均不成立会被误判为 left
    if not (math.isfinite(left) and math.isfinite(right)):
        raise ValueError(f"first_step 含 NaN/Inf，无法判定方向: {first_step}")
    if abs(left - right) < 1e-6:
        return "straight"
    return "right" if left > right else "left"


def frame_path(name):
    return DATASET_DIR / "videos" / "observation.images.fpv" / "chunk-000" / name
