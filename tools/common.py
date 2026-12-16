"""官方 ACT 推理链路的共享工具。

与 chenlongos/proj57 的 infer.ipynb 对齐：
- 图像: Resize(224,224) -> ToTensor -> ImageNet Normalize
- 状态: 2*(x-q01)/(q99-q01)-1
- 动作: (a+1)/2*(q99-q01)+q01
"""

import json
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
    # NOTE(security, CODE_REVIEW H0a): weights_only=False 会恢复完整 pickle，
    # 仅用于加载官方/可信源 checkpoint。建议固定并校验 SHA-256，或改 weights_only=True。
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
    """读取 stats.json；不存在时读取 build/stats_computed.json。"""
    candidates = [stats_path] if stats_path else []
    candidates += [DATASET_DIR / "meta" / "stats.json",
                   BUILD_DIR / "stats_computed.json"]
    for p in candidates:
        if p and Path(p).exists() and Path(p).stat().st_size > 0:
            try:
                with open(p) as f:
                    raw = json.load(f)
            except json.JSONDecodeError:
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
    if abs(left - right) < 1e-6:
        return "straight"
    return "right" if left > right else "left"


def frame_path(name):
    return DATASET_DIR / "videos" / "observation.images.fpv" / "chunk-000" / name
