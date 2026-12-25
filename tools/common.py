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
# act 包（ACTConfig/ACTModel）来自参考仓库 chenlongos/proj57，该仓库不随本仓库
# 交付，也没有脚本会自动克隆。若在模块顶层直接 import，干净克隆上所有
# “import common” 的工具都会在启动瞬间 ModuleNotFoundError，且报错让人摸不着
# 头绪。因此改为延迟导入（见 _load_act_classes），缺失时给出可操作的指引；
# 可用 ACT_REPO_DIR 环境变量把参考仓库指向非默认位置。
PROJ57_REPO = Path(
    os.environ.get("ACT_REPO_DIR", "").strip() or str(ROOT / "repos" / "chenlongos__proj57"))


def _load_act_classes():
    """延迟导入参考仓库的 ACTConfig/ACTModel，缺失时给出可操作错误。

    测试通过向 sys.modules 注入假 act 包来替身参考仓库，延迟导入同样命中。"""
    if str(PROJ57_REPO) not in sys.path:
        sys.path.insert(0, str(PROJ57_REPO))
    try:
        from act.configuration_act import ACTConfig  # noqa: E402
        from act.modeling_act import ACTModel  # noqa: E402
    except ImportError as exc:
        raise RuntimeError(
            f"无法导入参考仓库的 act 包（搜索路径: {PROJ57_REPO}）：{exc}\n"
            "该包不随本仓库交付（许可归属见 docs/THIRD_PARTY.md）。请克隆\n"
            "  git clone https://github.com/chenlongos/proj57 repos/chenlongos__proj57\n"
            "（repos/ 已在 .gitignore 中，不会被误提交），或设置 ACT_REPO_DIR 指向已有检出。"
        ) from exc
    return ACTConfig, ACTModel

ASSETS = ROOT / "official_assets"
DATASET_DIR = ASSETS / "dataset"
MODEL_PATH = ASSETS / "train" / "model.pt"
BUILD_DIR = ROOT / "build"
DELIVERED_ASSETS = ROOT / "apps" / "act_infer" / "assets"
DEFAULT_REFERENCE_ALL = DELIVERED_ASSETS / "reference_all.json"
DEFAULT_GOLDEN_REFERENCE = BUILD_DIR / "reference.json"

EXPECTED_FRAME_NAMES = tuple(f"frame_{i:06d}.jpg" for i in range(666))
ACTION_CHUNK_ROWS = 8
ACTION_CHUNK_COLS = 3
FIRST_STEP_LEN = 3
STATE_DIM = 2
ACTION_DIM = 3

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


def _allow_unsafe_checkpoint_load() -> bool:
    value = os.environ.get("ACT_ALLOW_UNSAFE_CHECKPOINT_LOAD", "").strip().lower()
    return value in ("1", "true", "yes")


def load_checkpoint(path=MODEL_PATH, device="cpu"):
    # 计算并打印 checkpoint SHA-256；设 ACT_CHECKPOINT_SHA256 可强制校验（供应链安全）。
    path = Path(path)
    hasher = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(1024 * 1024), b""):
            hasher.update(chunk)
    digest = hasher.hexdigest()
    expect = os.environ.get("ACT_CHECKPOINT_SHA256", "").strip().lower()
    if expect:
        if len(expect) != 64 or any(ch not in "0123456789abcdef" for ch in expect):
            raise RuntimeError(
                f"ACT_CHECKPOINT_SHA256 必须是 64 位十六进制摘要，实际为 {expect!r}")
        if digest != expect:
            raise RuntimeError(
                f"checkpoint SHA-256 不匹配: 实际 {digest} != 预期 {expect}（{path}）")
    print(f"checkpoint sha256={digest}")
    # 默认只用 weights_only=True 安全加载；禁止失败后自动降级到可执行 pickle。
    try:
        ckpt = torch.load(str(path), map_location=device, weights_only=True)
    except Exception as safe_err:
        if not _allow_unsafe_checkpoint_load():
            raise RuntimeError(
                "checkpoint 无法用 weights_only=True 安全加载；默认拒绝自动降级到 "
                "weights_only=False（可执行 pickle 风险）。若确认该文件来自可信来源且"
                "为旧格式，请先从可信渠道获得并设置 ACT_CHECKPOINT_SHA256=<64位sha256>，"
                "再显式设置 ACT_ALLOW_UNSAFE_CHECKPOINT_LOAD=1 后重试。"
                f" 文件: {path}；安全加载错误: {safe_err}") from safe_err
        if not expect:
            raise RuntimeError(
                "已设置 ACT_ALLOW_UNSAFE_CHECKPOINT_LOAD，但缺少可信预期摘要 "
                "ACT_CHECKPOINT_SHA256；拒绝以 weights_only=False 加载 "
                f"{path}。请提供从可信来源核实的 SHA-256 后重试。") from safe_err
        # 走到这里时摘要已在加载前与 expect 校验一致。
        print("警告：已显式授权使用 weights_only=False 加载旧版 checkpoint"
              "（ACT_CHECKPOINT_SHA256 已校验）", file=sys.stderr)
        ckpt = torch.load(str(path), map_location=device, weights_only=False)
    if "model_state_dict" in ckpt:
        state_dict = ckpt["model_state_dict"]
        config_dict = ckpt.get("config", {})
        inf_mu = ckpt.get("inference_latent_mu")
        inf_log_sigma = ckpt.get("inference_latent_log_sigma")
    else:
        state_dict, config_dict = ckpt, {}
        inf_mu = inf_log_sigma = None

    ACTConfig, ACTModel = _load_act_classes()  # 延迟导入：干净克隆缺失时给出可操作报错
    config = ACTConfig(**config_dict)
    model = ACTModel(config)
    model.load_state_dict(state_dict)
    if inf_mu is not None:
        model.set_inference_latent(inf_mu, inf_log_sigma)
    model = model.to(device).eval()
    return model, config_dict


def _is_finite_number(value) -> bool:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        return False
    try:
        return math.isfinite(float(value))
    except (OverflowError, ValueError):
        return False


def _extract_stats(raw, path: Path):
    if not isinstance(raw, dict):
        raise ValueError(f"stats 顶层必须是 JSON 对象: {path}")
    try:
        out = {
            "state_q01": raw["observation.state"]["q01"],
            "state_q99": raw["observation.state"]["q99"],
            "action_q01": raw["action"]["q01"],
            "action_q99": raw["action"]["q99"],
        }
    except (KeyError, TypeError) as exc:
        raise ValueError(f"stats 字段不完整: {path}: {exc}") from exc
    expected = {
        "state_q01": STATE_DIM, "state_q99": STATE_DIM,
        "action_q01": ACTION_DIM, "action_q99": ACTION_DIM,
    }
    for key, dim in expected.items():
        values = out[key]
        if not isinstance(values, list) or len(values) != dim:
            raise ValueError(f"stats 字段 {key} 必须是长度 {dim} 的数组: {path}")
        if not all(_is_finite_number(v) for v in values):
            raise ValueError(f"stats 字段 {key} 含非有限或非数值项: {path}")
    return out


def load_stats(stats_path=None):
    """读取 stats.json。

    显式传入 stats_path 时必须存在、非空且格式合法，绝不静默回退到默认统计量；
    未显式指定时才搜索数据集/计算得到的默认候选。
    """
    if stats_path is not None:
        p = Path(stats_path)
        if not p.is_file():
            raise FileNotFoundError(f"显式指定的 stats 不存在: {p}")
        if p.stat().st_size == 0:
            raise ValueError(f"显式指定的 stats 为空: {p}")
        try:
            raw = json.loads(p.read_text())
        except json.JSONDecodeError as exc:
            raise ValueError(f"显式指定的 stats 已损坏: {p}: {exc}") from exc
        return _extract_stats(raw, p)

    # 查找顺序：官方数据集自带的 meta -> 随仓库交付的官方 stats 副本（板端 C 程序、
    # regress.py 与 reference_all.json 都以它为准）-> 本地重算结果。
    # 交付副本此前不在候选里，会静默跳过官方口径转用重算值，造成口径分叉。
    for p in (DATASET_DIR / "meta" / "stats.json",
              DELIVERED_ASSETS / "stats.json",
              BUILD_DIR / "stats_computed.json"):
        if not p.is_file() or p.stat().st_size == 0:
            continue
        try:
            raw = json.loads(p.read_text())
        except json.JSONDecodeError:
            continue
        if p == BUILD_DIR / "stats_computed.json":
            # 回退到本地重算口径时必须可见：重算 q01/q99 与官方统计量不保证等价。
            print(f"警告：使用本地重算统计量 {p}（非官方 stats.json），"
                  "口径可能与交付副本不同", file=sys.stderr)
        return _extract_stats(raw, p)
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
    if not isinstance(first_step, (list, tuple)) or len(first_step) < 2:
        raise ValueError(f"first_step 至少需要 2 个数值: {first_step!r}")
    left, right = first_step[0], first_step[1]
    if not (_is_finite_number(left) and _is_finite_number(right)):
        raise ValueError(f"first_step 含 NaN/Inf 或非数值，无法判定方向: {first_step}")
    left, right = float(left), float(right)
    if abs(left - right) < 1e-6:
        return "straight"
    return "right" if left > right else "left"


def frames_dir_candidates():
    """帧目录解析顺序：完整官方数据目录优先，其次仓库交付/下载默认目录。"""
    return [
        DATASET_DIR / "videos" / "observation.images.fpv" / "chunk-000",
        DELIVERED_ASSETS,
    ]


def resolve_frames_dir(frames_dir=None):
    if frames_dir is not None and str(frames_dir) != "":
        p = Path(frames_dir)
        if not p.is_dir():
            raise FileNotFoundError(f"指定的帧目录不存在或不是目录: {p}")
        return p
    candidates = frames_dir_candidates()
    for c in candidates:
        if c.is_dir():
            return c
    raise FileNotFoundError(
        "找不到帧目录，已检查: " + ", ".join(str(c) for c in candidates) +
        "；请先运行 bash scripts/fetch_assets.sh --frames 或指定 --frames-dir")


def frame_path(name, frames_dir=None):
    return resolve_frames_dir(frames_dir) / name


def validate_first_step(values, label="first_step"):
    if not isinstance(values, (list, tuple)) or len(values) != FIRST_STEP_LEN:
        raise ValueError(
            f"{label} 必须是长度 {FIRST_STEP_LEN} 的有限数值数组: {values!r}")
    for idx, value in enumerate(values):
        if not _is_finite_number(value):
            raise ValueError(
                f"{label}[{idx}] 必须是有限数值，实际为 {value!r}")


def validate_action_chunk(chunk, frame=""):
    prefix = f"{frame}: " if frame else ""
    if not isinstance(chunk, (list, tuple)) or len(chunk) != ACTION_CHUNK_ROWS:
        raise ValueError(
            f"{prefix}action_chunk 必须是 [{ACTION_CHUNK_ROWS},{ACTION_CHUNK_COLS}] "
            f"有限数值数组，实际为 {type(chunk).__name__}")
    for row_idx, row in enumerate(chunk):
        if not isinstance(row, (list, tuple)) or len(row) != ACTION_CHUNK_COLS:
            raise ValueError(
                f"{prefix}action_chunk[{row_idx}] 必须是长度 {ACTION_CHUNK_COLS} "
                f"的有限数值数组，实际为 {row!r}")
        for col_idx, value in enumerate(row):
            if not _is_finite_number(value):
                raise ValueError(
                    f"{prefix}action_chunk[{row_idx}][{col_idx}] 必须是有限数值，"
                    f"实际为 {value!r}")


def validate_reference_record(record):
    if not isinstance(record, dict):
        raise ValueError(f"参考记录必须是对象: {record!r}")
    frame = record.get("frame")
    if not isinstance(frame, str) or not frame:
        raise ValueError(f"参考记录缺少合法 frame: {record!r}")
    if "direction" in record and record["direction"] not in ("left", "right", "straight"):
        raise ValueError(f"{frame}: 参考 direction 非法: {record['direction']!r}")
    validate_first_step(record.get("first_step"), f"{frame}.first_step")
    validate_action_chunk(record.get("action_chunk"), frame=frame)
    return frame


def validate_reference_document(doc, path=None, require_full=False,
                                required_frames=None):
    label = str(path) if path else "reference"
    if not isinstance(doc, dict) or not isinstance(doc.get("frames"), list):
        raise ValueError(f"{label}: 顶层必须是包含 frames 数组的对象")
    frames = doc["frames"]
    if not frames:
        raise ValueError(f"{label}: frames 为空")
    names = [validate_reference_record(rec) for rec in frames]
    if len(set(names)) != len(names):
        raise ValueError(f"{label}: 存在重复帧名")
    if require_full:
        expected = set(EXPECTED_FRAME_NAMES)
        actual = set(names)
        missing = sorted(expected - actual)
        extra = sorted(actual - expected)
        if missing or extra:
            detail = []
            if missing:
                detail.append(f"缺少 {len(missing)} 帧（例如 {missing[0]}）")
            if extra:
                detail.append(f"多出 {len(extra)} 帧（例如 {extra[0]}）")
            raise ValueError(
                f"{label}: 全量参考必须精确包含 frame_000000.jpg..frame_000665.jpg，"
                + "，".join(detail))
    if required_frames:
        missing_required = [n for n in required_frames if n not in set(names)]
        if missing_required:
            raise ValueError(f"{label}: 缺少必需帧 {missing_required}")
    return {r["frame"]: r for r in frames}


def load_reference(path=None, required_frames=None, require_full=False):
    p = Path(path) if path is not None and str(path) != "" else DEFAULT_REFERENCE_ALL
    if not p.is_file():
        raise FileNotFoundError(
            f"找不到参考文件: {p}；请先运行 python3 tools/freeze_reference.py --all"
            "（或显式传 --reference 指向已有参考）")
    try:
        doc = json.loads(p.read_text())
    except json.JSONDecodeError as exc:
        raise ValueError(f"参考文件 JSON 损坏: {p}: {exc}") from exc
    by_frame = validate_reference_document(
        doc, path=p, require_full=require_full, required_frames=required_frames)
    return doc, by_frame
