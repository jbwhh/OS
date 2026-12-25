"""ONNX -> RKNN 转换（fp16、全 int8、可控混合量化）。

用法：
  build_rknn.py fp16  --onnx build/act_4d.onnx --out build/rknn/act_fp16.rknn
  build_rknn.py int8  --onnx build/act_4d.onnx --out build/rknn/act_int8.rknn \
                      --calib build/rknn/calib/dataset.txt

  # 可控混合量化（一步完成，保留配置与报告）
  build_rknn.py hybrid --onnx build/act_4d.onnx --out build/rknn/act_hybrid.rknn \
                       --calib build/rknn/calib/dataset.txt --policy policy.json \
                       [--work-dir DIR] [--keep-model-data]

  # 分离两步：step1 产物可供多个策略复用，step2 每次只改变策略
  build_rknn.py hybrid-step1 --onnx ... --calib ... --work-dir DIR
  build_rknn.py hybrid-step2 --model-input DIR/act_4d.model \
                      --data-input DIR/act_4d.data \
                      --cfg DIR/act_4d.quantization.cfg \
                      --policy policy.json --out out.rknn \
                      [--applied-cfg PATH] [--report PATH]

policy.json 示例：
{
  "name": "backbone_int8_rest_fp16",
  "description": "仅视觉骨干 INT8，其余 FP16",
  "rules": [
    {"pattern": "^/vision_encoder/backbone/", "dtype": "int8", "label": "vision_backbone"}
  ],
  "default_dtype": "float16",
  "exclude": ["/Unsqueeze_1_output_0",
              "/decoder/layers.0/multihead_attn/Mul_output_0"]
}

规则按顺序首匹配；每条规则必须命中至少一个张量，未匹配张量必须有
default_dtype，否则明确报错。策略通过 SDK 支持的 custom_quantize_layers
写入量化配置，不直接修改 quantize_parameters。
"""
import argparse
import hashlib
import json
import os
import re
import shutil
import sys
import tempfile
from contextlib import contextmanager
from pathlib import Path

TARGET = "rk3588"
SUPPORTED_POLICY_DTYPES = ("int8", "int16", "float16")
BOUNDARY_TENSORS = ("action-rs", "action_int8")
_CFG_ENTRY_RE = re.compile(r"^    ([^\n:]+):\n((?:        .*\n?)+)", re.M)


class PolicyError(ValueError):
    """混合精度策略无效或匹配为空。"""


def write_report(path: Path, data: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data, indent=2, ensure_ascii=False))


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def _file_info(path: Path) -> dict:
    p = Path(path)
    return {"path": str(p.resolve()), "bytes": p.stat().st_size,
            "sha256": _sha256_file(p)}


def _sdk_info() -> dict:
    info = {"python": sys.version.split()[0]}
    try:
        from importlib.metadata import version
        info["rknn_toolkit2"] = version("rknn-toolkit2")
    except Exception:  # 运行在无元数据的裁剪环境时仍保留其他字段
        info["rknn_toolkit2"] = None
    return info


def _fail(msg: str, code: int, diag_dir: Path = None) -> int:
    print(f"[build_rknn] {msg}", file=sys.stderr)
    if diag_dir is not None:
        print(f"[build_rknn] 诊断产物保留在: {diag_dir}", file=sys.stderr)
    return code


@contextmanager
def _chdir(path: Path):
    prev = os.getcwd()
    os.chdir(path)
    try:
        yield
    finally:
        os.chdir(prev)


def _single_artifact(paths, label: str):
    if len(paths) == 0:
        print(f"[build_rknn] step1 缺少 {label} 产物", file=sys.stderr)
        return None
    if len(paths) > 1:
        names = ", ".join(p.name for p in paths)
        print(f"[build_rknn] step1 {label} 产物不唯一（{len(paths)} 个: {names}）",
              file=sys.stderr)
        return None
    return paths[0]


def _policy_candidates(entries: dict) -> dict:
    """配置中可由 custom_quantize_layers 覆盖的量化张量 -> 原始 dtype。"""
    candidates = {}
    for name, entry in entries.items():
        dtype = entry["dtype"]
        if dtype not in ("int8", "float16"):
            continue
        if name.startswith("/") or name in BOUNDARY_TENSORS:
            candidates[name] = dtype
    return candidates


def _parse_quant_entries(cfg_text: str) -> dict:
    marker = "quantize_parameters:"
    idx = cfg_text.find(marker)
    if idx < 0:
        raise PolicyError("量化配置缺少 quantize_parameters 段")
    body = cfg_text[idx + len(marker):]
    entries = {}
    for match in _CFG_ENTRY_RE.finditer(body):
        name = match.group(1).strip()
        block = match.group(2)
        dtype_match = re.search(r"^        dtype:\s*(\S+)\s*$", block, re.M)
        if not dtype_match:
            continue
        entries[name] = {
            "dtype": dtype_match.group(1),
            "block": block,
            "start": idx + len(marker) + match.start(),
            "end": idx + len(marker) + match.end(),
        }
    if not entries:
        raise PolicyError("量化配置中没有解析到任何 quantize_parameters 张量")
    return entries


def load_policy(path) -> dict:
    p = Path(path)
    try:
        raw = json.loads(p.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        raise PolicyError(f"无法读取策略文件 {p}: {exc}") from exc
    if not isinstance(raw, dict):
        raise PolicyError("策略文件顶层必须是 JSON 对象")
    rules = raw.get("rules")
    if not isinstance(rules, list) or not rules:
        raise PolicyError("策略文件缺少非空 rules 列表")
    normalized_rules = []
    for idx, rule in enumerate(rules):
        if not isinstance(rule, dict):
            raise PolicyError(f"rules[{idx}] 必须是对象")
        pattern = rule.get("pattern")
        dtype = rule.get("dtype")
        if not isinstance(pattern, str) or not pattern:
            raise PolicyError(f"rules[{idx}].pattern 必须是非空字符串")
        if dtype not in SUPPORTED_POLICY_DTYPES:
            raise PolicyError(
                f"rules[{idx}].dtype={dtype!r} 不受支持，可选 {SUPPORTED_POLICY_DTYPES}")
        try:
            re.compile(pattern)
        except re.error as exc:
            raise PolicyError(f"rules[{idx}].pattern 非法: {exc}") from exc
        normalized_rules.append({"pattern": pattern, "dtype": dtype,
                                 "label": rule.get("label", f"rule_{idx}")})
    default_dtype = raw.get("default_dtype")
    if default_dtype is not None and default_dtype not in SUPPORTED_POLICY_DTYPES:
        raise PolicyError(f"default_dtype={default_dtype!r} 不受支持")
    exclude = raw.get("exclude", [])
    if not isinstance(exclude, list) or any(not isinstance(x, str) for x in exclude):
        raise PolicyError("exclude 必须是字符串列表")
    return {
        "name": raw.get("name", p.stem),
        "description": raw.get("description", ""),
        "rules": normalized_rules,
        "default_dtype": default_dtype,
        "exclude": exclude,
        "path": str(p.resolve()),
        "sha256": _sha256_file(p),
    }


def apply_policy_to_cfg(cfg_text: str, policy: dict) -> tuple:
    """把策略转成 SDK custom_quantize_layers 覆盖，返回 (新配置文本, 报告)。"""
    entries = _parse_quant_entries(cfg_text)
    candidates = _policy_candidates(entries)
    if not candidates:
        raise PolicyError("配置中没有可用于混合策略的量化张量")

    excluded = []
    excluded_names = set()
    for name in policy.get("exclude", []):
        if name not in entries:
            raise PolicyError(f"exclude 中的张量不存在于量化配置: {name}")
        if name in candidates:
            excluded.append({"tensor": name, "original_dtype": candidates[name]})
            excluded_names.add(name)
    active = {n: d for n, d in candidates.items() if n not in excluded_names}

    remaining = dict(active)
    desired = {}
    rule_reports = []
    for rule in policy["rules"]:
        regex = re.compile(rule["pattern"])
        matched = sorted(n for n in remaining if regex.search(n))
        if not matched:
            raise PolicyError(
                f"规则 {rule['label']!r} (pattern={rule['pattern']!r}) 未匹配到任何张量")
        for name in matched:
            desired[name] = rule["dtype"]
            remaining.pop(name)
        rule_reports.append({
            "label": rule["label"], "pattern": rule["pattern"],
            "dtype": rule["dtype"], "matched_count": len(matched),
            "matched_tensors": matched,
        })

    default_report = {"dtype": policy.get("default_dtype"),
                      "matched_count": 0, "matched_tensors": []}
    if remaining:
        default_dtype = policy.get("default_dtype")
        if default_dtype is None:
            sample = ", ".join(sorted(remaining)[:10])
            raise PolicyError(
                f"{len(remaining)} 个量化张量未被策略匹配且无 default_dtype: {sample}")
        for name in sorted(remaining):
            desired[name] = default_dtype
        default_report = {"dtype": default_dtype,
                          "matched_count": len(remaining),
                          "matched_tensors": sorted(remaining)}
        remaining.clear()

    overrides = {}
    unchanged = []
    for name, dtype in sorted(desired.items()):
        if dtype != candidates[name]:
            overrides.setdefault(dtype, []).append(name)
        else:
            unchanged.append(name)

    custom_lines = []
    for dtype in sorted(overrides):
        for name in overrides[dtype]:
            custom_lines.append(f"    {name}: {dtype}\n")
    # 守卫与替换必须用同一锚点。此前守卫匹配 "custom_quantize_layers: {}"，
    # 替换却匹配带 "\n" 的版本：CRLF 或该键位于文件末尾（无换行）时，守卫
    # 通过而替换未命中，applied_text 原样返回，策略被静默丢弃而报告仍记录
    # overrides 已应用。改用行级正则统一锚点。
    key_line = re.compile(r"^custom_quantize_layers:\s*\{\}\s*$", re.MULTILINE)
    if not key_line.search(cfg_text):
        raise PolicyError("量化配置不是空的 custom_quantize_layers，拒绝覆盖既有策略")
    if overrides:
        applied_text = key_line.sub(
            "custom_quantize_layers:\n" + "".join(custom_lines), cfg_text, count=1)
    else:
        # 空 overrides（策略与原始 dtype 完全一致）保持 `{}` 原样：替换成裸
        # 键会被 YAML 解析为 null 而非空映射，可能被 SDK 拒绝。
        applied_text = cfg_text

    report = {
        "policy": {k: policy[k] for k in
                   ("name", "description", "path", "sha256")},
        "candidates_total": len(candidates),
        "matched_total": len(desired),
        "rules": rule_reports,
        "default": default_report,
        "excluded": excluded,
        "overrides": {k: {"count": len(v), "tensors": v}
                      for k, v in overrides.items()},
        "unchanged": {"count": len(unchanged), "tensors": unchanged},
    }
    return applied_text, report


def _prepare_applied_cfg(cfg_path: Path, applied_path: Path, policy_path):
    cfg_text = Path(cfg_path).read_text(encoding="utf-8")
    policy_info = None
    if policy_path:
        policy = load_policy(policy_path)
        applied_text, policy_info = apply_policy_to_cfg(cfg_text, policy)
    else:
        applied_text = cfg_text
    applied_path.parent.mkdir(parents=True, exist_ok=True)
    tmp = applied_path.with_name(applied_path.name + ".part")
    tmp.write_text(applied_text, encoding="utf-8")
    os.replace(tmp, applied_path)
    return {
        "cfg_input": _file_info(Path(cfg_path)),
        "cfg_applied": _file_info(applied_path),
        "policy": policy_info,
    }


def _check_clean_step1_dir(path: Path) -> None:
    if not path.exists():
        return
    if not path.is_dir():
        raise RuntimeError(f"--work-dir 不是目录: {path}")
    stale = (list(path.glob("*.model")) + list(path.glob("*.data"))
             + list(path.glob("*.quantization.cfg")))
    if stale:
        names = ", ".join(p.name for p in stale[:5])
        raise RuntimeError(f"--work-dir 已包含转换产物，拒绝覆盖: {names}")


def _run_step1(onnx_path: Path, calib_path: Path, run_dir: Path,
               proposal: bool = False):
    from rknn.api import RKNN

    rknn = RKNN(verbose=True)
    try:
        # load_onnx/step1 都会在当前目录写出 check*.onnx 等中间文件，
        # 整个 SDK 调用链必须在独立 run_dir 内执行，避免污染调用者 cwd。
        with _chdir(run_dir):
            ret = rknn.config(
                target_platform=TARGET,
                optimization_level=3,
                quantized_algorithm="kl_divergence",
                quantized_method="channel",
            )
            if ret != 0:
                return (3, f"config 失败: ret={ret}")
            ret = rknn.load_onnx(model=str(onnx_path))
            if ret != 0:
                return (3, f"load_onnx 失败: ret={ret}")
            ret = rknn.hybrid_quantization_step1(
                dataset=str(calib_path), rknn_batch_size=1, proposal=proposal)
        if ret != 0:
            return (4, f"hybrid step1 失败: ret={ret}")
        return 0, None
    finally:
        rknn.release()


def _run_step2(model_input: Path, data_input: Path, cfg: Path, out: Path):
    from rknn.api import RKNN

    out.parent.mkdir(parents=True, exist_ok=True)
    rknn = RKNN(verbose=True)
    try:
        ret = rknn.hybrid_quantization_step2(
            model_input=str(model_input),
            data_input=str(data_input),
            model_quantization_cfg=str(cfg),
        )
        if ret != 0:
            return (6, f"hybrid step2 失败: ret={ret}")
        # 直接导出到目标目录临时文件，再原子替换，失败不破坏已有模型
        tmp = out.with_name(out.name + ".part")
        ret = rknn.export_rknn(str(tmp))
        if ret != 0:
            return (7, f"export_rknn 失败: ret={ret}")
        if not tmp.is_file() or tmp.stat().st_size <= 0:
            return (7, f"export_rknn 未生成有效文件: {tmp}")
        os.replace(tmp, out)
        return 0, None
    finally:
        rknn.release()


def cmd_fp16(args) -> int:
    from rknn.api import RKNN

    out = Path(args.out).resolve()
    out.parent.mkdir(parents=True, exist_ok=True)
    # 输入路径必须先解析成绝对路径：进入 run_dir 后相对路径会失效。
    onnx_arg = str(Path(args.onnx).resolve())
    # load_onnx/build 会像 _run_step1 一样在当前目录写出 check*.onnx 等
    # 中间文件，因此整个 SDK 调用链必须切到独立 run_dir 执行，避免污染
    # 调用者 cwd；结束时清理 run_dir，避免中间产物被误当作本次输出。
    run_dir = Path(tempfile.mkdtemp(prefix="fp16_run_", dir=str(out.parent)))
    rknn = RKNN(verbose=True)
    try:
        with _chdir(run_dir):
            ret = rknn.config(target_platform=TARGET, optimization_level=3)
            if ret != 0:
                return _fail(f"config 失败: ret={ret}", 3)
            ret = rknn.load_onnx(model=onnx_arg)
            if ret != 0:
                return _fail(f"load_onnx 失败: ret={ret}", 3)
            ret = rknn.build(do_quantization=False)
            if ret != 0:
                return _fail(f"build 失败: ret={ret}", 4)
            # 导出到临时文件，验证有效后原子替换，避免旧模型被误判为本次产物（M4）
            tmp = out.with_name(out.name + ".part")
            ret = rknn.export_rknn(str(tmp))
            if ret != 0:
                return _fail(f"export_rknn 失败: ret={ret}", 5)
            if not tmp.is_file() or tmp.stat().st_size <= 0:
                return _fail(f"export_rknn 未生成有效文件: {tmp}", 5)
            os.replace(tmp, out)
        size = out.stat().st_size
        print(json.dumps({"status": "ok", "out": args.out, "size": size}, indent=2))
        return 0
    finally:
        rknn.release()
        shutil.rmtree(run_dir, ignore_errors=True)


def cmd_int8(args) -> int:
    from rknn.api import RKNN

    out = Path(args.out).resolve()
    out.parent.mkdir(parents=True, exist_ok=True)
    # 输入路径先解析成绝对路径；与 cmd_fp16 相同：SDK 调用链切独立 run_dir。
    onnx_arg = str(Path(args.onnx).resolve())
    calib_arg = str(Path(args.calib).resolve())
    run_dir = Path(tempfile.mkdtemp(prefix="int8_run_", dir=str(out.parent)))
    rknn = RKNN(verbose=True)
    try:
        with _chdir(run_dir):
            ret = rknn.config(
                target_platform=TARGET,
                optimization_level=3,
                quantized_algorithm="kl_divergence",
                quantized_method="channel",
            )
            if ret != 0:
                return _fail(f"config 失败: ret={ret}", 3)
            ret = rknn.load_onnx(model=onnx_arg)
            if ret != 0:
                return _fail(f"load_onnx 失败: ret={ret}", 3)
            ret = rknn.build(do_quantization=True, dataset=calib_arg)
            if ret != 0:
                return _fail(f"int8 build 失败: ret={ret}", 4)
            tmp = out.with_name(out.name + ".part")
            ret = rknn.export_rknn(str(tmp))
            if ret != 0:
                return _fail(f"export_rknn 失败: ret={ret}", 5)
            if not tmp.is_file() or tmp.stat().st_size <= 0:
                return _fail(f"export_rknn 未生成有效文件: {tmp}", 5)
            os.replace(tmp, out)
        print(json.dumps({"status": "ok", "out": args.out,
                          "size": out.stat().st_size}, indent=2))
        return 0
    finally:
        rknn.release()
        shutil.rmtree(run_dir, ignore_errors=True)


def cmd_hybrid_step1(args) -> int:
    onnx_path = Path(args.onnx).resolve()
    calib_path = Path(args.calib).resolve()
    work_dir = Path(args.work_dir).resolve()
    try:
        work_dir.mkdir(parents=True, exist_ok=True)
        _check_clean_step1_dir(work_dir)
    except Exception as exc:  # noqa: BLE001
        return _fail(str(exc), 2)
    report_path = work_dir / "step1_report.json"
    try:
        code, msg = _run_step1(onnx_path, calib_path, work_dir,
                               proposal=getattr(args, "proposal", False))
        if code != 0:
            report = {"status": "failed", "stage": "step1", "error": msg,
                      "return_code": code, "argv": sys.argv,
                      "sdk": _sdk_info()}
            write_report(report_path, report)
            return _fail(msg, code, work_dir)
        model_input = _single_artifact(sorted(work_dir.glob("*.model")), ".model")
        data_input = _single_artifact(sorted(work_dir.glob("*.data")), ".data")
        cfg = _single_artifact(
            sorted(work_dir.glob("*.quantization.cfg")), ".quantization.cfg")
        if model_input is None or data_input is None or cfg is None:
            report = {"status": "failed", "stage": "step1",
                      "error": "step1 产物数量异常", "argv": sys.argv,
                      "sdk": _sdk_info()}
            write_report(report_path, report)
            return _fail("step1 产物数量异常", 5, work_dir)
        # 成功路径清理 SDK 大型中间 onnx（check*.onnx），保留配置/model/data/report
        # 供后续策略复用；传 --keep-sdk-intermediate 可全部保留审计。
        if not getattr(args, "keep_sdk_intermediate", False):
            for artifact in work_dir.glob("check*.onnx"):
                artifact.unlink()
        report = {
            "status": "ok",
            "stage": "step1",
            "argv": sys.argv,
            "sdk": _sdk_info(),
            "onnx": _file_info(onnx_path),
            "calib": _file_info(calib_path),
            "proposal": bool(getattr(args, "proposal", False)),
            "artifacts": {
                "model": _file_info(model_input),
                "data": _file_info(data_input),
                "cfg": _file_info(cfg),
            },
            "return_codes": {"step1": 0},
        }
        write_report(report_path, report)
        print(json.dumps(report, indent=2, ensure_ascii=False))
        return 0
    except Exception as exc:  # 保留产物并显式报告，不让 SDK 异常中断资源释放
        return _fail(f"转换异常: {type(exc).__name__}: {exc}", 8, work_dir)


def cmd_hybrid_step2(args) -> int:
    model_input = Path(args.model_input).resolve()
    data_input = Path(args.data_input).resolve()
    cfg_input = Path(args.cfg).resolve()
    out = Path(args.out).resolve()
    report_path = Path(args.report).resolve() if args.report else \
        out.with_name(out.stem + ".report.json")
    applied_cfg = Path(args.applied_cfg).resolve() if args.applied_cfg else \
        report_path.parent / "quantization.applied.cfg"
    try:
        report = {
            "status": "failed",
            "stage": "step2",
            "argv": sys.argv,
            "sdk": _sdk_info(),
            "model_input": _file_info(model_input),
            "data_input": _file_info(data_input),
        }
        try:
            prep = _prepare_applied_cfg(cfg_input, applied_cfg, args.policy)
            report.update(prep)
        except PolicyError as exc:
            report["error"] = f"策略应用失败: {exc}"
            write_report(report_path, report)
            return _fail(f"策略应用失败: {exc}", 9)
        code, msg = _run_step2(model_input, data_input, applied_cfg, out)
        report["return_codes"] = {"step2": 0 if code == 0 else code}
        if code != 0:
            report["error"] = msg
            write_report(report_path, report)
            return _fail(msg, code)
        report.update({
            "status": "ok",
            "output": _file_info(out),
            "report": str(report_path),
        })
        write_report(report_path, report)
        print(json.dumps(report, indent=2, ensure_ascii=False))
        return 0
    except Exception as exc:  # noqa: BLE001
        return _fail(f"转换异常: {type(exc).__name__}: {exc}", 8)


def cmd_hybrid(args) -> int:
    out = Path(args.out).resolve()
    onnx_path = Path(args.onnx).resolve()
    calib_path = Path(args.calib).resolve()
    out.parent.mkdir(parents=True, exist_ok=True)
    explicit_work_dir = getattr(args, "work_dir", None)
    if explicit_work_dir:
        run_dir = Path(explicit_work_dir).resolve()
        try:
            run_dir.mkdir(parents=True, exist_ok=True)
            _check_clean_step1_dir(run_dir)
        except Exception as exc:  # noqa: BLE001
            return _fail(str(exc), 2)
    else:
        work_root = out.parent / "hybrid_work"
        work_root.mkdir(parents=True, exist_ok=True)
        # 每次转换使用独立运行目录，并在其中执行 step1；绝不扫描/移动调用者 cwd 文件。
        run_dir = Path(tempfile.mkdtemp(prefix="run_", dir=str(work_root)))

    report_path = run_dir / "conversion_report.json"
    try:
        code, msg = _run_step1(onnx_path, calib_path, run_dir,
                               proposal=getattr(args, "proposal", False))
        print(f"hybrid step1 ret={0 if code == 0 else code}")
        if code != 0:
            report = {"status": "failed", "stage": "step1", "error": msg,
                      "return_code": code, "argv": sys.argv,
                      "sdk": _sdk_info()}
            write_report(report_path, report)
            return _fail(msg, code, run_dir)

        model_input = _single_artifact(sorted(run_dir.glob("*.model")), ".model")
        data_input = _single_artifact(sorted(run_dir.glob("*.data")), ".data")
        cfg = _single_artifact(sorted(run_dir.glob("*.quantization.cfg")),
                               ".quantization.cfg")
        if model_input is None or data_input is None or cfg is None:
            report = {"status": "failed", "stage": "step1",
                      "error": "step1 产物数量异常", "argv": sys.argv,
                      "sdk": _sdk_info()}
            write_report(report_path, report)
            return _fail("step1 产物数量异常", 5, run_dir)
        print(f"step1 outputs: {model_input.name} {data_input.name} {cfg.name}")

        applied_cfg = run_dir / "quantization.applied.cfg"
        try:
            prep = _prepare_applied_cfg(
                cfg, applied_cfg, getattr(args, "policy", None))
        except PolicyError as exc:
            report = {"status": "failed", "stage": "policy",
                      "error": f"策略应用失败: {exc}", "argv": sys.argv,
                      "sdk": _sdk_info(), "step1_artifacts": {
                          "model": _file_info(model_input),
                          "data": _file_info(data_input),
                          "cfg": _file_info(cfg)}}
            write_report(report_path, report)
            return _fail(f"策略应用失败: {exc}", 9, run_dir)

        # step2 必须在干净的 RKNN 实例上执行：同一实例里 load_onnx 过的模型会触发
        # "The model already exists" 错误。
        code, msg = _run_step2(model_input, data_input, applied_cfg, out)
        print(f"hybrid step2 ret={0 if code == 0 else code}")
        report = {
            "status": "ok" if code == 0 else "failed",
            "stage": "step2",
            "argv": sys.argv,
            "sdk": _sdk_info(),
            "onnx": _file_info(onnx_path),
            "calib": _file_info(calib_path),
            "artifacts": {
                "model": _file_info(model_input),
                "data": _file_info(data_input),
                "cfg_generated": _file_info(cfg),
            },
            "return_codes": {"step1": 0, "step2": 0 if code == 0 else code},
            **prep,
        }
        if code != 0:
            report["error"] = msg
            write_report(report_path, report)
            return _fail(msg, code, run_dir)
        report["output"] = _file_info(out)
        report["report"] = str(report_path)
        write_report(report_path, report)
        # 成功路径保留轻量配置与报告；默认清理大型 .model/.data，可用
        # --keep-model-data 保留用于后续策略复用。
        if not getattr(args, "keep_model_data", False):
            for artifact in list(run_dir.glob("*.model")) + list(run_dir.glob("*.data")):
                artifact.unlink()
        if not getattr(args, "keep_sdk_intermediate", False):
            for artifact in run_dir.glob("check*.onnx"):
                artifact.unlink()
        print(json.dumps({"status": "ok", "out": str(out),
                          "size": out.stat().st_size,
                          "sha256": _sha256_file(out),
                          "report": str(report_path)}, indent=2))
        return 0
    except Exception as exc:  # 保留产物并显式报告，不让 SDK 异常中断资源释放
        return _fail(f"转换异常: {type(exc).__name__}: {exc}", 8, run_dir)


def main() -> int:
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    for name in ("fp16", "int8", "hybrid"):
        p = sub.add_parser(name)
        p.add_argument("--onnx", required=True)
        p.add_argument("--out", required=True)
        if name in ("int8", "hybrid"):
            p.add_argument("--calib", required=True)
        if name == "hybrid":
            p.add_argument("--policy", default=None)
            p.add_argument("--work-dir", default=None)
            p.add_argument("--keep-model-data", action="store_true")
            p.add_argument("--keep-sdk-intermediate", action="store_true")
            p.add_argument("--proposal", action="store_true")

    p1 = sub.add_parser("hybrid-step1")
    p1.add_argument("--onnx", required=True)
    p1.add_argument("--calib", required=True)
    p1.add_argument("--work-dir", required=True)
    p1.add_argument("--proposal", action="store_true")
    p1.add_argument("--keep-sdk-intermediate", action="store_true")

    p2 = sub.add_parser("hybrid-step2")
    p2.add_argument("--model-input", required=True)
    p2.add_argument("--data-input", required=True)
    p2.add_argument("--cfg", required=True)
    p2.add_argument("--out", required=True)
    p2.add_argument("--policy", default=None)
    p2.add_argument("--applied-cfg", default=None)
    p2.add_argument("--report", default=None)

    args = ap.parse_args()
    if args.cmd == "fp16":
        return cmd_fp16(args)
    if args.cmd == "int8":
        return cmd_int8(args)
    if args.cmd == "hybrid":
        return cmd_hybrid(args)
    if args.cmd == "hybrid-step1":
        return cmd_hybrid_step1(args)
    return cmd_hybrid_step2(args)


if __name__ == "__main__":
    raise SystemExit(main())
