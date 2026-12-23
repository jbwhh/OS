"""ONNX -> RKNN 转换（fp16、全 int8 与混合量化）。

用法：
  build_rknn.py fp16  --onnx build/act_4d.onnx --out build/rknn/act_fp16.rknn
  build_rknn.py int8  --onnx build/act_4d.onnx --out build/rknn/act_int8.rknn \
                      --calib build/rknn/calib/dataset.txt
  build_rknn.py hybrid --onnx build/act_4d.onnx --out build/rknn/act_hybrid.rknn \
                       --calib build/rknn/calib/dataset.txt

int8 走单步 build(do_quantization=True)；混合量化分两步：step1 产出量化配置 +
逐层分析结果，step2 按 qtable 生成最终 rknn。
"""
import argparse
import json
import os
import shutil
import sys
import tempfile
from contextlib import contextmanager
from pathlib import Path

TARGET = "rk3588"


def write_report(path: Path, data: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data, indent=2, ensure_ascii=False))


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


def cmd_fp16(args) -> int:
    from rknn.api import RKNN

    rknn = RKNN(verbose=True)
    try:
        ret = rknn.config(target_platform=TARGET, optimization_level=3)
        if ret != 0:
            return _fail(f"config 失败: ret={ret}", 3)
        ret = rknn.load_onnx(model=args.onnx)
        if ret != 0:
            return _fail(f"load_onnx 失败: ret={ret}", 3)
        ret = rknn.build(do_quantization=False)
        if ret != 0:
            return _fail(f"build 失败: ret={ret}", 4)
        out = Path(args.out)
        out.parent.mkdir(parents=True, exist_ok=True)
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


def cmd_int8(args) -> int:
    from rknn.api import RKNN

    rknn = RKNN(verbose=True)
    try:
        ret = rknn.config(
            target_platform=TARGET,
            optimization_level=3,
            quantized_algorithm="kl_divergence",
            quantized_method="channel",
        )
        if ret != 0:
            return _fail(f"config 失败: ret={ret}", 3)
        ret = rknn.load_onnx(model=args.onnx)
        if ret != 0:
            return _fail(f"load_onnx 失败: ret={ret}", 3)
        ret = rknn.build(do_quantization=True, dataset=args.calib)
        if ret != 0:
            return _fail(f"int8 build 失败: ret={ret}", 4)
        out = Path(args.out)
        out.parent.mkdir(parents=True, exist_ok=True)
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


def cmd_hybrid(args) -> int:
    from rknn.api import RKNN

    out = Path(args.out).resolve()
    onnx_path = Path(args.onnx).resolve()
    calib_path = Path(args.calib).resolve()
    out.parent.mkdir(parents=True, exist_ok=True)
    work_root = out.parent / "hybrid_work"
    work_root.mkdir(parents=True, exist_ok=True)
    # 每次转换使用独立运行目录，并在其中执行 step1；绝不扫描/移动调用者 cwd 文件。
    run_dir = Path(tempfile.mkdtemp(prefix="run_", dir=str(work_root)))

    try:
        rknn = RKNN(verbose=True)
        try:
            ret = rknn.config(
                target_platform=TARGET,
                optimization_level=3,
                quantized_algorithm="kl_divergence",
                quantized_method="channel",
            )
            if ret != 0:
                return _fail(f"config 失败: ret={ret}", 3, run_dir)
            ret = rknn.load_onnx(model=str(onnx_path))
            if ret != 0:
                return _fail(f"load_onnx 失败: ret={ret}", 3, run_dir)

            with _chdir(run_dir):
                ret = rknn.hybrid_quantization_step1(
                    dataset=str(calib_path), rknn_batch_size=1, proposal=False)
            print(f"hybrid step1 ret={ret}")
            if ret != 0:
                return _fail(f"hybrid step1 失败: ret={ret}", 4, run_dir)
        finally:
            rknn.release()

        model_input = _single_artifact(sorted(run_dir.glob("*.model")), ".model")
        data_input = _single_artifact(sorted(run_dir.glob("*.data")), ".data")
        cfg = _single_artifact(sorted(run_dir.glob("*.quantization.cfg")),
                               ".quantization.cfg")
        if model_input is None or data_input is None or cfg is None:
            return _fail("step1 产物数量异常", 5, run_dir)
        print(f"step1 outputs: {model_input.name} {data_input.name} {cfg.name}")

        # step2 必须在干净的 RKNN 实例上执行：同一实例里 load_onnx 过的模型会触发
        # "The model already exists" 错误。
        rknn2 = RKNN(verbose=True)
        try:
            ret = rknn2.hybrid_quantization_step2(
                model_input=str(model_input),
                data_input=str(data_input),
                model_quantization_cfg=str(cfg),
            )
            print(f"hybrid step2 ret={ret}")
            if ret != 0:
                return _fail(f"hybrid step2 失败: ret={ret}", 6, run_dir)

            final = run_dir / "act_hybrid.rknn"
            ret = rknn2.export_rknn(str(final))
            if ret != 0:
                return _fail(f"export_rknn 失败: ret={ret}", 7, run_dir)
            if not final.is_file() or final.stat().st_size <= 0:
                return _fail(f"export_rknn 未生成有效文件: {final}", 7, run_dir)
            # 原子发布：先复制到临时文件再 os.replace，避免破坏上一版可用模型（M4）
            tmp = out.with_name(out.name + ".part")
            shutil.copyfile(final, tmp)
            os.replace(tmp, out)
            # 成功后清理 step1 中间产物文件（保留隔离目录供审计），避免多次转换
            # 占用大量磁盘（L1）；失败路径仍保留 run_dir 完整内容供诊断。
            for artifact in run_dir.iterdir():
                if artifact.is_file():
                    artifact.unlink()
            print(json.dumps({"status": "ok", "out": str(out),
                              "size": out.stat().st_size}, indent=2))
            return 0
        finally:
            rknn2.release()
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
    args = ap.parse_args()
    if args.cmd == "fp16":
        return cmd_fp16(args)
    if args.cmd == "int8":
        return cmd_int8(args)
    return cmd_hybrid(args)


if __name__ == "__main__":
    raise SystemExit(main())
