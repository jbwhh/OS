"""ONNX -> RKNN 转换（fp16 与混合量化）。

用法：
  build_rknn.py fp16  --onnx build/act_4d.onnx --out build/rknn/act_fp16.rknn
  build_rknn.py hybrid --onnx build/act_4d.onnx --out build/rknn/act_hybrid.rknn \
                       --calib build/rknn/calib/dataset.txt

混合量化分两步：step1 产出量化配置 + 逐层分析结果，step2 按 qtable 生成最终 rknn。
"""
import argparse
import json
import sys
from pathlib import Path

TARGET = "rk3588"


def write_report(path: Path, data: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data, indent=2, ensure_ascii=False))


def cmd_fp16(args) -> int:
    from rknn.api import RKNN

    rknn = RKNN(verbose=True)
    try:
        assert rknn.config(target_platform=TARGET, optimization_level=3) == 0
        assert rknn.load_onnx(model=args.onnx) == 0
        assert rknn.build(do_quantization=False) == 0
        Path(args.out).parent.mkdir(parents=True, exist_ok=True)
        assert rknn.export_rknn(args.out) == 0
        size = Path(args.out).stat().st_size
        print(json.dumps({"status": "ok", "out": args.out, "size": size}, indent=2))
        return 0
    finally:
        rknn.release()


def cmd_hybrid(args) -> int:
    import shutil

    from rknn.api import RKNN

    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    work = out.parent / "hybrid_work"
    work.mkdir(parents=True, exist_ok=True)
    run_dir = work / "run"
    run_dir.mkdir(exist_ok=True)

    rknn = RKNN(verbose=True)
    try:
        assert rknn.config(
            target_platform=TARGET,
            optimization_level=3,
            quantized_algorithm="kl_divergence",
            quantized_method="channel",
        ) == 0
        assert rknn.load_onnx(model=args.onnx) == 0

        # step1 在 cwd 下写出 *.model / *.data / *.quantization.cfg
        cwd = Path.cwd()
        ret = rknn.hybrid_quantization_step1(
            dataset=args.calib, rknn_batch_size=1, proposal=False)
        print(f"hybrid step1 ret={ret}")
        if ret != 0:
            return 4
        for pattern in ("*.model", "*.data", "*.quantization.cfg"):
            for p in cwd.glob(pattern):
                shutil.move(str(p), str(run_dir / p.name))

        model_input = next(run_dir.glob("*.model"))
        data_input = next(run_dir.glob("*.data"))
        cfg = next(run_dir.glob("*.quantization.cfg"))
        print(f"step1 outputs: {model_input.name} {data_input.name} {cfg.name}")

        ret = rknn.hybrid_quantization_step2(
            model_input=str(model_input),
            data_input=str(data_input),
            model_quantization_cfg=str(cfg),
        )
        print(f"hybrid step2 ret={ret}")
        if ret != 0:
            return 6

        final = run_dir / "act_hybrid.rknn"
        assert rknn.export_rknn(str(final)) == 0
        shutil.copyfile(final, out)
        print(json.dumps({"status": "ok", "out": str(out),
                          "size": out.stat().st_size}, indent=2))
        return 0
    finally:
        rknn.release()


def main() -> int:
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    for name in ("fp16", "hybrid"):
        p = sub.add_parser(name)
        p.add_argument("--onnx", required=True)
        p.add_argument("--out", required=True)
        if name == "hybrid":
            p.add_argument("--calib", required=True)
    args = ap.parse_args()
    return cmd_fp16(args) if args.cmd == "fp16" else cmd_hybrid(args)


if __name__ == "__main__":
    raise SystemExit(main())
