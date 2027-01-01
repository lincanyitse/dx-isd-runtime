"""导出模型：把训练产物收敛成推理服务可直接加载的目录。

用法：
    python scripts/export_model.py --model <model_dir> --version intent-2027.01.01 --onnx
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from intent_training.export import write_export_bundle  # noqa: E402


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="导出意图模型")
    parser.add_argument("--model", required=True, help="含 labels.json 的模型目录")
    parser.add_argument("--version", required=True, help="模型版本号")
    parser.add_argument("--output", default="exports", help="导出根目录")
    parser.add_argument("--onnx", action="store_true", help="同时导出 ONNX")
    parser.add_argument("--metrics", default=None, help="metrics.json 路径")
    parser.add_argument("--max-length", type=int, default=64)
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    import json

    args = parse_args(argv)
    src = Path(args.model)
    if not (src / "labels.json").exists():
        raise SystemExit(f"{src} has no labels.json — run train.py first")
    metrics = json.loads(Path(args.metrics).read_text("utf-8")) if args.metrics else None
    dst = write_export_bundle(
        src,
        Path(args.output) / args.version,
        args.version,
        metrics=metrics,
        onnx=args.onnx,
        max_length=args.max_length,
    )
    print(f"exported {args.version} -> {dst}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
