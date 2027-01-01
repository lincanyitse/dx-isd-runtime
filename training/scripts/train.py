"""训练入口：CLI 包装，核心逻辑在 intent_training.runner.run_training。

用法：
    python scripts/train.py --config configs/baseline.yaml
    python scripts/train.py --config configs/baseline.yaml --set train.epochs=5
"""

from __future__ import annotations

import argparse
import sys
from datetime import datetime
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from intent_training.config import load_config  # noqa: E402
from intent_training.labels import LabelTable  # noqa: E402
from intent_training.runner import run_training  # noqa: E402


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="训练意图识别模型")
    parser.add_argument("--config", required=True, help="训练配置文件 (yaml)")
    parser.add_argument(
        "--set",
        dest="overrides",
        action="append",
        default=[],
        metavar="K=V",
        help="覆盖配置，如 train.epochs=5（可重复）",
    )
    parser.add_argument("--version", default=None, help="导出模型版本（默认按时间戳生成）")
    parser.add_argument("--export-dir", default="exports", help="导出根目录")
    parser.add_argument("--no-onnx", action="store_true", help="不导出 ONNX")
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    cfg = load_config(args.config, args.overrides)
    labels = LabelTable.from_file(cfg.data.labels_path)
    cfg.model.num_classes = len(labels)

    version = args.version or f"intent-{datetime.now():%Y%m%d-%H%M%S}"
    try:
        result = run_training(
            cfg,
            labels,
            export_dir=args.export_dir,
            version=version,
            export_onnx=not args.no_onnx,
        )
    except ImportError as exc:  # torch / transformers 是大依赖
        raise SystemExit(
            f"train.py requires torch + transformers: {exc}\n"
            "install with: py -3.12 -m uv pip install "
            "--python .venv/Scripts/python.exe -r requirements.txt"
        ) from exc

    print(f"saved run to {result['run_dir']}")
    print(f"exported model: {result['model_dir']}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
