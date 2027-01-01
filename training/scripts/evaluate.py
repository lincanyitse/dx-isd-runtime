"""评估入口：对已保存的模型在测试集上计算完整指标并落盘。

用法：
    python scripts/evaluate.py --model experiments/<run_id>/model --test data/processed/test.jsonl
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from intent_training.data import check_rows, read_jsonl  # noqa: E402
from intent_training.evaluation import evaluate_saved_model  # noqa: E402
from intent_training.labels import LabelTable  # noqa: E402


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="评估意图识别模型")
    parser.add_argument("--model", required=True, help="模型目录（含 labels.json）")
    parser.add_argument("--test", required=True, help="测试集 jsonl")
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--max-length", type=int, default=64)
    parser.add_argument(
        "--output", default=None, help="指标输出 json（默认 <model>/../eval_test.json）"
    )
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    model_dir = Path(args.model)
    labels = LabelTable.from_file(model_dir / "labels.json")
    rows = read_jsonl(args.test)
    check_rows(rows, labels, args.test)

    try:
        metrics = evaluate_saved_model(
            model_dir, rows, batch_size=args.batch_size, default_max_length=args.max_length
        )
    except ImportError as exc:
        raise SystemExit(
            f"evaluate.py requires torch + transformers: {exc}\n"
            "install with: py -3.12 -m uv pip install "
            "--python .venv/Scripts/python.exe -r requirements.txt"
        ) from exc

    out_path = Path(args.output) if args.output else model_dir.parent / "eval_test.json"
    out_path.write_text(json.dumps(metrics, ensure_ascii=False, indent=2), "utf-8")
    summary = {k: round(v, 4) for k, v in metrics.items() if isinstance(v, float)}
    print(json.dumps(summary, ensure_ascii=False))
    print(f"metrics saved to {out_path}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
