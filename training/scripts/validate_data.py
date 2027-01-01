"""数据校验：schema、空文本、标签覆盖、重复文本。

用法：
    python scripts/validate_data.py --data data/processed/train.jsonl
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from intent_training.data import (  # noqa: E402
    MAX_REPORTED_PROBLEMS,
    label_distribution,
    read_jsonl,
    validate_rows,
)
from intent_training.labels import LabelTable  # noqa: E402


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="校验意图训练数据")
    parser.add_argument("--data", action="append", required=True, help="jsonl 数据文件（可重复）")
    parser.add_argument("--labels", default="data/labels.json", help="标签表")
    parser.add_argument("--text-column", default="text")
    parser.add_argument("--label-column", default="label")
    parser.add_argument("--max-problems", type=int, default=20)
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    labels = LabelTable.from_file(args.labels)
    failed = False
    for path in args.data:
        rows = read_jsonl(path)
        problems = validate_rows(rows, labels, args.text_column, args.label_column)
        dist = label_distribution(rows, args.label_column)
        print(f"[{path}] rows={len(rows)} distribution={dist}")
        if problems:
            failed = True
            print(f"  {len(problems)} problem(s):")
            for p in problems[: min(args.max_problems, MAX_REPORTED_PROBLEMS)]:
                print(f"    - {p}")
        else:
            print("  OK")
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
