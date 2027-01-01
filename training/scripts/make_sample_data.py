"""把 data/sample/samples.jsonl 按标签分层切分为 data/processed/{train,dev,test}.jsonl。

可重复运行；真实标注数据到位后替换为正式数据。

用法：
    python scripts/make_sample_data.py
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from intent_training.data import check_rows, read_jsonl, stratified_split, write_jsonl  # noqa: E402
from intent_training.labels import LabelTable  # noqa: E402


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="生成示例训练数据（分层切分）")
    parser.add_argument("--samples", default="data/sample/samples.jsonl", help="示例样本 jsonl")
    parser.add_argument("--labels", default="data/labels.json", help="标签表")
    parser.add_argument("--out", default="data/processed", help="输出目录")
    parser.add_argument("--seed", type=int, default=42)
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    labels = LabelTable.from_file(args.labels)
    rows = read_jsonl(args.samples)
    check_rows(rows, labels, args.samples)

    splits = stratified_split(rows, seed=args.seed)
    out = Path(args.out)
    for name, part in splits.items():
        write_jsonl(out / f"{name}.jsonl", part)
        print(f"{name}: {len(part)}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
