"""数据集构建：从候选池（飞轮核实样本）+ 历史数据生成带版本的训练集。

训练 / 验证 / 测试分层切分；新样本优先进训练集。产出 data/versions/<version>/。
参见 docs/数据飞轮设计.md 第 6 节。

用法：
    python scripts/build_dataset.py --pool pool.jsonl --seed history.jsonl --version v2026.12.31
"""

from __future__ import annotations

import argparse
import json
import sys
from datetime import date
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from intent_training.data import (  # noqa: E402
    check_rows,
    label_distribution,
    read_jsonl,
    stratified_split,
    text_key,
    write_jsonl,
)
from intent_training.labels import LabelTable  # noqa: E402


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="构建带版本的训练集")
    parser.add_argument("--pool", required=True, help="候选池导出 jsonl（含 text/label）")
    parser.add_argument("--seed", action="append", default=[], help="历史数据 jsonl（可重复）")
    parser.add_argument("--labels", default="data/labels.json")
    parser.add_argument("--version", default=None, help="数据集版本，默认按日期生成")
    parser.add_argument("--out-dir", default="data/versions")
    parser.add_argument("--seed-ratio", type=float, default=0.8, help="新样本进入训练集的比例")
    parser.add_argument("--split-seed", type=int, default=42)
    return parser.parse_args(argv)


def partition_by_source(
    history: list[dict], pool: list[dict]
) -> tuple[list[dict], list[dict], int]:
    """按 text_key 去重并分成 (新样本, 历史样本, 去重数)；同名文本以首次出现（候选池优先）为准。"""
    seen: set[str] = set()
    fresh: list[dict] = []
    old: list[dict] = []

    def take(row: dict, bucket: list[dict]) -> None:
        key = text_key(row)
        if key not in seen:
            seen.add(key)
            bucket.append(row)

    for row in pool:
        take(row, fresh)
    for row in history:
        take(row, old)
    return fresh, old, len(history) + len(pool) - len(seen)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    labels = LabelTable.from_file(args.labels)
    version = args.version or f"v{date.today():%Y.%m.%d}"

    pool_rows = read_jsonl(args.pool)
    history_rows: list[dict] = []
    for p in args.seed:
        history_rows.extend(read_jsonl(p))
    check_rows(pool_rows, labels, "pool")
    check_rows(history_rows, labels, "seed")

    fresh_rows, history, dup_removed = partition_by_source(history_rows, pool_rows)
    n_fresh_train = int(round(len(fresh_rows) * args.seed_ratio))
    splits = stratified_split(history, seed=args.split_seed)
    splits["train"].extend(fresh_rows[:n_fresh_train])
    rest = fresh_rows[n_fresh_train:]
    splits["dev"].extend(rest[: len(rest) // 2])
    splits["test"].extend(rest[len(rest) // 2 :])

    out = Path(args.out_dir) / version
    for name, rows in splits.items():
        write_jsonl(out / f"{name}.jsonl", rows)
    manifest = {
        "version": version,
        "built_at": date.today().isoformat(),
        "sizes": {k: len(v) for k, v in splits.items()},
        "duplicates_removed": dup_removed,
        "label_distribution": {k: label_distribution(v) for k, v in splits.items()},
    }
    (out / "manifest.json").write_text(json.dumps(manifest, ensure_ascii=False, indent=2), "utf-8")
    print(json.dumps(manifest, ensure_ascii=False, indent=2))
    print(f"dataset {version} written to {out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
