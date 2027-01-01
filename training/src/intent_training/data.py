"""数据集读取、校验与切分。"""

from __future__ import annotations

import json
import random
from collections import Counter
from collections.abc import Iterable
from pathlib import Path

from .labels import LabelTable

MAX_REPORTED_PROBLEMS = 10


def read_jsonl(path: str | Path) -> list[dict]:
    rows: list[dict] = []
    with Path(path).open("r", encoding="utf-8") as fh:
        for lineno, line in enumerate(fh, start=1):
            line = line.strip()
            if not line:
                continue
            try:
                rows.append(json.loads(line))
            except json.JSONDecodeError as exc:
                raise ValueError(f"{path}:{lineno}: invalid JSON: {exc}") from exc
    return rows


def write_jsonl(path: str | Path, rows: Iterable[dict]) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as fh:
        for row in rows:
            fh.write(json.dumps(row, ensure_ascii=False) + "\n")


def text_key(row: dict, text_column: str = "text") -> str:
    """去重键：去掉首尾空白后的文本。"""
    return str(row.get(text_column, "")).strip()


def validate_rows(
    rows: list[dict],
    labels: LabelTable,
    text_column: str = "text",
    label_column: str = "label",
) -> list[str]:
    """返回问题列表；空列表表示通过。"""
    problems: list[str] = []
    seen: dict[str, int] = {}
    for i, row in enumerate(rows):
        text = row.get(text_column)
        label = row.get(label_column)
        if not isinstance(text, str) or not text.strip():
            problems.append(f"row {i}: missing or empty '{text_column}'")
        if not isinstance(label, str) or label not in labels:
            problems.append(f"row {i}: unknown '{label_column}'={label!r}")
        if isinstance(text, str):
            key = text_key(row, text_column)
            if key in seen:
                problems.append(f"row {i}: duplicate text of row {seen[key]}")
            else:
                seen[key] = i
    return problems


def check_rows(rows: list[dict], labels: LabelTable, source: str) -> None:
    """校验并在有问题时抛出带上下文的 SystemExit（脚本统一入口用）。"""
    problems = validate_rows(rows, labels)
    if problems:
        shown = "\n  ".join(problems[:MAX_REPORTED_PROBLEMS])
        raise SystemExit(f"{source}: {len(problems)} problem(s)\n  {shown}")


def label_distribution(rows: list[dict], label_column: str = "label") -> dict[str, int]:
    return dict(Counter(r[label_column] for r in rows))


def stratified_split(
    rows: list[dict],
    ratios: tuple[float, float, float] = (0.8, 0.1, 0.1),
    seed: int = 42,
) -> dict[str, list[dict]]:
    """按标签分层切分 train/dev/test；每类至少 1 条，不足时按比例取整。"""
    if sum(ratios) != 1.0:
        raise ValueError("ratios must sum to 1.0")
    rng = random.Random(seed)
    by_label: dict[str, list[dict]] = {}
    for row in rows:
        by_label.setdefault(row["label"], []).append(row)

    splits: dict[str, list[dict]] = {"train": [], "dev": [], "test": []}
    for items in by_label.values():
        items = items[:]
        rng.shuffle(items)
        n = len(items)
        n_dev = int(round(n * ratios[1]))
        n_test = int(round(n * ratios[2]))
        if n >= 3:
            n_dev = max(1, n_dev)
            n_test = max(1, n_test)
        n_train = n - n_dev - n_test
        if n_train < 1:
            n_train = 1
            n_dev = max(0, n - n_train - n_test)
        splits["train"].extend(items[:n_train])
        splits["dev"].extend(items[n_train : n_train + n_dev])
        splits["test"].extend(items[n_train + n_dev :])
    for name in splits:
        rng.shuffle(splits[name])
    return splits
