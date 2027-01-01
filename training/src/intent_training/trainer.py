"""训练辅助：实验目录、随机种子、数据集编码、运行元数据。

核心逻辑放在函数里，脚本 scripts/train.py 只负责命令行解析。
"""

from __future__ import annotations

import hashlib
import json
import random
from datetime import datetime
from pathlib import Path

from .config import Config


def new_run_dir(output_dir: str | Path, cfg: Config) -> Path:
    """experiments/<时间戳>_<配置摘要>/"""
    digest = hashlib.sha1(json.dumps(cfg.to_dict(), sort_keys=True).encode()).hexdigest()[:8]
    stamp = datetime.now().strftime("%Y%m%d-%H%M%S")
    run_dir = Path(output_dir) / f"{stamp}_{digest}"
    run_dir.mkdir(parents=True, exist_ok=True)
    return run_dir


def set_seed(seed: int) -> None:
    import numpy as np
    import torch

    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def encode_dataset(rows: list[dict], tokenizer, max_length: int, labels):
    """文本 + 标签 → datasets.Dataset（tokenizer 输出 + labels 类别下标）。

    Trainer 需要 Dataset（按索引取样本），直接传 dict 会拿到空 batch。
    """
    from datasets import Dataset

    texts = [r["text"] for r in rows]
    enc = tokenizer(
        texts,
        truncation=True,
        max_length=max_length,
        padding=False,
        return_attention_mask=True,
    )
    enc["labels"] = [labels.to_id(r["label"]) for r in rows]
    return Dataset.from_dict(enc)


def write_run_meta(run_dir: Path, cfg: Config, extra: dict) -> None:
    meta = {
        "created_at": datetime.now().isoformat(timespec="seconds"),
        "config": cfg.to_dict(),
        **extra,
    }
    (run_dir / "run_meta.json").write_text(json.dumps(meta, ensure_ascii=False, indent=2), "utf-8")
