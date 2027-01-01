"""评估与推理辅助：在内存模型或导出目录上计算指标（供 runner / evaluate.py 共用）。"""

from __future__ import annotations

import json
from pathlib import Path

from .labels import LabelTable
from .metrics import classification_metrics
from .preprocessing import PreprocessConfig, preprocess


def evaluate_model(
    model,
    tokenizer,
    rows: list[dict],
    labels: LabelTable,
    max_length: int = 64,
    batch_size: int = 64,
    preprocess_cfg: PreprocessConfig | None = None,
) -> dict:
    """对预加载模型在 rows（原始 text/label）上计算指标；只负责预处理一次。"""
    import numpy as np
    import torch

    cfg = preprocess_cfg or PreprocessConfig()
    texts = [preprocess(r["text"], cfg) for r in rows]
    y_true = [labels.to_id(r["label"]) for r in rows]

    model.eval()
    device = "cuda" if torch.cuda.is_available() else "cpu"
    model.to(device)
    chunks = []
    with torch.no_grad():
        for i in range(0, len(texts), batch_size):
            batch = tokenizer(
                texts[i : i + batch_size],
                truncation=True,
                max_length=max_length,
                padding=True,
                return_tensors="pt",
            ).to(device)
            chunks.append(model(**batch).logits.cpu().numpy())
    logits = np.concatenate(chunks, axis=0) if chunks else np.zeros((0, len(labels)))
    return classification_metrics(logits, y_true, tuple(labels.intents))


def evaluate_saved_model(
    model_dir: str | Path,
    rows: list[dict],
    batch_size: int = 64,
    default_max_length: int = 64,
) -> dict:
    """加载已保存模型评估（读其 labels.json / preprocess.json / config.yaml）。"""
    import yaml
    from transformers import AutoModelForSequenceClassification, AutoTokenizer

    model_dir = Path(model_dir)
    labels = LabelTable.from_file(model_dir / "labels.json")
    cfg_path = model_dir.parent / "config.yaml"
    max_length = default_max_length
    if cfg_path.exists():
        raw = yaml.safe_load(cfg_path.read_text("utf-8")) or {}
        v = (raw.get("model") or {}).get("max_length")
        if isinstance(v, int):
            max_length = v
    pp_path = model_dir / "preprocess.json"
    pp = (
        PreprocessConfig.from_dict(json.loads(pp_path.read_text("utf-8")))
        if pp_path.exists()
        else PreprocessConfig()
    )
    model = AutoModelForSequenceClassification.from_pretrained(str(model_dir))
    tokenizer = AutoTokenizer.from_pretrained(str(model_dir))
    return evaluate_model(model, tokenizer, rows, labels, max_length, batch_size, pp)
