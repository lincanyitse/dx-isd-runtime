"""模型定义：预训练编码器 + 意图分类头。

首期为文本分类基线（意图识别）；槽位联合建模（SIG 多头）为后续里程碑，
见 docs/Agent意图接入设计.md 与 docs/意图识别项目企划 §4.3。
"""

from __future__ import annotations


def build_model(model_name: str, num_classes: int):
    """按预训练基座构建意图分类模型（需 transformers）。"""
    from transformers import AutoConfig, AutoModelForSequenceClassification

    config = AutoConfig.from_pretrained(model_name, num_labels=num_classes)
    return AutoModelForSequenceClassification.from_pretrained(model_name, config=config)
