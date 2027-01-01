"""训练配置：dataclass 结构 + YAML 加载 + 命令行覆盖。"""

from __future__ import annotations

from dataclasses import dataclass, field, fields
from pathlib import Path
from typing import Any

import yaml


@dataclass
class ModelConfig:
    name: str = "bert-base-chinese"
    max_length: int = 64
    num_classes: int = 0  # 0 表示从标签表推断


@dataclass
class TrainConfig:
    epochs: int = 3
    batch_size: int = 32
    eval_batch_size: int = 64
    learning_rate: float = 3e-5
    weight_decay: float = 0.01
    warmup_steps: int = 10
    seed: int = 42
    fp16: bool = False
    gradient_accumulation_steps: int = 1
    max_grad_norm: float = 1.0
    metric_for_best_model: str = "macro_f1"


@dataclass
class DataConfig:
    train_path: str = "data/processed/train.jsonl"
    dev_path: str = "data/processed/dev.jsonl"
    labels_path: str = "data/labels.json"
    text_column: str = "text"
    label_column: str = "label"


@dataclass
class OutputConfig:
    dir: str = "experiments"


@dataclass
class Config:
    model: ModelConfig = field(default_factory=ModelConfig)
    train: TrainConfig = field(default_factory=TrainConfig)
    data: DataConfig = field(default_factory=DataConfig)
    output: OutputConfig = field(default_factory=OutputConfig)

    def to_dict(self) -> dict[str, Any]:
        return {
            "model": self.model.__dict__,
            "train": self.train.__dict__,
            "data": self.data.__dict__,
            "output": self.output.__dict__,
        }

    def save(self, path: Path) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(
            yaml.safe_dump(self.to_dict(), allow_unicode=True, sort_keys=False), "utf-8"
        )


def apply_section_overrides(cfg: Config, section_name: str, values: dict[str, Any]) -> None:
    """按字段名更新指定 section（拒绝未知字段）。供 load_config 与 embedded 共用。"""
    _apply_overrides(getattr(cfg, section_name), values)


def _apply_overrides(section: Any, values: dict[str, Any]) -> None:
    known = {f.name for f in fields(section)}
    for key, value in values.items():
        if key not in known:
            raise ValueError(f"unknown config key '{key}' in section {type(section).__name__}")
        setattr(section, key, value)


def load_config(path: str | Path, overrides: list[str] | None = None) -> Config:
    """从 YAML 加载配置；overrides 形如 ``train.epochs=5``。"""
    raw = yaml.safe_load(Path(path).read_text("utf-8")) or {}
    cfg = Config()
    for section_name in ("model", "train", "data", "output"):
        apply_section_overrides(cfg, section_name, raw.get(section_name, {}))
    for item in overrides or []:
        key, _, value = item.partition("=")
        if not value:
            raise ValueError(f"override must be key=value, got '{item}'")
        section_name, _, field_name = key.partition(".")
        if not field_name:
            raise ValueError(f"override must be section.field=value, got '{item}'")
        _apply_overrides(getattr(cfg, section_name), {field_name: yaml.safe_load(value)})
    return cfg
