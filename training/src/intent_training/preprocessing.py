"""文本预处理。

与在线推理服务（inference/src/preprocess.rs）必须保持同一份规则：
NFKC 归一化 → 去 emoji → 小写 → 压缩空白 → 占位符替换，
占位符顺序 phone → url → order_id → amount。
规则以 JSON 配置导出（preprocess.json），两侧都从配置读取。
"""

from __future__ import annotations

import re
import unicodedata
from dataclasses import asdict, dataclass, field

DEFAULT_PLACEHOLDERS: dict[str, str] = {
    "phone": r"(?<!\d)1[3-9]\d{9}(?!\d)",
    "url": r"https?://[^\s\u4e00-\u9fff]+",
    "order_id": r"(?<![0-9A-Za-z])[A-Za-z]{0,3}(?!1[3-9]\d{9}(?!\d))\d{10,}(?![0-9A-Za-z])",
    "amount": r"\d+(?:\.\d+)?\s*元",
}

_DEFAULT_EMOJI = re.compile("[\U0001f300-\U0001faff\u2600-\u27bf\ufe0f]", flags=re.UNICODE)
_WHITESPACE = re.compile(r"\s+")


@dataclass(frozen=True)
class PreprocessConfig:
    """序列化到 preprocess.json 的预处理配置。"""

    lowercase: bool = True
    normalize_fullwidth: bool = True
    collapse_whitespace: bool = True
    strip_emoji: bool = True
    placeholders: dict[str, str] = field(default_factory=lambda: dict(DEFAULT_PLACEHOLDERS))

    def to_dict(self) -> dict:
        return asdict(self)

    @classmethod
    def from_dict(cls, data: dict) -> PreprocessConfig:
        return cls(**data)


_DEFAULT: PreprocessConfig | None = None


def default_config() -> PreprocessConfig:
    """进程级默认配置（不可变，可安全共享，避免每次调用重建）。"""
    global _DEFAULT
    if _DEFAULT is None:
        _DEFAULT = PreprocessConfig()
    return _DEFAULT


def normalize(text: str, cfg: PreprocessConfig | None = None) -> str:
    cfg = cfg or default_config()
    if cfg.normalize_fullwidth:
        text = unicodedata.normalize("NFKC", text)
    if cfg.strip_emoji:
        text = _DEFAULT_EMOJI.sub("", text)
    if cfg.lowercase:
        text = text.lower()
    if cfg.collapse_whitespace:
        text = _WHITESPACE.sub(" ", text).strip()
    return text


def apply_placeholders(text: str, cfg: PreprocessConfig | None = None) -> str:
    cfg = cfg or default_config()
    for token, pattern in cfg.placeholders.items():
        text = re.sub(pattern, f"<{token}>", text)
    return text


def preprocess(text: str, cfg: PreprocessConfig | None = None) -> str:
    """归一化 → 占位符替换。训练与推理共用这一顺序。"""
    return apply_placeholders(normalize(text, cfg), cfg)
