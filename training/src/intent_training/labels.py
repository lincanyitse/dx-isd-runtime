"""标签表：intent_id ↔ 类别下标（顺序即模型输出类别下标）。"""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path


@dataclass(frozen=True)
class LabelTable:
    intents: list[str]
    tools: dict[str, str] = field(default_factory=dict)

    def __post_init__(self) -> None:
        if not self.intents:
            raise ValueError("label table must not be empty")
        if len(set(self.intents)) != len(self.intents):
            raise ValueError("label table contains duplicate intent ids")
        object.__setattr__(self, "_index", {intent: i for i, intent in enumerate(self.intents)})

    def __len__(self) -> int:
        return len(self.intents)

    def __contains__(self, intent: object) -> bool:
        return intent in self._index

    def to_id(self, intent: str) -> int:
        try:
            return self._index[intent]
        except KeyError as exc:
            raise KeyError(f"unknown intent '{intent}'") from exc

    def to_intent(self, idx: int) -> str:
        if not 0 <= idx < len(self.intents):
            raise IndexError(f"label index {idx} out of range")
        return self.intents[idx]

    @classmethod
    def from_file(cls, path: str | Path) -> LabelTable:
        data = json.loads(Path(path).read_text("utf-8"))
        entities = data.get("intents") if isinstance(data, dict) else data
        if not isinstance(entities, list):
            raise ValueError(f"invalid label table at {path}")
        intents = [e["id"] if isinstance(e, dict) else e for e in entities]
        tools = {
            e["id"]: e["tool"]
            for e in entities
            if isinstance(e, dict) and isinstance(e.get("tool"), str) and e["tool"]
        }
        return cls(intents, tools)

    def to_dict(self) -> dict:
        items: list[dict] = []
        for intent in self.intents:
            entry: dict = {"id": intent}
            if self.tools.get(intent):
                entry["tool"] = self.tools[intent]
            items.append(entry)
        return {"version": "1", "intents": items}

    def save(self, path: str | Path) -> None:
        Path(path).write_text(json.dumps(self.to_dict(), ensure_ascii=False, indent=2), "utf-8")
