"""模型导出逻辑（包内可复用，供 train.py / export_model.py / embedded.py 共用）。"""

from __future__ import annotations

import json
import shutil
from pathlib import Path

from .labels import LabelTable
from .preprocessing import PreprocessConfig


def export_onnx(
    out_path: Path,
    model=None,
    tokenizer=None,
    model_dir: Path | None = None,
    max_length: int = 64,
) -> None:
    """导出 ONNX（可传入已加载的 model/tokenizer 避免重复加载权重）。"""
    import torch

    if model is None or tokenizer is None:
        from transformers import AutoModelForSequenceClassification, AutoTokenizer

        if model_dir is None:
            raise ValueError("model or model_dir is required")
        tokenizer = AutoTokenizer.from_pretrained(str(model_dir))
        model = AutoModelForSequenceClassification.from_pretrained(str(model_dir))
    model = model.to("cpu").eval()
    dummy = tokenizer(
        ["示例文本"],
        max_length=max_length,
        truncation=True,
        padding="max_length",
        return_tensors="pt",
    )
    torch.onnx.export(
        model,
        (dummy["input_ids"], dummy["attention_mask"], dummy["token_type_ids"]),
        str(out_path),
        input_names=["input_ids", "attention_mask", "token_type_ids"],
        output_names=["logits"],
        dynamic_axes={
            "input_ids": {0: "batch", 1: "seq"},
            "attention_mask": {0: "batch", 1: "seq"},
            "token_type_ids": {0: "batch", 1: "seq"},
            "logits": {0: "batch"},
        },
        opset_version=18,
        dynamo=True,
    )


def write_export_bundle(
    model_dir: Path,
    dst: Path,
    version: str,
    metrics: dict | None = None,
    onnx: bool = True,
    max_length: int = 64,
    model=None,
    tokenizer=None,
    tool_map: dict[str, str] | None = None,
) -> Path:
    """生成 Rust 推理服务可直接加载的导出目录（根目录 model.onnx + tokenizer + labels）。"""
    src = Path(model_dir)
    labels = LabelTable.from_file(src / "labels.json")
    raw_tools = {**labels.tools, **(tool_map or {})}
    merged_tools = {k: v for k, v in raw_tools.items() if k in labels and isinstance(v, str) and v}

    dst = Path(dst)
    if dst.exists():
        shutil.rmtree(dst)
    dst.mkdir(parents=True, exist_ok=True)

    for name in ("tokenizer.json", "tokenizer_config.json", "config.json"):
        p = src / name
        if p.exists():
            shutil.copy2(p, dst / name)
    LabelTable(labels.intents, merged_tools).save(dst / "labels.json")
    (dst / "preprocess.json").write_text(
        json.dumps(PreprocessConfig().to_dict(), ensure_ascii=False, indent=2), "utf-8"
    )
    if merged_tools:
        (dst / "tool_map.json").write_text(
            json.dumps(merged_tools, ensure_ascii=False, indent=2), "utf-8"
        )

    if onnx:
        export_onnx(
            dst / "model.onnx",
            model=model,
            tokenizer=tokenizer,
            model_dir=src,
            max_length=max_length,
        )

    manifest = {
        "version": version,
        "source_model_dir": str(src),
        "num_classes": len(labels),
        "intents": labels.intents,
        "onnx": onnx,
        "metrics": metrics,
    }
    if merged_tools:
        manifest["tool_map"] = merged_tools
    (dst / "manifest.json").write_text(json.dumps(manifest, ensure_ascii=False, indent=2), "utf-8")
    return dst
