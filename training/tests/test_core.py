"""核心逻辑测试（不依赖 torch / numpy）：labels / data / preprocessing / config。"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from intent_training.config import Config, load_config  # noqa: E402
from intent_training.data import (  # noqa: E402
    check_rows,
    label_distribution,
    read_jsonl,
    stratified_split,
    text_key,
    validate_rows,
    write_jsonl,
)
from intent_training.labels import LabelTable  # noqa: E402
from intent_training.preprocessing import normalize, preprocess  # noqa: E402

LABELS = LabelTable(["order.refund", "order.track", "order.cancel", "fallback.unknown"])


def test_label_table_roundtrip(tmp_path):
    path = tmp_path / "labels.json"
    LABELS.save(path)
    loaded = LabelTable.from_file(path)
    assert loaded.intents == LABELS.intents
    assert loaded.to_id("order.track") == 1
    assert loaded.to_intent(1) == "order.track"
    with pytest.raises(KeyError):
        loaded.to_id("nope")


def test_label_table_rejects_duplicates():
    with pytest.raises(ValueError):
        LabelTable(["a", "a"])


def test_normalize_fullwidth_and_case():
    assert normalize("ＡＢＣ　１２３") == "abc 123"
    assert normalize("  你好  世界  ") == "你好 世界"


def test_placeholders():
    out = preprocess("我的订单号 20261231001234，手机号 13812345678，金额 99元")
    assert "<order_id>" in out
    assert "<phone>" in out
    assert "<amount>" in out


def test_preprocess_idempotent():
    once = preprocess("请帮我退掉订单 20261231001234")
    assert preprocess(once) == once


def test_validate_rows_reports_problems():
    rows = [
        {"text": "你好", "label": "order.refund"},
        {"text": "", "label": "order.refund"},
        {"text": "再见", "label": "unknown.intent"},
        {"text": "你好", "label": "order.refund"},
    ]
    problems = validate_rows(rows, LABELS)
    assert any("empty" in p for p in problems)
    assert any("unknown" in p for p in problems)
    assert any("duplicate" in p for p in problems)


def test_check_rows_raises_with_context():
    rows = [{"text": "再见", "label": "unknown.intent"}]
    with pytest.raises(SystemExit) as exc:
        check_rows(rows, LABELS, "demo.jsonl")
    assert "demo.jsonl" in str(exc.value)
    check_rows([{"text": "我想退款", "label": "order.refund"}], LABELS, "ok.jsonl")


def test_text_key_strips():
    assert text_key({"text": "  你好  "}) == "你好"
    assert text_key({}) == ""


def test_label_table_membership():
    assert "order.refund" in LABELS
    assert "nope" not in LABELS


def test_validate_rows_accepts_clean_rows():
    rows = [{"text": "我想退款", "label": "order.refund"}]
    assert validate_rows(rows, LABELS) == []


def test_stratified_split_keeps_all_rows_and_labels():
    rows = [{"text": f"t{i}", "label": lbl} for i, lbl in enumerate(LABELS.intents * 10)]
    splits = stratified_split(rows, seed=7)
    assert sum(len(v) for v in splits.values()) == len(rows)
    for name in ("train", "dev", "test"):
        assert splits[name], f"{name} must not be empty"
        assert set(label_distribution(splits[name])) <= set(LABELS.intents)


def test_jsonl_roundtrip(tmp_path):
    path = tmp_path / "x.jsonl"
    rows = [{"text": "a", "label": "order.refund"}, {"text": "b", "label": "order.track"}]
    write_jsonl(path, rows)
    assert read_jsonl(path) == rows


def test_config_load_and_overrides(tmp_path):
    cfg_file = tmp_path / "c.yaml"
    cfg_file.write_text("train:\n  epochs: 2\nmodel:\n  max_length: 32\n", "utf-8")
    cfg = load_config(cfg_file, ["train.epochs=5", "model.max_length=128"])
    assert isinstance(cfg, Config)
    assert cfg.train.epochs == 5
    assert cfg.model.max_length == 128
    assert cfg.train.batch_size == 32  # 默认值


def test_config_unknown_key_rejected(tmp_path):
    cfg_file = tmp_path / "c.yaml"
    cfg_file.write_text("train:\n  nope: 1\n", "utf-8")
    with pytest.raises(ValueError):
        load_config(cfg_file)


def test_config_snapshot_roundtrip(tmp_path):
    cfg = Config()
    path = tmp_path / "snap.yaml"
    cfg.save(path)
    assert "model" in path.read_text("utf-8")
    assert json.loads(json.dumps(cfg.to_dict()))["train"]["epochs"] == cfg.train.epochs


def test_label_table_tool_mapping(tmp_path):
    label_file = tmp_path / "labels.json"
    label_file.write_text(
        json.dumps(
            {
                "intents": [
                    {"id": "weather.query", "tool": "query_weather"},
                    {"id": "time.query"},
                    "chat.exit",
                ]
            }
        ),
        "utf-8",
    )
    table = LabelTable.from_file(label_file)
    assert table.intents == ["weather.query", "time.query", "chat.exit"]
    assert table.tools == {"weather.query": "query_weather"}
    reloaded_path = tmp_path / "labels_reloaded.json"
    table.save(reloaded_path)
    assert LabelTable.from_file(reloaded_path).tools == {"weather.query": "query_weather"}


def test_write_export_bundle_writes_tool_map(tmp_path):
    from intent_training.export import write_export_bundle

    src = tmp_path / "src_model"
    src.mkdir()
    LabelTable(["weather.query", "fallback.unknown"], {"weather.query": "weather_api"}).save(
        src / "labels.json"
    )
    (src / "tokenizer.json").write_text("{}", "utf-8")

    dst = write_export_bundle(
        src,
        tmp_path / "out",
        "v-tool-1",
        onnx=False,
        tool_map={"fallback.unknown": "fallback_api"},
    )
    tool_map = json.loads((dst / "tool_map.json").read_text("utf-8"))
    assert tool_map == {"weather.query": "weather_api", "fallback.unknown": "fallback_api"}
    manifest = json.loads((dst / "manifest.json").read_text("utf-8"))
    assert manifest["version"] == "v-tool-1"
    assert manifest["tool_map"] == tool_map
    assert LabelTable.from_file(dst / "labels.json").tools == tool_map


def test_resolve_input_names_adapts_to_forward_signature():
    from intent_training.export import resolve_input_names

    class FakeBert:
        def forward(self, input_ids=None, attention_mask=None, token_type_ids=None):
            return None

    class FakeDistilBert:
        def forward(self, input_ids=None, attention_mask=None):
            return None

    assert resolve_input_names(FakeBert()) == [
        "input_ids",
        "attention_mask",
        "token_type_ids",
    ]
    assert resolve_input_names(FakeDistilBert()) == ["input_ids", "attention_mask"]
