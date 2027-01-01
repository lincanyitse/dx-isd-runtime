"""训练主流程：供 scripts/train.py 与 embedded.py 共用。"""

from __future__ import annotations

import json
from pathlib import Path

from .config import Config
from .data import check_rows, read_jsonl, stratified_split
from .evaluation import evaluate_model
from .labels import LabelTable
from .preprocessing import PreprocessConfig, preprocess


def _load_rows_file(path: Path, labels: LabelTable) -> list[dict]:
    rows = read_jsonl(path)
    check_rows(rows, labels, str(path))
    return rows


def run_training(
    cfg: Config,
    labels: LabelTable,
    samples: list[dict] | None = None,
    export_dir: str | Path = "exports",
    version: str = "intent-latest",
    export_onnx: bool = True,
    tool_map: dict[str, str] | None = None,
) -> dict:
    """训练 + 测试集评估 + 导出 ONNX 到 export_dir/version。

    samples：可选的内存样本 [{"text", "label"}]（直接用内存数据构建 Dataset，不写盘）；
    为 None 时从 cfg.data 指定的文件读取。测试集读取 <train 同目录>/test.jsonl（若存在）。
    """
    import torch
    from transformers import (
        AutoTokenizer,
        DataCollatorWithPadding,
        Trainer,
        TrainingArguments,
    )

    from .export import write_export_bundle
    from .model import build_model
    from .trainer import encode_dataset, new_run_dir, set_seed, write_run_meta

    set_seed(cfg.train.seed)
    cfg.model.num_classes = len(labels)

    run_dir = new_run_dir(Path(cfg.output.dir), cfg)
    cfg.save(run_dir / "config.yaml")
    write_run_meta(run_dir, cfg, {"labels": labels.intents})

    if samples is not None:
        splits = stratified_split(samples, seed=cfg.train.seed)
        train_rows = splits["train"]
        dev_rows = splits["dev"]
        test_rows = splits["test"]
        # 只在校验后统一预处理一次
        for part in (train_rows, dev_rows, test_rows):
            check_rows(part, labels, "samples")
    else:
        train_rows = _load_rows_file(Path(cfg.data.train_path), labels)
        dev_rows = _load_rows_file(Path(cfg.data.dev_path), labels)
        test_file = Path(cfg.data.train_path).with_name("test.jsonl")
        test_rows = _load_rows_file(test_file, labels) if test_file.exists() else []

    def encode(rows: list[dict]):
        texts = [{"text": preprocess(r["text"]), "label": r["label"]} for r in rows]
        return encode_dataset(texts, tokenizer, cfg.model.max_length, labels)

    tokenizer = AutoTokenizer.from_pretrained(cfg.model.name)
    train_ds = encode(train_rows)
    dev_ds = encode(dev_rows)

    model = build_model(cfg.model.name, len(labels))

    args = TrainingArguments(
        output_dir=str(run_dir / "checkpoints"),
        num_train_epochs=cfg.train.epochs,
        per_device_train_batch_size=cfg.train.batch_size,
        per_device_eval_batch_size=cfg.train.eval_batch_size,
        learning_rate=cfg.train.learning_rate,
        weight_decay=cfg.train.weight_decay,
        warmup_steps=cfg.train.warmup_steps,
        max_grad_norm=cfg.train.max_grad_norm,
        gradient_accumulation_steps=cfg.train.gradient_accumulation_steps,
        fp16=cfg.train.fp16 and torch.cuda.is_available(),
        eval_strategy="epoch",
        save_strategy="epoch",
        load_best_model_at_end=True,
        metric_for_best_model=cfg.train.metric_for_best_model,
        greater_is_better=True,
        seed=cfg.train.seed,
        logging_strategy="steps",
        logging_steps=20,
        report_to=[],
        save_total_limit=2,
        save_only_model=True,
        dataloader_pin_memory=False,
    )

    from .metrics import classification_metrics

    def compute_metrics(eval_pred) -> dict:
        return classification_metrics(
            eval_pred.predictions, eval_pred.label_ids, tuple(labels.intents)
        )

    trainer = Trainer(
        model=model,
        args=args,
        train_dataset=train_ds,
        eval_dataset=dev_ds,
        processing_class=tokenizer,
        data_collator=DataCollatorWithPadding(tokenizer),
        compute_metrics=compute_metrics,
    )
    trainer.train()

    # 保存一份 HF 模型目录（保留实验记录与 labels.json），用于本地调试
    saved_model_dir = run_dir / "model"
    trainer.save_model(str(saved_model_dir))
    labels.save(saved_model_dir / "labels.json")
    (saved_model_dir / "preprocess.json").write_text(
        json.dumps(PreprocessConfig().to_dict(), ensure_ascii=False, indent=2), "utf-8"
    )

    eval_out = trainer.evaluate()
    metrics = {k: float(v) for k, v in eval_out.items() if isinstance(v, (int, float))}
    (run_dir / "metrics.json").write_text(
        json.dumps(metrics, ensure_ascii=False, indent=2), "utf-8"
    )

    # 复用内存中的 trainer.model / tokenizer 做测试评估与 ONNX 导出，避免重复加载大权重
    eval_test = (
        evaluate_model(trainer.model, tokenizer, test_rows, labels, max_length=cfg.model.max_length)
        if test_rows
        else {}
    )

    out_bundle = write_export_bundle(
        saved_model_dir,
        Path(export_dir) / version,
        version,
        metrics={**metrics, "eval_test": eval_test},
        onnx=export_onnx,
        max_length=cfg.model.max_length,
        model=trainer.model,
        tokenizer=tokenizer,
        tool_map=tool_map,
    )
    return {
        "version": version,
        "model_dir": str(out_bundle.resolve()),
        "run_dir": str(run_dir.resolve()),
        "metrics": metrics,
        "eval_test": eval_test,
    }


def trainer_args_preprocess_cfg() -> dict:
    from .preprocessing import PreprocessConfig

    return PreprocessConfig().to_dict()
