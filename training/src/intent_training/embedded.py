"""pyo3 内嵌调用入口（供 Rust 单一程序进程内调用）。

收/发均为 JSON 字符串；异常统一捕获为 {"error": ...} 返回，不穿透解释器。
"""

from __future__ import annotations

import json
import os
import sys
import traceback
from pathlib import Path


def setup(
    training_src: str,
    hf_home: str,
    python_home: str,
    site_packages: str,
) -> str:
    """唯一的 Python 环境初始化入口（sys.path / dll 目录 / HF_HOME）。

    Rust 侧只负责在解释器初始化前设置 PYTHONHOME 环境变量，其余都在这里集中处理。
    """
    try:
        for extra in (training_src, site_packages, f"{python_home}/Lib" if python_home else ""):
            if extra and extra not in sys.path:
                sys.path.insert(0, extra)
        if os.name == "nt" and python_home and Path(python_home, "DLLs").exists():
            os.add_dll_directory(str(Path(python_home, "DLLs")))
        if hf_home:
            os.environ["HF_HOME"] = hf_home
        import torch  # noqa: F401

        return json.dumps({"ok": True, "torch": torch.__version__})
    except Exception as exc:  # noqa: BLE001
        return json.dumps(
            {"ok": False, "error": f"{exc}\n{traceback.format_exc()}"}, ensure_ascii=False
        )


def train_and_export(payload_json: str) -> str:
    """训练并导出 ONNX。

    payload（JSON）：samples [{"text","label"}]、labels [...]、export_dir、version 必填；
    可选 base_model / epochs / batch_size / lr / max_length / seed / export_onnx。
    """
    try:
        from intent_training.config import Config, apply_section_overrides
        from intent_training.labels import LabelTable
        from intent_training.runner import run_training

        p = json.loads(payload_json)
        labels = p["labels"]
        samples = p["samples"]
        out_dir = Path(p["export_dir"])
        version = p["version"]

        cfg = Config()
        apply_section_overrides(
            cfg,
            "model",
            {
                "name": p.get("base_model", cfg.model.name),
                "max_length": int(p.get("max_length", cfg.model.max_length)),
                "num_classes": len(labels),
            },
        )
        apply_section_overrides(
            cfg,
            "train",
            {
                "epochs": int(p.get("epochs", cfg.train.epochs)),
                "batch_size": int(p.get("batch_size", cfg.train.batch_size)),
                "learning_rate": float(p.get("lr", cfg.train.learning_rate)),
                "seed": int(p.get("seed", cfg.train.seed)),
            },
        )
        cfg.output.dir = str(out_dir / "runs")

        result = run_training(
            cfg,
            LabelTable(list(labels)),
            samples=samples,
            export_dir=out_dir,
            version=version,
            export_onnx=bool(p.get("export_onnx", True)),
            tool_map=p.get("tool_map"),
        )
        return json.dumps(result, ensure_ascii=False)
    except Exception as exc:  # noqa: BLE001
        return json.dumps(
            {"error": str(exc), "traceback": traceback.format_exc()}, ensure_ascii=False
        )
