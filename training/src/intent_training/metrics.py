"""分类指标：Macro-F1、逐类报告、混淆矩阵、Top-K 命中率、ECE。"""

from __future__ import annotations

from collections.abc import Sequence


def _softmax(logits):
    import numpy as np

    z = logits - logits.max(axis=1, keepdims=True)
    exp = np.exp(z)
    return exp / exp.sum(axis=1, keepdims=True)


def top_k_accuracy(probs, y_true: Sequence[int], k: int) -> float:
    """Top-K 命中率：真实标签是否出现在分数最高的 K 个预测中。"""
    import numpy as np

    k = min(k, probs.shape[1])
    top_k = np.argpartition(-probs, k - 1, axis=1)[:, :k]
    return float(np.mean([int(t) in top_k[i] for i, t in enumerate(y_true)]))


def ece(probs, y_true: Sequence[int], n_bins: int = 15) -> float:
    """Expected Calibration Error（按最大置信度分箱）。"""
    import numpy as np

    conf = probs.max(axis=1)
    pred = probs.argmax(axis=1)
    correct = (pred == np.asarray(y_true)).astype(float)
    bins = np.linspace(0.0, 1.0, n_bins + 1)
    total = len(conf)
    err = 0.0
    for lo, hi in zip(bins[:-1], bins[1:], strict=True):
        mask = (conf > lo) & (conf <= hi)
        if mask.any():
            err += mask.sum() / total * abs(correct[mask].mean() - conf[mask].mean())
    return float(err)


def classification_metrics(
    logits,
    y_true: Sequence[int],
    intents: Sequence[str],
) -> dict:
    """全部指标；logits 为 [N, C] 原始分数（numpy 数组）。"""
    from sklearn.metrics import classification_report, confusion_matrix

    probs = _softmax(logits)
    y_pred = probs.argmax(axis=1)
    target_names = list(intents)
    labels = list(range(len(target_names)))
    report = classification_report(
        y_true,
        y_pred,
        labels=labels,
        target_names=target_names,
        zero_division=0,
        output_dict=True,
    )
    return {
        "accuracy": float(report["accuracy"]),
        "macro_f1": float(report["macro avg"]["f1-score"]),
        # 单标签多分类下 micro-F1 与 accuracy 恒等，不再重复计算
        "micro_f1": float(report["accuracy"]),
        "top3_accuracy": top_k_accuracy(probs, y_true, 3),
        "ece": ece(probs, y_true),
        "per_class": {
            name: {k: float(v) for k, v in report[name].items()}
            for name in target_names
            if name in report
        },
        "confusion_matrix": confusion_matrix(y_true, y_pred, labels=labels).tolist(),
    }
