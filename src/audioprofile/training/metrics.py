"""Evaluation metrics, dependency-free (numpy only)."""
from __future__ import annotations

import numpy as np


def accuracy(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    return float((y_true == y_pred).mean()) if len(y_true) else 0.0


def per_class_f1(y_true: np.ndarray, y_pred: np.ndarray, n_classes: int) -> np.ndarray:
    f1s = np.zeros(n_classes)
    for c in range(n_classes):
        tp = np.sum((y_pred == c) & (y_true == c))
        fp = np.sum((y_pred == c) & (y_true != c))
        fn = np.sum((y_pred != c) & (y_true == c))
        denom = 2 * tp + fp + fn
        f1s[c] = 2 * tp / denom if denom > 0 else 0.0
    return f1s


def macro_f1(y_true: np.ndarray, y_pred: np.ndarray, n_classes: int) -> float:
    return float(per_class_f1(y_true, y_pred, n_classes).mean())


def confusion_matrix(y_true: np.ndarray, y_pred: np.ndarray, n_classes: int) -> np.ndarray:
    cm = np.zeros((n_classes, n_classes), dtype=int)
    for t, p in zip(y_true, y_pred):
        cm[t, p] += 1
    return cm


def eer(y_true: np.ndarray, scores: np.ndarray) -> float:
    """Equal error rate for binary tasks (1 = positive class score)."""
    order = np.argsort(scores)[::-1]
    y = y_true[order]
    n_pos, n_neg = y.sum(), len(y) - y.sum()
    if n_pos == 0 or n_neg == 0:
        return 0.0
    tps = np.cumsum(y)
    fps = np.cumsum(1 - y)
    fnr = 1 - tps / n_pos
    fpr = fps / n_neg
    idx = np.nanargmin(np.abs(fnr - fpr))
    return float((fnr[idx] + fpr[idx]) / 2)


def multilabel_f1(y_true: np.ndarray, y_prob: np.ndarray, threshold: float = 0.5) -> dict:
    """Macro/micro F1 for [N, C] multi-label arrays."""
    y_pred = (y_prob >= threshold).astype(int)
    per_label = []
    tp_all = fp_all = fn_all = 0
    for c in range(y_true.shape[1]):
        tp = np.sum((y_pred[:, c] == 1) & (y_true[:, c] == 1))
        fp = np.sum((y_pred[:, c] == 1) & (y_true[:, c] == 0))
        fn = np.sum((y_pred[:, c] == 0) & (y_true[:, c] == 1))
        denom = 2 * tp + fp + fn
        per_label.append(2 * tp / denom if denom > 0 else 0.0)
        tp_all, fp_all, fn_all = tp_all + tp, fp_all + fp, fn_all + fn
    micro_denom = 2 * tp_all + fp_all + fn_all
    return {
        "macro_f1": float(np.mean(per_label)),
        "micro_f1": float(2 * tp_all / micro_denom) if micro_denom > 0 else 0.0,
        "per_label_f1": [float(x) for x in per_label],
    }


def false_cutoff_rate(y_true: np.ndarray, y_pred: np.ndarray, continue_idx: int = 1) -> float:
    """Endpointing's worst failure: predicting FINISHED while the caller continues."""
    mask = y_true == continue_idx
    if mask.sum() == 0:
        return 0.0
    return float((y_pred[mask] != continue_idx).mean())
