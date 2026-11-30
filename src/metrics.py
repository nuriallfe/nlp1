"""Shared PAWS classification metrics with explicit invalid-response handling."""
from __future__ import annotations
import numpy as np
from sklearn.metrics import accuracy_score, confusion_matrix, f1_score, precision_recall_fscore_support


def classification_metrics(true: list[int], pred: list[int]) -> dict:
    y = np.asarray(true, dtype=int)
    p = np.asarray(pred, dtype=int)
    if len(y) != len(p) or not len(y):
        raise ValueError("nonempty and equal-length targets and predictions required")
    if set(np.unique(y)) - {0, 1}:
        raise ValueError("gold labels must be 0 or 1")
    if set(np.unique(p)) - {-1, 0, 1}:
        raise ValueError("predictions must be -1, 0 or 1")
    # Invalid generations count as WRONG in headline metrics; zero_division is explicit.
    precision, recall, f1, _ = precision_recall_fscore_support(
        y, p, labels=[0, 1], zero_division=0)
    valid = p >= 0
    return {
        "n": int(len(y)), "invalid_count": int((~valid).sum()),
        "invalid_rate": float((~valid).mean()),
        "accuracy": float(accuracy_score(y, p)),
        "macro_f1": float(f1_score(y, p, average="macro", labels=[0, 1], zero_division=0)),
        "class0_precision": float(precision[0]), "class0_recall": float(recall[0]),
        "class0_f1": float(f1[0]), "class1_precision": float(precision[1]),
        "class1_recall": float(recall[1]), "class1_f1": float(f1[1]),
        "confusion_0_1_invalid": [[int(((y == yy) & (p == pp)).sum()) for pp in [0, 1, -1]] for yy in [0, 1]],
        "accuracy_valid_only": float(accuracy_score(y[valid], p[valid])) if valid.any() else None,
    }
