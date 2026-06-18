"""Classification metrics for AMR experiments."""

from __future__ import annotations

from typing import Any, Sequence

import numpy as np
from sklearn.metrics import confusion_matrix as sklearn_confusion_matrix


def overall_accuracy(y_true: Sequence[int] | np.ndarray, y_pred: Sequence[int] | np.ndarray) -> float:
    y_true_arr = np.asarray(y_true)
    y_pred_arr = np.asarray(y_pred)
    if y_true_arr.shape != y_pred_arr.shape:
        raise ValueError("y_true and y_pred must have the same shape")
    if y_true_arr.size == 0:
        return 0.0
    return float(np.mean(y_true_arr == y_pred_arr))


def per_class_accuracy(
    y_true: Sequence[int] | np.ndarray,
    y_pred: Sequence[int] | np.ndarray,
    class_names: Sequence[str] | None = None,
) -> dict[str, float]:
    y_true_arr = np.asarray(y_true)
    y_pred_arr = np.asarray(y_pred)
    if y_true_arr.shape != y_pred_arr.shape:
        raise ValueError("y_true and y_pred must have the same shape")
    result: dict[str, float] = {}
    for label in np.unique(y_true_arr):
        mask = y_true_arr == label
        label_idx = int(label)
        name = class_names[label_idx] if class_names is not None and label_idx < len(class_names) else str(label_idx)
        result[name] = float(np.mean(y_pred_arr[mask] == y_true_arr[mask])) if np.any(mask) else 0.0
    return result


def confusion_matrix(
    y_true: Sequence[int] | np.ndarray,
    y_pred: Sequence[int] | np.ndarray,
    num_classes: int | None = None,
) -> np.ndarray:
    y_true_arr = np.asarray(y_true, dtype=np.int64)
    y_pred_arr = np.asarray(y_pred, dtype=np.int64)
    if num_classes is None:
        max_label = int(max(y_true_arr.max(initial=0), y_pred_arr.max(initial=0)))
        num_classes = max_label + 1
    return sklearn_confusion_matrix(y_true_arr, y_pred_arr, labels=list(range(int(num_classes))))


def attack_success_rate(
    y_true: Sequence[int] | np.ndarray,
    clean_pred: Sequence[int] | np.ndarray,
    adv_pred: Sequence[int] | np.ndarray,
) -> float:
    y_true_arr = np.asarray(y_true)
    clean_arr = np.asarray(clean_pred)
    adv_arr = np.asarray(adv_pred)
    clean_correct = clean_arr == y_true_arr
    denom = int(np.sum(clean_correct))
    if denom == 0:
        return 0.0
    return float(np.sum(clean_correct & (adv_arr != y_true_arr)) / denom)


def classification_summary(
    y_true: Sequence[int] | np.ndarray,
    y_pred: Sequence[int] | np.ndarray,
    *,
    class_names: Sequence[str] | None = None,
    num_classes: int | None = None,
) -> dict[str, Any]:
    return {
        "accuracy": overall_accuracy(y_true, y_pred),
        "per_class_accuracy": per_class_accuracy(y_true, y_pred, class_names),
        "confusion_matrix": confusion_matrix(y_true, y_pred, num_classes).tolist(),
    }


__all__ = [
    "attack_success_rate",
    "classification_summary",
    "confusion_matrix",
    "overall_accuracy",
    "per_class_accuracy",
]
