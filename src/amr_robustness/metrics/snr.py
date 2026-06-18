"""SNR-aware metrics."""

from __future__ import annotations

from typing import Sequence

import numpy as np


def accuracy_by_snr(
    y_true: Sequence[int] | np.ndarray,
    y_pred: Sequence[int] | np.ndarray,
    snrs: Sequence[int] | np.ndarray,
) -> list[dict[str, float | int]]:
    y_true_arr = np.asarray(y_true)
    y_pred_arr = np.asarray(y_pred)
    snr_arr = np.asarray(snrs)
    if y_true_arr.shape != y_pred_arr.shape or y_true_arr.shape != snr_arr.shape:
        raise ValueError("y_true, y_pred, and snrs must have the same shape")

    rows: list[dict[str, float | int]] = []
    for snr in sorted(np.unique(snr_arr).tolist()):
        mask = snr_arr == snr
        count = int(np.sum(mask))
        acc = float(np.mean(y_true_arr[mask] == y_pred_arr[mask])) if count else 0.0
        rows.append({"snr": int(snr), "accuracy": acc, "num_examples": count})
    return rows


def robust_accuracy_by_snr(
    y_true: Sequence[int] | np.ndarray,
    y_pred: Sequence[int] | np.ndarray,
    snrs: Sequence[int] | np.ndarray,
    *,
    attack: str,
    spr_db: float | None = None,
) -> list[dict[str, float | int | str]]:
    rows = accuracy_by_snr(y_true, y_pred, snrs)
    for row in rows:
        row["attack"] = attack
        if spr_db is not None:
            row["spr_db"] = float(spr_db)
    return rows


__all__ = ["accuracy_by_snr", "robust_accuracy_by_snr"]
