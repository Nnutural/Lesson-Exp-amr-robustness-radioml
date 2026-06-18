from __future__ import annotations

import numpy as np
import torch

from amr_robustness.metrics import (
    accuracy_by_snr,
    attack_success_rate,
    compute_evm,
    compute_psd,
    confusion_matrix,
    overall_accuracy,
    per_class_accuracy,
)


def test_classification_metrics() -> None:
    y_true = np.array([0, 0, 1, 1, 2])
    clean = np.array([0, 0, 1, 0, 2])
    adv = np.array([1, 0, 2, 0, 2])
    assert overall_accuracy(y_true, clean) == 0.8
    assert per_class_accuracy(y_true, clean, ["a", "b", "c"])["a"] == 1.0
    assert confusion_matrix(y_true, clean, num_classes=3).shape == (3, 3)
    assert attack_success_rate(y_true, clean, adv) == 0.5


def test_accuracy_by_snr() -> None:
    rows = accuracy_by_snr([0, 1, 1, 0], [0, 0, 1, 1], [-2, -2, 4, 4])
    assert rows == [
        {"snr": -2, "accuracy": 0.5, "num_examples": 2},
        {"snr": 4, "accuracy": 0.5, "num_examples": 2},
    ]


def test_evm_non_negative_and_psd_shape() -> None:
    clean = torch.ones(3, 2, 64)
    adv = clean + 0.01 * torch.randn_like(clean)
    evm = compute_evm(clean, adv)
    psd = compute_psd(clean)
    assert evm >= 0.0
    assert psd.shape == (3, 64)
    assert np.isfinite(psd).all()
