"""Gaussian noise augmentation and inference smoothing."""

from __future__ import annotations

import torch
from torch import Tensor, nn


def add_gaussian_noise(x: Tensor, sigma: float, *, generator: torch.Generator | None = None) -> Tensor:
    if sigma <= 0:
        return x
    noise = torch.randn(x.shape, device=x.device, dtype=x.dtype, generator=generator) * float(sigma)
    return torch.nan_to_num(x + noise, nan=0.0, posinf=0.0, neginf=0.0)


@torch.no_grad()
def predict_with_smoothing(
    model: nn.Module,
    x: Tensor,
    *,
    sigma: float = 0.01,
    n_samples: int = 5,
) -> Tensor:
    """Average logits over Gaussian-noised copies at inference time."""

    if n_samples <= 0:
        raise ValueError("n_samples must be positive")
    was_training = model.training
    model.eval()
    logits_sum = None
    for _ in range(n_samples):
        logits = model(add_gaussian_noise(x, sigma))
        logits_sum = logits if logits_sum is None else logits_sum + logits
    if was_training:
        model.train()
    return logits_sum / float(n_samples)


__all__ = ["add_gaussian_noise", "predict_with_smoothing"]
