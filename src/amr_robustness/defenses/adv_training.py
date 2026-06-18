"""Adversarial training helpers."""

from __future__ import annotations

from typing import Any

import torch
from torch import Tensor, nn

from amr_robustness.attacks import fgsm_attack


def fgsm_adversarial_training_loss(
    model: nn.Module,
    x: Tensor,
    y: Tensor,
    loss_fn: nn.Module,
    *,
    adv_spr_db: float = 15.0,
    adv_weight: float = 1.0,
) -> tuple[Tensor, dict[str, float]]:
    """Compute clean + FGSM adversarial training loss for one batch."""

    logits_clean = model(x)
    loss_clean = loss_fn(logits_clean, y)
    x_adv, _ = fgsm_attack(model, x, y, loss_fn, spr_db=adv_spr_db)
    logits_adv = model(x_adv.detach())
    loss_adv = loss_fn(logits_adv, y)
    loss = loss_clean + float(adv_weight) * loss_adv
    return loss, {
        "loss_clean": float(loss_clean.detach().cpu().item()),
        "loss_adv": float(loss_adv.detach().cpu().item()),
        "adv_weight": float(adv_weight),
        "adv_spr_db": float(adv_spr_db),
    }


def make_fgsm_batch_transform(
    *,
    loss_fn: nn.Module,
    adv_spr_db: float = 15.0,
) -> Any:
    """Create a train-loop batch transform that replaces inputs with FGSM samples."""

    def transform(model: nn.Module, inputs: Tensor, targets: Tensor) -> tuple[Tensor, Tensor]:
        x_adv, _ = fgsm_attack(model, inputs, targets, loss_fn, spr_db=adv_spr_db)
        return x_adv.detach(), targets

    return transform


__all__ = ["fgsm_adversarial_training_loss", "make_fgsm_batch_transform"]
