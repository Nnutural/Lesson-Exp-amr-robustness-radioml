"""Fast Gradient Sign Method attack."""

from __future__ import annotations

import warnings

import torch
from torch import Tensor, nn

from .constraints import scale_perturbation_to_spr


def fgsm_attack(
    model: nn.Module,
    x: Tensor,
    y: Tensor,
    loss_fn: nn.Module,
    *,
    spr_db: float | None = None,
    epsilon: float | None = None,
) -> tuple[Tensor, Tensor]:
    """Return adversarial examples and perturbations for a batch."""

    if spr_db is not None and epsilon is not None:
        warnings.warn("Both spr_db and epsilon were provided; spr_db takes precedence.", stacklevel=2)
    if spr_db is None and epsilon is None:
        epsilon = 0.01

    was_training = model.training
    model.eval()
    x_var = x.detach().clone().requires_grad_(True)
    y_var = y.detach()

    with torch.enable_grad():
        logits = model(x_var)
        loss = loss_fn(logits, y_var)
        grad = torch.autograd.grad(loss, x_var, only_inputs=True)[0]

    perturbation = grad.sign()
    if spr_db is not None:
        perturbation = scale_perturbation_to_spr(x.detach(), perturbation, float(spr_db))
    else:
        perturbation = perturbation * float(epsilon)

    x_adv = torch.nan_to_num(x.detach() + perturbation, nan=0.0, posinf=0.0, neginf=0.0).detach()
    perturbation = (x_adv - x.detach()).detach()
    if was_training:
        model.train()
    return x_adv, perturbation


__all__ = ["fgsm_attack"]
