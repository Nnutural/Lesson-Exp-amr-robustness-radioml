"""Projected Gradient Descent attack."""

from __future__ import annotations

import warnings

import torch
from torch import Tensor, nn

from .constraints import (
    project_perturbation_linf,
    project_perturbation_to_spr,
    scale_perturbation_to_spr,
)


def pgd_attack(
    model: nn.Module,
    x: Tensor,
    y: Tensor,
    loss_fn: nn.Module,
    *,
    spr_db: float | None = None,
    epsilon: float | None = None,
    steps: int = 5,
    step_size: float | None = None,
    random_start: bool = False,
) -> tuple[Tensor, Tensor]:
    """Return PGD adversarial examples and perturbations for a batch."""

    if steps <= 0:
        raise ValueError("steps must be positive")
    if spr_db is not None and epsilon is not None:
        warnings.warn("Both spr_db and epsilon were provided; spr_db takes precedence.", stacklevel=2)
    if spr_db is None and epsilon is None:
        epsilon = 0.03
    if step_size is None:
        step_size = float(epsilon) / max(steps, 1) if spr_db is None else 1.0 / max(steps, 1)

    was_training = model.training
    model.eval()
    x_base = x.detach()
    y_base = y.detach()

    if random_start:
        perturbation = torch.empty_like(x_base).uniform_(-1.0, 1.0)
        if spr_db is not None:
            perturbation = scale_perturbation_to_spr(x_base, perturbation, float(spr_db))
        else:
            perturbation = perturbation * float(epsilon)
    else:
        perturbation = torch.zeros_like(x_base)

    for _ in range(steps):
        x_adv = (x_base + perturbation).detach().requires_grad_(True)
        with torch.enable_grad():
            logits = model(x_adv)
            loss = loss_fn(logits, y_base)
            grad = torch.autograd.grad(loss, x_adv, only_inputs=True)[0]

        if spr_db is not None:
            raw_step = grad.sign() * float(step_size)
            perturbation = perturbation + scale_perturbation_to_spr(x_base, raw_step, float(spr_db))
            perturbation = project_perturbation_to_spr(x_base, perturbation, float(spr_db))
        else:
            perturbation = perturbation + float(step_size) * grad.sign()
            perturbation = project_perturbation_linf(perturbation, float(epsilon))
        perturbation = torch.nan_to_num(perturbation.detach(), nan=0.0, posinf=0.0, neginf=0.0)

    x_adv = torch.nan_to_num(x_base + perturbation, nan=0.0, posinf=0.0, neginf=0.0).detach()
    perturbation = (x_adv - x_base).detach()
    if was_training:
        model.train()
    return x_adv, perturbation


__all__ = ["pgd_attack"]
