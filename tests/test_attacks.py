from __future__ import annotations

import torch
from torch import nn

from amr_robustness.attacks import (
    compute_spr_db,
    fgsm_attack,
    pgd_attack,
    scale_perturbation_to_spr,
)
from amr_robustness.models import SimpleCNN


def _batch() -> tuple[SimpleCNN, torch.Tensor, torch.Tensor, nn.Module]:
    torch.manual_seed(3)
    model = SimpleCNN(num_classes=4, sample_length=64)
    x = torch.randn(8, 2, 64)
    y = torch.randint(0, 4, (8,))
    return model, x, y, nn.CrossEntropyLoss()


def test_fgsm_outputs_shape_and_finite() -> None:
    model, x, y, loss_fn = _batch()
    x_adv, perturbation = fgsm_attack(model, x, y, loss_fn, spr_db=15)
    assert x_adv.shape == x.shape
    assert perturbation.shape == x.shape
    assert torch.isfinite(x_adv).all()
    assert torch.isfinite(perturbation).all()
    assert not torch.allclose(x_adv, x)


def test_pgd_outputs_shape_and_finite() -> None:
    model, x, y, loss_fn = _batch()
    x_adv, perturbation = pgd_attack(model, x, y, loss_fn, spr_db=15, steps=2)
    assert x_adv.shape == x.shape
    assert perturbation.shape == x.shape
    assert torch.isfinite(x_adv).all()
    assert torch.isfinite(perturbation).all()


def test_spr_scaling_direction_and_target() -> None:
    x = torch.ones(4, 2, 32)
    weak = torch.ones_like(x) * 1e-3
    scaled_20 = scale_perturbation_to_spr(x, weak, 20)
    scaled_10 = scale_perturbation_to_spr(x, weak, 10)
    spr_20 = compute_spr_db(x, scaled_20)
    spr_10 = compute_spr_db(x, scaled_10)
    assert torch.allclose(spr_20, torch.tensor(20.0), atol=1e-3)
    assert torch.allclose(spr_10, torch.tensor(10.0), atol=1e-3)
    assert scaled_10.pow(2).mean() > scaled_20.pow(2).mean()
