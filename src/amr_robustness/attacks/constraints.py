"""Communication-aware perturbation constraints."""

from __future__ import annotations

import torch
from torch import Tensor

EPS = 1e-12


def _reduce_dims(x: Tensor) -> tuple[int, ...]:
    if x.ndim <= 1:
        return (0,)
    return tuple(range(1, x.ndim))


def signal_power(x: Tensor, *, keepdim: bool = False) -> Tensor:
    return torch.mean(x.detach().pow(2), dim=_reduce_dims(x), keepdim=keepdim)


def perturbation_power(perturbation: Tensor, *, keepdim: bool = False) -> Tensor:
    return torch.mean(perturbation.detach().pow(2), dim=_reduce_dims(perturbation), keepdim=keepdim)


def compute_spr_db(x: Tensor, perturbation: Tensor, *, per_sample: bool = False) -> Tensor:
    """Compute SPR in dB for an I/Q batch."""

    ps = signal_power(x, keepdim=False).clamp_min(EPS)
    pp = perturbation_power(perturbation, keepdim=False).clamp_min(EPS)
    spr = 10.0 * torch.log10(ps / pp)
    return spr if per_sample else spr.mean()


def scale_perturbation_to_spr(x: Tensor, perturbation: Tensor, target_spr_db: float) -> Tensor:
    """Scale each perturbation sample to exactly the requested SPR."""

    ps = torch.mean(x.detach().pow(2), dim=_reduce_dims(x), keepdim=True).clamp_min(EPS)
    pp = torch.mean(perturbation.detach().pow(2), dim=_reduce_dims(perturbation), keepdim=True)
    target_pp = ps / (10.0 ** (float(target_spr_db) / 10.0))
    scale = torch.sqrt(target_pp / pp.clamp_min(EPS))
    scaled = perturbation * scale
    return torch.nan_to_num(scaled, nan=0.0, posinf=0.0, neginf=0.0)


def project_perturbation_to_spr(x: Tensor, perturbation: Tensor, target_spr_db: float) -> Tensor:
    """Project perturbation power to be no larger than the requested SPR budget."""

    ps = torch.mean(x.detach().pow(2), dim=_reduce_dims(x), keepdim=True).clamp_min(EPS)
    pp = torch.mean(perturbation.detach().pow(2), dim=_reduce_dims(perturbation), keepdim=True)
    max_pp = ps / (10.0 ** (float(target_spr_db) / 10.0))
    scale = torch.minimum(torch.ones_like(pp), torch.sqrt(max_pp / pp.clamp_min(EPS)))
    projected = perturbation * scale
    return torch.nan_to_num(projected, nan=0.0, posinf=0.0, neginf=0.0)


def project_perturbation_linf(perturbation: Tensor, epsilon: float) -> Tensor:
    return perturbation.clamp(min=-float(epsilon), max=float(epsilon))


__all__ = [
    "EPS",
    "compute_spr_db",
    "perturbation_power",
    "project_perturbation_linf",
    "project_perturbation_to_spr",
    "scale_perturbation_to_spr",
    "signal_power",
]
