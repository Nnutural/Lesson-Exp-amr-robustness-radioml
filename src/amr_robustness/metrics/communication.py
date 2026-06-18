"""Communication-domain metrics for I/Q signals."""

from __future__ import annotations

from typing import Sequence

import numpy as np
import torch
from torch import Tensor

from amr_robustness.attacks.constraints import compute_spr_db

EPS = 1e-12


def compute_evm(
    clean: Tensor | np.ndarray,
    adv: Tensor | np.ndarray,
    *,
    per_sample: bool = False,
) -> Tensor | np.ndarray | float:
    """Compute RMS EVM between clean and perturbed I/Q tensors."""

    if isinstance(clean, Tensor) or isinstance(adv, Tensor):
        clean_t = clean if isinstance(clean, Tensor) else torch.as_tensor(clean)
        adv_t = adv if isinstance(adv, Tensor) else torch.as_tensor(adv, device=clean_t.device)
        diff = adv_t - clean_t
        dims = tuple(range(1, clean_t.ndim)) if clean_t.ndim > 1 else (0,)
        evm = torch.sqrt(
            torch.mean(diff.pow(2), dim=dims) / torch.mean(clean_t.pow(2), dim=dims).clamp_min(EPS)
        )
        return evm if per_sample else float(evm.mean().detach().cpu().item())

    clean_arr = np.asarray(clean, dtype=np.float64)
    adv_arr = np.asarray(adv, dtype=np.float64)
    diff = adv_arr - clean_arr
    dims = tuple(range(1, clean_arr.ndim)) if clean_arr.ndim > 1 else (0,)
    evm_arr = np.sqrt(np.mean(diff**2, axis=dims) / np.maximum(np.mean(clean_arr**2, axis=dims), EPS))
    return evm_arr if per_sample else float(np.mean(evm_arr))


def compute_psd(samples: Tensor | np.ndarray, *, fft_size: int | None = None) -> np.ndarray:
    """Compute FFT-shifted PSD for one sample or a batch shaped [N, 2, L] or [2, L]."""

    arr = samples.detach().cpu().numpy() if isinstance(samples, Tensor) else np.asarray(samples)
    if arr.ndim == 2 and arr.shape[0] == 2:
        arr = arr[None, ...]
    if arr.ndim == 3 and arr.shape[1] == 2:
        complex_arr = arr[:, 0, :] + 1j * arr[:, 1, :]
    elif arr.ndim == 1 and np.iscomplexobj(arr):
        complex_arr = arr[None, :]
    else:
        raise ValueError("samples must be shaped [N, 2, L], [2, L], or complex [L]")
    n_fft = int(fft_size or complex_arr.shape[-1])
    spectrum = np.fft.fftshift(np.fft.fft(complex_arr, n=n_fft, axis=-1), axes=-1)
    return np.abs(spectrum) ** 2


def compute_psd_delta(clean: Tensor | np.ndarray, adv: Tensor | np.ndarray) -> np.ndarray:
    return compute_psd(adv) - compute_psd(clean)


def communication_summary(
    clean: Tensor,
    adv: Tensor,
    perturbation: Tensor | None = None,
    *,
    attack: str = "unknown",
    spr_db_target: float | None = None,
) -> dict[str, float | str | None]:
    perturb = perturbation if perturbation is not None else adv - clean
    return {
        "attack": attack,
        "target_spr_db": spr_db_target,
        "mean_spr_db": float(compute_spr_db(clean, perturb).detach().cpu().item()),
        "mean_evm": float(compute_evm(clean, adv)),
        "mean_psd_delta": float(np.mean(np.abs(compute_psd_delta(clean, adv)))),
    }


def rows_from_spr_evm(
    spr_values: Sequence[float],
    evm_values: Sequence[float],
    *,
    attack: str,
) -> list[dict[str, float | str]]:
    return [
        {"attack": attack, "spr_db": float(spr), "evm": float(evm)}
        for spr, evm in zip(spr_values, evm_values)
    ]


__all__ = [
    "communication_summary",
    "compute_evm",
    "compute_psd",
    "compute_psd_delta",
    "rows_from_spr_evm",
]
