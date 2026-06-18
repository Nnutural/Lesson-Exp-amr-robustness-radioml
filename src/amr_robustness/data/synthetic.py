"""Synthetic I/Q data generation for smoke tests and local validation."""

from __future__ import annotations

from typing import Iterable, Tuple

import numpy as np

from .radioml import IQDataset

DEFAULT_SYNTHETIC_MODULATIONS: Tuple[str, ...] = ("BPSK", "QPSK", "8PSK", "16QAM")


def generate_synthetic_iq_dataset(
    *,
    samples_per_combination: int = 32,
    sample_length: int = 128,
    snrs: Iterable[int] = (-6, 0, 6, 12),
    modulations: Iterable[str] = DEFAULT_SYNTHETIC_MODULATIONS,
    seed: int = 0,
) -> IQDataset:
    """Generate a deterministic synthetic modulation dataset for CPU smoke tests."""

    label_names = tuple(str(name) for name in modulations)
    snr_values = tuple(int(snr) for snr in snrs)

    if not label_names:
        raise ValueError("modulations must contain at least one class")
    if not snr_values:
        raise ValueError("snrs must contain at least one SNR value")
    if samples_per_combination <= 0:
        raise ValueError("samples_per_combination must be positive")
    if sample_length <= 0:
        raise ValueError("sample_length must be positive")

    rng = np.random.default_rng(seed)
    total_examples = len(label_names) * len(snr_values) * samples_per_combination
    samples = np.empty((total_examples, 2, sample_length), dtype=np.float32)
    labels = np.empty(total_examples, dtype=np.int64)
    sample_snrs = np.empty(total_examples, dtype=np.int64)

    cursor = 0
    for label_idx, modulation in enumerate(label_names):
        for snr in snr_values:
            for _ in range(samples_per_combination):
                iq = _generate_example(modulation, sample_length, snr, rng)
                samples[cursor, 0] = iq.real.astype(np.float32, copy=False)
                samples[cursor, 1] = iq.imag.astype(np.float32, copy=False)
                labels[cursor] = label_idx
                sample_snrs[cursor] = snr
                cursor += 1

    return IQDataset(
        samples=samples,
        labels=labels,
        snrs=sample_snrs,
        label_names=label_names,
        source="synthetic",
    )


def _generate_example(
    modulation: str,
    sample_length: int,
    snr_db: int,
    rng: np.random.Generator,
) -> np.ndarray:
    constellation = _constellation(modulation)
    num_symbols = min(max(sample_length // 8, 8), sample_length)
    symbol_indices = rng.integers(0, len(constellation), size=num_symbols)
    symbols = constellation[symbol_indices]

    repeat_factor = int(np.ceil(sample_length / num_symbols))
    baseband = np.repeat(symbols, repeat_factor)[:sample_length]

    time = np.arange(sample_length, dtype=np.float32)
    random_phase = np.exp(1j * rng.uniform(0.0, 2.0 * np.pi))
    frequency_offset = rng.uniform(-0.03, 0.03)
    carrier = np.exp(1j * 2.0 * np.pi * frequency_offset * time)
    envelope = 1.0 + 0.05 * np.sin(
        2.0 * np.pi * (time / max(sample_length, 1.0)) * rng.integers(1, 4)
    )

    waveform = baseband * random_phase * carrier * envelope
    waveform = waveform / np.sqrt(np.mean(np.abs(waveform) ** 2))
    return _add_awgn(waveform, snr_db=snr_db, rng=rng)


def _constellation(modulation: str) -> np.ndarray:
    modulation_name = modulation.upper()
    if modulation_name == "BPSK":
        return np.array([-1.0 + 0.0j, 1.0 + 0.0j], dtype=np.complex64)
    if modulation_name == "QPSK":
        return np.array(
            [
                -1.0 - 1.0j,
                -1.0 + 1.0j,
                1.0 - 1.0j,
                1.0 + 1.0j,
            ],
            dtype=np.complex64,
        ) / np.sqrt(2.0)
    if modulation_name == "8PSK":
        phases = 2.0 * np.pi * np.arange(8) / 8.0
        return np.exp(1j * phases).astype(np.complex64)
    if modulation_name == "16QAM":
        levels = np.array([-3.0, -1.0, 1.0, 3.0], dtype=np.float32)
        points = [complex(i, q) for i in levels for q in levels]
        return np.asarray(points, dtype=np.complex64) / np.sqrt(10.0)
    raise ValueError(f"Unsupported synthetic modulation: {modulation}")


def _add_awgn(
    waveform: np.ndarray,
    *,
    snr_db: int,
    rng: np.random.Generator,
) -> np.ndarray:
    signal_power = float(np.mean(np.abs(waveform) ** 2))
    snr_linear = 10.0 ** (float(snr_db) / 10.0)
    noise_power = signal_power / snr_linear
    noise_scale = np.sqrt(noise_power / 2.0)
    noise = noise_scale * (
        rng.standard_normal(waveform.shape) + 1j * rng.standard_normal(waveform.shape)
    )
    return waveform + noise
