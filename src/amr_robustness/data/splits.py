"""Deterministic train/validation/test splitting helpers."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, Iterable

import numpy as np

from .radioml import IQDataset


@dataclass(frozen=True)
class SplitIndices:
    train: np.ndarray
    val: np.ndarray
    test: np.ndarray

    def as_dict(self) -> Dict[str, np.ndarray]:
        return {"train": self.train, "val": self.val, "test": self.test}


@dataclass(frozen=True)
class DatasetSplits:
    train: IQDataset
    val: IQDataset
    test: IQDataset

    def as_dict(self) -> Dict[str, IQDataset]:
        return {"train": self.train, "val": self.val, "test": self.test}


def stratified_train_val_test_split(
    labels: Iterable[int],
    snrs: Iterable[int] | None = None,
    *,
    train_size: float = 0.6,
    val_size: float = 0.2,
    test_size: float = 0.2,
    seed: int = 0,
) -> SplitIndices:
    """Split indices with per-stratum deterministic allocation."""

    labels_array = np.asarray(list(labels), dtype=np.int64)
    snrs_array = None if snrs is None else np.asarray(list(snrs), dtype=np.int64)

    if labels_array.ndim != 1:
        raise ValueError("labels must be one-dimensional")
    if snrs_array is not None and snrs_array.shape != labels_array.shape:
        raise ValueError("snrs must match labels when provided")
    if labels_array.size == 0:
        raise ValueError("cannot split an empty dataset")

    fractions = np.asarray([train_size, val_size, test_size], dtype=np.float64)
    _validate_fractions(fractions)
    rng = np.random.default_rng(seed)

    stratum_keys = _build_strata(labels_array, snrs_array)
    train_parts = []
    val_parts = []
    test_parts = []

    for stratum in np.unique(stratum_keys):
        indices = np.flatnonzero(stratum_keys == stratum)
        shuffled = rng.permutation(indices)
        counts = _allocate_counts(len(indices), fractions)

        start = 0
        train_parts.append(shuffled[start : start + counts[0]])
        start += counts[0]
        val_parts.append(shuffled[start : start + counts[1]])
        start += counts[1]
        test_parts.append(shuffled[start : start + counts[2]])

    train_idx = _sorted_concat(train_parts)
    val_idx = _sorted_concat(val_parts)
    test_idx = _sorted_concat(test_parts)
    _ensure_non_empty_splits(train_idx, val_idx, test_idx, fractions)

    return SplitIndices(train=train_idx, val=val_idx, test=test_idx)


def split_dataset(
    dataset: IQDataset,
    *,
    train_size: float = 0.6,
    val_size: float = 0.2,
    test_size: float = 0.2,
    seed: int = 0,
) -> DatasetSplits:
    """Split an :class:`IQDataset` into train/val/test subsets."""

    indices = stratified_train_val_test_split(
        dataset.labels,
        dataset.snrs,
        train_size=train_size,
        val_size=val_size,
        test_size=test_size,
        seed=seed,
    )
    return DatasetSplits(
        train=dataset.take(indices.train, source=f"{dataset.source}:train"),
        val=dataset.take(indices.val, source=f"{dataset.source}:val"),
        test=dataset.take(indices.test, source=f"{dataset.source}:test"),
    )


def _build_strata(labels: np.ndarray, snrs: np.ndarray | None) -> np.ndarray:
    if snrs is None:
        return labels.astype(str)
    return np.char.add(labels.astype(str), np.char.add("|", snrs.astype(str)))


def _validate_fractions(fractions: np.ndarray) -> None:
    if np.any(fractions < 0.0):
        raise ValueError("split fractions must be non-negative")
    if not np.isclose(float(fractions.sum()), 1.0, atol=1e-8):
        raise ValueError("split fractions must sum to 1.0")
    if np.count_nonzero(fractions > 0.0) < 2:
        raise ValueError("at least two split fractions must be positive")


def _allocate_counts(count: int, fractions: np.ndarray) -> np.ndarray:
    allocations = np.zeros(3, dtype=np.int64)
    active = np.flatnonzero(fractions > 0.0)
    if count == 0:
        return allocations

    if count >= len(active):
        allocations[active] = 1
        remaining = count - len(active)
        normalized = fractions[active] / fractions[active].sum()
        raw = remaining * normalized
        extra = np.floor(raw).astype(np.int64)
        allocations[active] += extra
        remainder = remaining - int(extra.sum())
        if remainder > 0:
            order = np.argsort(-(raw - extra))
            for offset in range(remainder):
                allocations[active[order[offset % len(order)]]] += 1
        return allocations

    order = np.argsort(-fractions)
    for split_idx in order[:count]:
        allocations[split_idx] += 1
    return allocations


def _sorted_concat(parts: Iterable[np.ndarray]) -> np.ndarray:
    arrays = [np.asarray(part, dtype=np.int64) for part in parts if len(part) > 0]
    if not arrays:
        return np.empty(0, dtype=np.int64)
    return np.sort(np.concatenate(arrays))


def _ensure_non_empty_splits(
    train_idx: np.ndarray,
    val_idx: np.ndarray,
    test_idx: np.ndarray,
    fractions: np.ndarray,
) -> None:
    split_names = ("train", "val", "test")
    split_values = (train_idx, val_idx, test_idx)
    for name, values, fraction in zip(split_names, split_values, fractions):
        if fraction > 0.0 and len(values) == 0:
            raise ValueError(f"{name} split is empty; add more samples or adjust ratios")
