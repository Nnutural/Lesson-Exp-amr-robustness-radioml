"""RadioML dataset loading and summary helpers."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
import pickle
from typing import Any, Dict, Iterable, List, Mapping, Tuple

import numpy as np


@dataclass
class IQDataset:
    """In-memory I/Q dataset with integer labels and per-sample SNR metadata."""

    samples: np.ndarray
    labels: np.ndarray
    snrs: np.ndarray
    label_names: Tuple[str, ...]
    source: str = "unknown"

    def __post_init__(self) -> None:
        self.samples = np.ascontiguousarray(np.asarray(self.samples, dtype=np.float32))
        self.labels = np.asarray(self.labels, dtype=np.int64)
        self.snrs = np.asarray(self.snrs, dtype=np.int64)
        self.label_names = tuple(str(name) for name in self.label_names)

        if self.samples.ndim != 3 or self.samples.shape[1] != 2:
            raise ValueError("samples must have shape (num_examples, 2, sample_length)")
        if len(self.samples) != len(self.labels) or len(self.samples) != len(self.snrs):
            raise ValueError("samples, labels, and snrs must have the same length")
        if not self.label_names:
            raise ValueError("label_names must not be empty")
        if self.labels.size:
            label_min = int(self.labels.min())
            label_max = int(self.labels.max())
            if label_min < 0 or label_max >= len(self.label_names):
                raise ValueError("labels reference out-of-range class indices")

    @property
    def num_examples(self) -> int:
        return int(self.samples.shape[0])

    def __len__(self) -> int:
        return self.num_examples

    @property
    def num_classes(self) -> int:
        return len(self.label_names)

    @property
    def sample_length(self) -> int:
        return int(self.samples.shape[-1])

    def take(self, indices: Iterable[int], *, source: str | None = None) -> "IQDataset":
        idx = np.asarray(list(indices), dtype=np.int64)
        return IQDataset(
            samples=self.samples[idx],
            labels=self.labels[idx],
            snrs=self.snrs[idx],
            label_names=self.label_names,
            source=source or self.source,
        )


def load_radioml2016a(
    path: str | Path,
    *,
    subset: int | None = None,
    seed: int = 0,
    dtype: np.dtype = np.float32,
) -> IQDataset:
    """Load a RadioML 2016.10A-style pickle keyed by ``(modulation, snr)`` tuples."""

    path = Path(path)
    payload = _load_pickle_payload(path)
    entries = _normalize_radioml_entries(payload, dtype=dtype)

    label_names = tuple(sorted({modulation for modulation, _, _ in entries}))
    label_to_index = {name: idx for idx, name in enumerate(label_names)}

    total_examples = sum(block.shape[0] for _, _, block in entries)
    if total_examples == 0:
        raise ValueError(f"RadioML pickle at {path} did not contain any examples")

    sample_length = int(entries[0][2].shape[-1])
    samples = np.empty((total_examples, 2, sample_length), dtype=np.float32)
    labels = np.empty(total_examples, dtype=np.int64)
    snrs = np.empty(total_examples, dtype=np.int64)

    cursor = 0
    for modulation, snr, block in entries:
        next_cursor = cursor + block.shape[0]
        samples[cursor:next_cursor] = block.astype(np.float32, copy=False)
        labels[cursor:next_cursor] = label_to_index[modulation]
        snrs[cursor:next_cursor] = snr
        cursor = next_cursor

    dataset = IQDataset(
        samples=samples,
        labels=labels,
        snrs=snrs,
        label_names=label_names,
        source=str(path),
    )
    if subset is None or subset >= dataset.num_examples:
        return dataset
    if subset <= 0:
        raise ValueError("subset must be a positive integer when provided")

    rng = np.random.default_rng(seed)
    indices = np.sort(rng.choice(dataset.num_examples, size=subset, replace=False))
    return dataset.take(indices, source=f"{path} [subset={subset}]")


def load_radioml(
    path: str | Path,
    *,
    subset: int | None = None,
    seed: int = 0,
    dtype: np.dtype = np.float32,
) -> IQDataset:
    """Alias for the RadioML 2016.10A loader."""

    return load_radioml2016a(path, subset=subset, seed=seed, dtype=dtype)


def dataset_statistics(dataset: IQDataset) -> Dict[str, Any]:
    """Return JSON-serializable dataset summary values for CLI or logging use."""

    class_counts = {
        dataset.label_names[class_idx]: int(count)
        for class_idx, count in _value_counts(dataset.labels).items()
    }
    snr_counts = {int(snr): int(count) for snr, count in _value_counts(dataset.snrs).items()}
    label_snr_counts = {
        f"{dataset.label_names[int(label)]}@{int(snr)}": int(count)
        for (label, snr), count in _pair_counts(dataset.labels, dataset.snrs).items()
    }
    return {
        "source": dataset.source,
        "num_examples": dataset.num_examples,
        "num_classes": dataset.num_classes,
        "sample_shape": tuple(int(dim) for dim in dataset.samples.shape),
        "sample_length": dataset.sample_length,
        "label_names": list(dataset.label_names),
        "snr_values": sorted(int(snr) for snr in np.unique(dataset.snrs)),
        "class_counts": class_counts,
        "snr_counts": snr_counts,
        "label_snr_counts": label_snr_counts,
    }


def format_dataset_statistics(stats: Mapping[str, Any]) -> str:
    """Format dataset statistics into a compact multi-line string."""

    lines = [
        f"source: {stats['source']}",
        f"examples: {stats['num_examples']}",
        f"classes: {stats['num_classes']}",
        f"sample_shape: {stats['sample_shape']}",
        f"sample_length: {stats['sample_length']}",
        f"label_names: {', '.join(stats['label_names'])}",
        f"snr_values: {', '.join(str(value) for value in stats['snr_values'])}",
        f"class_counts: {stats['class_counts']}",
        f"snr_counts: {stats['snr_counts']}",
        f"label_snr_counts: {stats['label_snr_counts']}",
    ]
    return "\n".join(lines)


def _load_pickle_payload(path: Path) -> Mapping[Any, Any]:
    with path.open("rb") as handle:
        try:
            payload = pickle.load(handle, encoding="latin1")
        except TypeError:
            payload = pickle.load(handle)
    if not isinstance(payload, Mapping):
        raise TypeError("RadioML pickle payload must be a mapping keyed by (modulation, snr)")
    return payload


def _normalize_radioml_entries(
    payload: Mapping[Any, Any],
    *,
    dtype: np.dtype,
) -> List[Tuple[str, int, np.ndarray]]:
    entries: List[Tuple[str, int, np.ndarray]] = []
    for key, value in payload.items():
        if not isinstance(key, tuple) or len(key) != 2:
            raise ValueError("RadioML pickle keys must be (modulation, snr) tuples")
        modulation = _normalize_modulation_name(key[0])
        snr = int(key[1])
        block = _coerce_signal_block(value, dtype=dtype)
        entries.append((modulation, snr, block))

    entries.sort(key=lambda item: (item[0], item[1]))
    if not entries:
        raise ValueError("RadioML pickle mapping was empty")
    sample_lengths = {int(block.shape[-1]) for _, _, block in entries}
    if len(sample_lengths) != 1:
        raise ValueError("All RadioML blocks must share the same sample length")
    return entries


def _coerce_signal_block(value: Any, *, dtype: np.dtype) -> np.ndarray:
    array = np.asarray(value, dtype=dtype)
    if array.ndim != 3:
        raise ValueError("Each RadioML block must have three dimensions")
    if array.shape[1] == 2:
        return np.ascontiguousarray(array)
    if array.shape[2] == 2:
        return np.ascontiguousarray(np.swapaxes(array, 1, 2))
    raise ValueError("Each RadioML block must have shape (n, 2, L) or (n, L, 2)")


def _normalize_modulation_name(value: Any) -> str:
    if isinstance(value, bytes):
        try:
            return value.decode("utf-8")
        except UnicodeDecodeError:
            return value.decode("latin1")
    return str(value)


def _value_counts(values: np.ndarray) -> Dict[int, int]:
    unique, counts = np.unique(values, return_counts=True)
    return {int(value): int(count) for value, count in zip(unique, counts)}


def _pair_counts(first: np.ndarray, second: np.ndarray) -> Dict[Tuple[int, int], int]:
    stacked = np.stack([first.astype(np.int64), second.astype(np.int64)], axis=1)
    unique, counts = np.unique(stacked, axis=0, return_counts=True)
    return {
        (int(pair[0]), int(pair[1])): int(count)
        for pair, count in zip(unique, counts)
    }
