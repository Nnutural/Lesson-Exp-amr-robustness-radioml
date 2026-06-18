"""Checkpoint and filesystem helpers."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import torch


def ensure_dir(path: str | Path) -> Path:
    """Create a directory if needed and return it as a Path."""

    directory = Path(path)
    directory.mkdir(parents=True, exist_ok=True)
    return directory


def save_checkpoint(
    path: str | Path,
    *,
    model: torch.nn.Module,
    optimizer: torch.optim.Optimizer | None = None,
    epoch: int | None = None,
    best_metric: float | None = None,
    model_name: str | None = None,
    class_names: list[str] | None = None,
    config: dict[str, Any] | None = None,
    metadata: dict[str, Any] | None = None,
    extra_state: dict[str, Any] | None = None,
) -> Path:
    """Serialize model and training state to disk."""

    checkpoint_path = Path(path)
    ensure_dir(checkpoint_path.parent)

    payload: dict[str, Any] = {
        "model_state_dict": model.state_dict(),
        "epoch": epoch,
        "best_metric": best_metric,
        "model_name": model_name or model.__class__.__name__,
        "class_names": class_names or [],
        "config": config or {},
        "metadata": metadata or {},
        "extra_state": extra_state or {},
    }
    if optimizer is not None:
        payload["optimizer_state_dict"] = optimizer.state_dict()

    torch.save(payload, checkpoint_path)
    return checkpoint_path


def load_checkpoint(
    path: str | Path,
    *,
    model: torch.nn.Module | None = None,
    optimizer: torch.optim.Optimizer | None = None,
    map_location: str | torch.device | None = None,
) -> dict[str, Any]:
    """Load a checkpoint and optionally restore model and optimizer state."""

    checkpoint = torch.load(Path(path), map_location=map_location or "cpu")
    if model is not None:
        model.load_state_dict(checkpoint["model_state_dict"])
    if optimizer is not None and "optimizer_state_dict" in checkpoint:
        optimizer.load_state_dict(checkpoint["optimizer_state_dict"])
    return checkpoint
