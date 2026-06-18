"""Evaluation helpers for AMR training."""

from __future__ import annotations

from collections.abc import Callable, Mapping
from typing import Any

import torch
from torch import Tensor, nn
from torch.utils.data import DataLoader

Batch = tuple[Tensor, Tensor]
BatchTransform = Callable[[nn.Module, Tensor, Tensor], Batch | Mapping[str, Tensor]]


def resolve_device(device: str | torch.device | None = None) -> torch.device:
    """Resolve a torch device, preferring CUDA when available."""

    if device is None or str(device).strip().lower() == "auto":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    return torch.device(device)


def _prepare_batch(batch: Any, device: torch.device) -> Batch:
    if not isinstance(batch, (tuple, list)) or len(batch) < 2:
        raise ValueError("Each batch must provide inputs and targets")
    inputs = batch[0].to(device)
    targets = batch[1].to(device)
    return inputs, targets


def _apply_batch_transform(
    transform: BatchTransform | None,
    model: nn.Module,
    inputs: Tensor,
    targets: Tensor,
) -> Batch:
    if transform is None:
        return inputs, targets

    transformed = transform(model, inputs, targets)
    if isinstance(transformed, Mapping):
        return transformed.get("inputs", inputs), transformed.get("targets", targets)
    return transformed


@torch.no_grad()
def evaluate_model(
    model: nn.Module,
    dataloader: DataLoader,
    *,
    criterion: nn.Module | None = None,
    device: str | torch.device | None = None,
    batch_transform: BatchTransform | None = None,
) -> dict[str, float]:
    """Evaluate a model and return mean loss and accuracy."""

    resolved_device = resolve_device(device)
    model = model.to(resolved_device)
    model.eval()

    total_loss = 0.0
    total_correct = 0
    total_examples = 0

    for batch in dataloader:
        inputs, targets = _prepare_batch(batch, resolved_device)
        inputs, targets = _apply_batch_transform(batch_transform, model, inputs, targets)
        logits = model(inputs)

        if criterion is not None:
            loss = criterion(logits, targets)
            total_loss += float(loss.item()) * targets.size(0)

        predictions = logits.argmax(dim=1)
        total_correct += int((predictions == targets).sum().item())
        total_examples += int(targets.size(0))

    if total_examples == 0:
        raise ValueError("Cannot evaluate on an empty dataloader")

    metrics = {
        "loss": total_loss / total_examples if criterion is not None else 0.0,
        "accuracy": total_correct / total_examples,
        "num_examples": float(total_examples),
    }
    return metrics
