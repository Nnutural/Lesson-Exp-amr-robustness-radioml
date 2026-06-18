"""Training loops for AMR models."""

from __future__ import annotations

from collections import defaultdict
from collections.abc import Callable, Mapping
from pathlib import Path
from typing import Any

import torch
from torch import Tensor, nn
from torch.utils.data import DataLoader

from amr_robustness.training.evaluate import evaluate_model, resolve_device
from amr_robustness.utils.io import ensure_dir, save_checkpoint

Batch = tuple[Tensor, Tensor]
BatchTransform = Callable[[nn.Module, Tensor, Tensor], Batch | Mapping[str, Tensor]]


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


def train_one_epoch(
    model: nn.Module,
    dataloader: DataLoader,
    optimizer: torch.optim.Optimizer,
    criterion: nn.Module,
    *,
    device: str | torch.device | None = None,
    batch_transform: BatchTransform | None = None,
    grad_clip_norm: float | None = None,
) -> dict[str, float]:
    """Run one training epoch and return aggregate metrics."""

    resolved_device = resolve_device(device)
    model = model.to(resolved_device)
    model.train()

    total_loss = 0.0
    total_correct = 0
    total_examples = 0

    for batch in dataloader:
        inputs, targets = _prepare_batch(batch, resolved_device)
        inputs, targets = _apply_batch_transform(batch_transform, model, inputs, targets)

        optimizer.zero_grad(set_to_none=True)
        logits = model(inputs)
        loss = criterion(logits, targets)
        loss.backward()

        if grad_clip_norm is not None:
            torch.nn.utils.clip_grad_norm_(model.parameters(), grad_clip_norm)

        optimizer.step()

        predictions = logits.argmax(dim=1)
        batch_size = targets.size(0)
        total_loss += float(loss.item()) * batch_size
        total_correct += int((predictions == targets).sum().item())
        total_examples += int(batch_size)

    if total_examples == 0:
        raise ValueError("Cannot train on an empty dataloader")

    return {
        "loss": total_loss / total_examples,
        "accuracy": total_correct / total_examples,
        "num_examples": float(total_examples),
    }


def fit(
    model: nn.Module,
    train_loader: DataLoader,
    val_loader: DataLoader | None,
    *,
    optimizer: torch.optim.Optimizer,
    criterion: nn.Module,
    epochs: int,
    device: str | torch.device | None = None,
    scheduler: Any = None,
    output_dir: str | Path = "outputs",
    run_name: str = "train",
    model_name: str | None = None,
    class_names: list[str] | None = None,
    config: dict[str, Any] | None = None,
    metadata: dict[str, Any] | None = None,
    train_batch_transform: BatchTransform | None = None,
    val_batch_transform: BatchTransform | None = None,
    grad_clip_norm: float | None = None,
    monitor: str = "accuracy",
    maximize: bool = True,
) -> dict[str, Any]:
    """Train a model, evaluate per epoch, and save last/best checkpoints."""

    if epochs <= 0:
        raise ValueError("epochs must be positive")

    resolved_device = resolve_device(device)
    model = model.to(resolved_device)
    checkpoints_dir = ensure_dir(Path(output_dir) / "checkpoints")
    history: dict[str, list[float]] = defaultdict(list)
    best_metric = float("-inf") if maximize else float("inf")
    best_epoch = -1
    best_checkpoint_path = checkpoints_dir / f"{run_name}_best.pt"
    last_checkpoint_path = checkpoints_dir / f"{run_name}_last.pt"

    for epoch in range(1, epochs + 1):
        train_metrics = train_one_epoch(
            model,
            train_loader,
            optimizer,
            criterion,
            device=resolved_device,
            batch_transform=train_batch_transform,
            grad_clip_norm=grad_clip_norm,
        )
        for key, value in train_metrics.items():
            history[f"train_{key}"].append(value)

        val_metrics = (
            evaluate_model(
                model,
                val_loader,
                criterion=criterion,
                device=resolved_device,
                batch_transform=val_batch_transform,
            )
            if val_loader is not None
            else train_metrics
        )
        for key, value in val_metrics.items():
            history[f"val_{key}"].append(value)

        if scheduler is not None:
            if hasattr(scheduler, "step"):
                if monitor in val_metrics:
                    try:
                        scheduler.step(val_metrics[monitor])
                    except TypeError:
                        scheduler.step()
                else:
                    scheduler.step()

        monitored_value = float(val_metrics[monitor])
        is_better = monitored_value > best_metric if maximize else monitored_value < best_metric
        if is_better:
            best_metric = monitored_value
            best_epoch = epoch
            save_checkpoint(
                best_checkpoint_path,
                model=model,
                optimizer=optimizer,
                epoch=epoch,
                best_metric=best_metric,
                model_name=model_name,
                class_names=class_names,
                config=config,
                metadata={**(metadata or {}), "checkpoint_type": "best"},
                extra_state={"history": dict(history)},
            )

        save_checkpoint(
            last_checkpoint_path,
            model=model,
            optimizer=optimizer,
            epoch=epoch,
            best_metric=best_metric,
            model_name=model_name,
            class_names=class_names,
            config=config,
            metadata={**(metadata or {}), "checkpoint_type": "last"},
            extra_state={"history": dict(history), "best_epoch": best_epoch},
        )

    return {
        "history": dict(history),
        "best_metric": best_metric,
        "best_epoch": best_epoch,
        "best_checkpoint_path": str(best_checkpoint_path),
        "last_checkpoint_path": str(last_checkpoint_path),
        "device": str(resolved_device),
    }
