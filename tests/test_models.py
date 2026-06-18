from __future__ import annotations

import torch
from torch import nn
from torch.utils.data import DataLoader, TensorDataset

from amr_robustness.models import (
    LightweightResNet1D,
    SimpleCNN,
    create_model,
    create_model_from_config,
    list_models,
)
from amr_robustness.training import evaluate_model, fit, train_one_epoch
from amr_robustness.utils import load_checkpoint, save_checkpoint, seed_everything


def _make_loader(num_examples: int = 32, sample_length: int = 128, num_classes: int = 4) -> DataLoader:
    inputs = torch.randn(num_examples, 2, sample_length)
    targets = torch.randint(0, num_classes, (num_examples,))
    return DataLoader(TensorDataset(inputs, targets), batch_size=8, shuffle=False)


def test_simple_cnn_forward_shape() -> None:
    model = SimpleCNN(num_classes=4, sample_length=128)
    inputs = torch.randn(5, 2, 128)
    outputs = model(inputs)
    assert outputs.shape == (5, 4)


def test_lightweight_resnet_forward_shape() -> None:
    model = LightweightResNet1D(num_classes=6, sample_length=128)
    inputs = torch.randn(3, 2, 128)
    outputs = model(inputs)
    assert outputs.shape == (3, 6)


def test_model_factory_from_name_and_config() -> None:
    cnn = create_model("cnn", num_classes=4, sample_length=128)
    resnet = create_model_from_config({"model": "resnet", "num_classes": 4, "sample_length": 128})
    assert isinstance(cnn, SimpleCNN)
    assert isinstance(resnet, LightweightResNet1D)
    assert list_models() == ["cnn", "resnet"]


def test_seed_everything_is_reproducible() -> None:
    seed_everything(123)
    first = torch.randn(2, 2, 8)
    seed_everything(123)
    second = torch.randn(2, 2, 8)
    assert torch.allclose(first, second)


def test_train_and_evaluate_one_epoch() -> None:
    model = SimpleCNN(num_classes=4, sample_length=128)
    loader = _make_loader()
    optimizer = torch.optim.Adam(model.parameters(), lr=1e-3)
    criterion = nn.CrossEntropyLoss()

    train_metrics = train_one_epoch(model, loader, optimizer, criterion, device="cpu")
    eval_metrics = evaluate_model(model, loader, criterion=criterion, device="cpu")

    assert 0.0 <= train_metrics["accuracy"] <= 1.0
    assert train_metrics["loss"] >= 0.0
    assert 0.0 <= eval_metrics["accuracy"] <= 1.0
    assert eval_metrics["loss"] >= 0.0


def test_fit_saves_checkpoints(tmp_path) -> None:
    seed_everything(7)
    model = SimpleCNN(num_classes=4, sample_length=128)
    train_loader = _make_loader(num_examples=24)
    val_loader = _make_loader(num_examples=16)
    optimizer = torch.optim.Adam(model.parameters(), lr=1e-3)
    criterion = nn.CrossEntropyLoss()

    result = fit(
        model,
        train_loader,
        val_loader,
        optimizer=optimizer,
        criterion=criterion,
        epochs=2,
        device="cpu",
        output_dir=tmp_path,
        run_name="smoke",
        model_name="cnn",
        class_names=["a", "b", "c", "d"],
        config={"epochs": 2},
        metadata={"seed": 7},
    )

    assert (tmp_path / "checkpoints" / "smoke_best.pt").exists()
    assert (tmp_path / "checkpoints" / "smoke_last.pt").exists()
    assert result["best_epoch"] in {1, 2}

    checkpoint = load_checkpoint(result["last_checkpoint_path"], model=model, optimizer=optimizer)
    assert checkpoint["model_name"] == "cnn"
    assert checkpoint["class_names"] == ["a", "b", "c", "d"]
    assert checkpoint["config"]["epochs"] == 2
    assert checkpoint["metadata"]["seed"] == 7


def test_checkpoint_roundtrip(tmp_path) -> None:
    model = SimpleCNN(num_classes=4, sample_length=128)
    optimizer = torch.optim.SGD(model.parameters(), lr=0.1)
    path = tmp_path / "checkpoint.pt"
    save_checkpoint(
        path,
        model=model,
        optimizer=optimizer,
        epoch=3,
        best_metric=0.9,
        model_name="cnn",
        class_names=["0", "1", "2", "3"],
        config={"learning_rate": 0.1},
        metadata={"source": "unit-test"},
    )

    restored = load_checkpoint(path, model=model, optimizer=optimizer)
    assert restored["epoch"] == 3
    assert restored["best_metric"] == 0.9
    assert restored["metadata"]["source"] == "unit-test"
