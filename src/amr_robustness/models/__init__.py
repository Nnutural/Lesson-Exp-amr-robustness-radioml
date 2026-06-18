"""AMR model definitions."""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any

from .cnn import SimpleCNN
from .resnet import LightweightResNet1D

ModelConfig = Mapping[str, Any]

MODEL_REGISTRY = {
    "cnn": SimpleCNN,
    "simplecnn": SimpleCNN,
    "resnet": LightweightResNet1D,
    "lightweightresnet1d": LightweightResNet1D,
}


def list_models() -> list[str]:
    """Return canonical model names supported by the package."""

    return ["cnn", "resnet"]


def get_model_class(name: str):
    """Resolve a model class from a user-facing name."""

    normalized = name.strip().lower()
    try:
        return MODEL_REGISTRY[normalized]
    except KeyError as exc:
        raise ValueError(f"Unknown model '{name}'. Available models: {', '.join(list_models())}") from exc


def create_model(name: str, /, **kwargs: Any):
    """Instantiate a model from the registry."""

    model_class = get_model_class(name)
    return model_class(**kwargs)


def create_model_from_config(config: ModelConfig):
    """Instantiate a model from a configuration mapping."""

    config_dict = dict(config)
    try:
        model_name = config_dict.pop("model")
    except KeyError as exc:
        raise ValueError("config must include a 'model' entry") from exc
    return create_model(model_name, **config_dict)


__all__ = [
    "MODEL_REGISTRY",
    "LightweightResNet1D",
    "ModelConfig",
    "SimpleCNN",
    "create_model",
    "create_model_from_config",
    "get_model_class",
    "list_models",
]
