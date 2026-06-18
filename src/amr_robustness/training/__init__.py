"""Training and evaluation loops."""

from .evaluate import evaluate_model, resolve_device
from .train import fit, train_one_epoch

__all__ = ["evaluate_model", "fit", "resolve_device", "train_one_epoch"]
