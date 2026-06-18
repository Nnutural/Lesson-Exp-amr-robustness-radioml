"""Simple CNN baseline models for AMR."""

from __future__ import annotations

import torch
from torch import Tensor, nn


class SimpleCNN(nn.Module):
    """Compact CNN for I/Q modulation classification."""

    def __init__(
        self,
        num_classes: int,
        input_channels: int = 2,
        sample_length: int = 128,
        dropout: float = 0.2,
        hidden_dim: int = 128,
    ) -> None:
        super().__init__()
        if num_classes <= 0:
            raise ValueError("num_classes must be positive")
        if input_channels <= 0:
            raise ValueError("input_channels must be positive")
        if sample_length <= 0:
            raise ValueError("sample_length must be positive")

        self.num_classes = num_classes
        self.input_channels = input_channels
        self.sample_length = sample_length

        self.features = nn.Sequential(
            nn.Conv1d(input_channels, 32, kernel_size=7, padding=3, bias=False),
            nn.BatchNorm1d(32),
            nn.ReLU(inplace=True),
            nn.MaxPool1d(kernel_size=2),
            nn.Conv1d(32, 64, kernel_size=5, padding=2, bias=False),
            nn.BatchNorm1d(64),
            nn.ReLU(inplace=True),
            nn.MaxPool1d(kernel_size=2),
            nn.Conv1d(64, hidden_dim, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm1d(hidden_dim),
            nn.ReLU(inplace=True),
            nn.AdaptiveAvgPool1d(1),
        )
        self.classifier = nn.Sequential(
            nn.Flatten(),
            nn.Dropout(p=dropout),
            nn.Linear(hidden_dim, num_classes),
        )

    def forward(self, inputs: Tensor) -> Tensor:
        if inputs.ndim != 3:
            raise ValueError(
                f"SimpleCNN expects a 3D tensor shaped [batch, channels, length], got {inputs.shape}"
            )
        features = self.features(inputs)
        return self.classifier(features)
