"""Lightweight 1D ResNet variants for AMR."""

from __future__ import annotations

import torch
from torch import Tensor, nn


class ResidualBlock1D(nn.Module):
    """Small residual block for 1D I/Q signals."""

    expansion = 1

    def __init__(self, in_channels: int, out_channels: int, stride: int = 1) -> None:
        super().__init__()
        self.conv1 = nn.Conv1d(
            in_channels,
            out_channels,
            kernel_size=3,
            stride=stride,
            padding=1,
            bias=False,
        )
        self.bn1 = nn.BatchNorm1d(out_channels)
        self.relu = nn.ReLU(inplace=True)
        self.conv2 = nn.Conv1d(
            out_channels,
            out_channels,
            kernel_size=3,
            stride=1,
            padding=1,
            bias=False,
        )
        self.bn2 = nn.BatchNorm1d(out_channels)

        if stride != 1 or in_channels != out_channels:
            self.shortcut = nn.Sequential(
                nn.Conv1d(in_channels, out_channels, kernel_size=1, stride=stride, bias=False),
                nn.BatchNorm1d(out_channels),
            )
        else:
            self.shortcut = nn.Identity()

    def forward(self, inputs: Tensor) -> Tensor:
        residual = self.shortcut(inputs)
        outputs = self.conv1(inputs)
        outputs = self.bn1(outputs)
        outputs = self.relu(outputs)
        outputs = self.conv2(outputs)
        outputs = self.bn2(outputs)
        outputs = outputs + residual
        return self.relu(outputs)


class LightweightResNet1D(nn.Module):
    """Compact ResNet-style classifier for [N, 2, L] I/Q tensors."""

    def __init__(
        self,
        num_classes: int,
        input_channels: int = 2,
        sample_length: int = 128,
        widths: tuple[int, int, int] = (32, 64, 128),
        blocks_per_stage: int = 2,
        dropout: float = 0.2,
    ) -> None:
        super().__init__()
        if num_classes <= 0:
            raise ValueError("num_classes must be positive")
        if input_channels <= 0:
            raise ValueError("input_channels must be positive")
        if sample_length <= 0:
            raise ValueError("sample_length must be positive")
        if blocks_per_stage <= 0:
            raise ValueError("blocks_per_stage must be positive")
        if len(widths) != 3:
            raise ValueError("widths must contain exactly three stage widths")

        self.num_classes = num_classes
        self.input_channels = input_channels
        self.sample_length = sample_length

        stem_width = widths[0]
        self.stem = nn.Sequential(
            nn.Conv1d(input_channels, stem_width, kernel_size=7, stride=1, padding=3, bias=False),
            nn.BatchNorm1d(stem_width),
            nn.ReLU(inplace=True),
        )

        self.stage1 = self._make_stage(stem_width, widths[0], blocks_per_stage, stride=1)
        self.stage2 = self._make_stage(widths[0], widths[1], blocks_per_stage, stride=2)
        self.stage3 = self._make_stage(widths[1], widths[2], blocks_per_stage, stride=2)
        self.pool = nn.AdaptiveAvgPool1d(1)
        self.dropout = nn.Dropout(dropout)
        self.fc = nn.Linear(widths[2], num_classes)

    @staticmethod
    def _make_stage(
        in_channels: int,
        out_channels: int,
        blocks_per_stage: int,
        stride: int,
    ) -> nn.Sequential:
        blocks: list[nn.Module] = [ResidualBlock1D(in_channels, out_channels, stride=stride)]
        for _ in range(1, blocks_per_stage):
            blocks.append(ResidualBlock1D(out_channels, out_channels, stride=1))
        return nn.Sequential(*blocks)

    def forward(self, inputs: Tensor) -> Tensor:
        if inputs.ndim != 3:
            raise ValueError(
                "LightweightResNet1D expects a 3D tensor shaped "
                f"[batch, channels, length], got {inputs.shape}"
            )
        outputs = self.stem(inputs)
        outputs = self.stage1(outputs)
        outputs = self.stage2(outputs)
        outputs = self.stage3(outputs)
        outputs = self.pool(outputs)
        outputs = torch.flatten(outputs, start_dim=1)
        outputs = self.dropout(outputs)
        return self.fc(outputs)
