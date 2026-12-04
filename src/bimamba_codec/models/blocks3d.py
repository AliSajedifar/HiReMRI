"""Characterized 3D convolution and hidden upsampling blocks."""

from __future__ import annotations

from typing import cast

import torch
import torch.nn as nn
from torch import Tensor


def _positive_channels(value: int, label: str) -> int:
    if isinstance(value, bool) or not isinstance(value, int) or value <= 0:
        raise ValueError(f"{label} must be a positive integer")
    return value


class ConvBlock3D(nn.Module):
    """Legacy-compatible Conv3d followed by GELU."""

    def __init__(self, in_channels: int, out_channels: int, stride: int = 1) -> None:
        super().__init__()
        in_channels = _positive_channels(in_channels, "input channels")
        out_channels = _positive_channels(out_channels, "output channels")
        stride = _positive_channels(stride, "stride")
        self.conv = nn.Conv3d(
            in_channels,
            out_channels,
            kernel_size=3,
            stride=stride,
            padding=1,
        )
        self.act = nn.GELU()

    def forward(self, tensor: Tensor) -> Tensor:
        return cast(Tensor, self.act(self.conv(tensor)))


class UpsampleBlock3D(nn.Module):
    """Legacy-compatible hidden trilinear upsample, Conv3d, and GELU."""

    def __init__(self, in_channels: int, out_channels: int, stride: int = 2) -> None:
        super().__init__()
        in_channels = _positive_channels(in_channels, "input channels")
        out_channels = _positive_channels(out_channels, "output channels")
        stride = _positive_channels(stride, "stride")
        self.up = nn.Upsample(
            scale_factor=stride,
            mode="trilinear",
            align_corners=False,
        )
        self.conv = nn.Conv3d(in_channels, out_channels, kernel_size=3, stride=1, padding=1)
        self.act = nn.GELU()

    def forward(self, tensor: Tensor) -> Tensor:
        return cast(Tensor, self.act(self.conv(self.up(tensor))))


def require_float_5d(tensor: Tensor, label: str) -> None:
    """Fail closed on tensors outside the model's floating `[B,C,D,H,W]` contract."""

    if tensor.ndim != 5:
        raise ValueError(f"{label} must have shape [B,C,D,H,W]")
    if not torch.is_floating_point(tensor):
        raise TypeError(f"{label} must be a floating tensor")
