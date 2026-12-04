"""Unclamped linear reconstruction head for the frozen joint CNN."""

from __future__ import annotations

from typing import cast

import torch.nn as nn
from torch import Tensor

from .blocks3d import _positive_channels


class LinearReconstructionHead3D(nn.Module):
    """Final trilinear upsample and convolution with no output activation."""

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

    def forward(self, tensor: Tensor) -> Tensor:
        return cast(Tensor, self.conv(self.up(tensor)))
