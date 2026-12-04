"""Specified bias-free stride-two SIDE2 core; no pretrained weights included."""
from __future__ import annotations
import torch
from torch import nn
from clarity1.model import shuffle3d


class Side2Decoder(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.hidden = nn.Conv3d(16, 16, 3, padding=1, bias=False)
        self.activation = nn.GELU()
        self.output_phase = nn.Conv3d(16, 32, 3, padding=1, bias=False)
        nn.init.zeros_(self.output_phase.weight)

    def forward(self, side: torch.Tensor) -> torch.Tensor:
        if side.ndim != 5 or side.shape[1] != 16 or side.dtype != torch.float32:
            raise ValueError('Expected an FP32 N,16,D,H,W saved SIDE2 code')
        return shuffle3d(self.output_phase(self.activation(self.hidden(side))))


class Side2Core(nn.Module):
    """29,376 parameters. The frozen SIDE4 reconstruction is supplied separately."""
    def __init__(self) -> None:
        super().__init__()
        self.encoder = nn.Sequential(
            nn.Conv3d(4, 16, 3, stride=2, padding=1, bias=False),
            nn.GELU(),
            nn.Conv3d(16, 16, 3, padding=1, bias=False),
        )
        self.decoder = Side2Decoder()

    def encode_residual(self, residual: torch.Tensor) -> torch.Tensor:
        if (residual.ndim != 5 or residual.shape[1] != 4
                or residual.dtype != torch.float32
                or any(n % 2 for n in residual.shape[-3:])):
            raise ValueError('Expected FP32 N,4,D,H,W residual with even spatial sizes')
        return self.encoder(residual)

    def decode_correction(self, side: torch.Tensor) -> torch.Tensor:
        return self.decoder(side)

    def forward(self, source: torch.Tensor, frozen_side4: torch.Tensor) -> torch.Tensor:
        if source.shape != frozen_side4.shape or source.dtype != frozen_side4.dtype:
            raise ValueError('Source and frozen SIDE4 reconstruction must match')
        return frozen_side4 + self.decode_correction(self.encode_residual(source - frozen_side4))
