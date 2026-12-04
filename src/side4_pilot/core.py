"""The supplied four-convolution SIDE4 core, using the existing phase mapping."""
import torch
from torch import nn
from clarity1.model import shuffle3d


class Side4Decoder(nn.Module):
    """Decoder receives a saved side code, never a source residual."""
    def __init__(self):
        super().__init__()
        self.expand = nn.Conv3d(16, 64, 3, padding=1)
        self.activation = nn.GELU()
        self.output_phase = nn.Conv3d(8, 32, 3, padding=1)
        nn.init.zeros_(self.output_phase.weight)
        nn.init.zeros_(self.output_phase.bias)

    def decode_correction(self, side):
        if side.ndim != 5 or side.shape[1] != 16 or side.dtype != torch.float32:
            raise ValueError('Expected FP32 N,16,D,H,W saved side code')
        return shuffle3d(self.output_phase(self.activation(shuffle3d(self.expand(side)))))


class Side4Core(nn.Module):
    """43,328 trainable parameters; default initialization order matches reference."""
    def __init__(self):
        super().__init__()
        self.encoder = nn.Sequential(nn.Conv3d(4, 16, 3, stride=2, padding=1), nn.GELU(),
                                     nn.Conv3d(16, 16, 3, stride=2, padding=1))
        self.decoder = Side4Decoder()

    def encode_residual(self, residual):
        if (residual.ndim != 5 or residual.shape[1] != 4 or residual.dtype != torch.float32
                or any(v % 4 for v in residual.shape[-3:])):
            raise ValueError('Expected FP32 N,4,D,H,W residual divisible by four')
        return self.encoder(residual)

    def decode_correction(self, side):
        return self.decoder.decode_correction(side)

    def forward(self, source, frozen_base):
        if source.shape != frozen_base.shape:
            raise ValueError('Source and base geometry differs')
        return frozen_base + self.decode_correction(self.encode_residual(source - frozen_base))
