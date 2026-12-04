"""Explicit pre-codec quantization modes for estimated training/evaluation paths."""

from __future__ import annotations

from dataclasses import dataclass
from enum import StrEnum

import torch
from torch import Tensor


class QuantizationMode(StrEnum):
    TRAINING_ESTIMATE = "training_estimate_uniform_noise"
    HARD = "hard_round"
    IDENTITY_TEST_ONLY = "identity_test_only"


@dataclass(frozen=True, slots=True)
class QuantizationResult:
    value: Tensor
    centered_value: Tensor
    mode: QuantizationMode
    is_coder_output: bool = False


def quantize_estimate(
    tensor: Tensor,
    mode: QuantizationMode,
    *,
    mean: Tensor | None = None,
    generator: torch.Generator | None = None,
) -> QuantizationResult:
    """Apply characterized noise/rounding without claiming an integer coder ABI."""

    if not torch.is_floating_point(tensor):
        raise TypeError("quantization requires a floating tensor")
    if mean is not None and (mean.shape != tensor.shape or mean.dtype != tensor.dtype):
        raise ValueError("quantization mean must match the tensor shape and dtype")
    centered = tensor if mean is None else tensor - mean
    if mode is QuantizationMode.TRAINING_ESTIMATE:
        noise = torch.empty_like(centered).uniform_(-0.5, 0.5, generator=generator)
        centered_value = centered + noise
    elif mode is QuantizationMode.HARD:
        centered_value = torch.round(centered)
    elif mode is QuantizationMode.IDENTITY_TEST_ONLY:
        centered_value = centered
    else:
        raise ValueError(f"unsupported quantization mode: {mode!r}")
    value = centered_value if mean is None else centered_value + mean
    return QuantizationResult(value=value, centered_value=centered_value, mode=mode)
