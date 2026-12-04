"""Honest names and explicit denominators for floating rate estimates."""

from __future__ import annotations

import math
from collections.abc import Sequence

import torch
from torch import Tensor

from .contracts import EntropyEstimate
from .likelihoods import EstimatedLikelihood


def scalar_sample_count_from_bcdhw(shape: Sequence[int]) -> int:
    if len(shape) != 5:
        raise ValueError("scalar-sample shape must be [B,C,D,H,W]")
    if any(isinstance(value, bool) or not isinstance(value, int) or value <= 0 for value in shape):
        raise ValueError("scalar-sample dimensions must be positive integers")
    return math.prod(shape)


def estimated_bits_per_scalar_sample(
    likelihoods: Sequence[EstimatedLikelihood], scalar_sample_count: int
) -> Tensor:
    """Sum floating `-log2(p)` estimates over an explicit scalar-sample count."""

    if (
        isinstance(scalar_sample_count, bool)
        or not isinstance(scalar_sample_count, int)
        or scalar_sample_count <= 0
    ):
        raise ValueError("scalar sample count must be a positive integer")
    if not likelihoods:
        raise ValueError("at least one estimated likelihood is required")
    total: Tensor | None = None
    for likelihood in likelihoods:
        if likelihood.semantic != "estimated_diagnostic" or likelihood.is_actual_codec_evidence:
            raise ValueError("rate helper accepts floating estimated diagnostics only")
        values = likelihood.values.float()
        if values.numel() == 0 or not torch.all(torch.isfinite(values)) or torch.any(values <= 0):
            raise ValueError("estimated likelihood values must be finite and positive")
        bits = -torch.log2(values).sum()
        total = bits if total is None else total + bits
    if total is None:
        raise AssertionError("nonempty likelihood sequence produced no estimate")
    return total / float(scalar_sample_count)


def entropy_estimated_bits_per_scalar_sample(
    estimates: Sequence[EntropyEstimate],
    scalar_sample_count: int,
) -> Tensor:
    """Sum wrapper-native floating estimates over an explicit scalar count."""

    if (
        isinstance(scalar_sample_count, bool)
        or not isinstance(scalar_sample_count, int)
        or scalar_sample_count <= 0
    ):
        raise ValueError("scalar sample count must be a positive integer")
    if not estimates:
        raise ValueError("at least one entropy estimate is required")
    total: Tensor | None = None
    for estimate in estimates:
        if not isinstance(estimate, EntropyEstimate):
            raise TypeError("wrapper-native rate accepts EntropyEstimate records only")
        if estimate.semantic != "estimated_diagnostic" or estimate.is_actual_codec_evidence:
            raise ValueError("rate helper accepts floating estimated diagnostics only")
        likelihood = estimate.likelihood.float()
        if (
            likelihood.numel() == 0
            or not bool(torch.all(torch.isfinite(likelihood)).item())
            or bool(torch.any(likelihood <= 0).item())
        ):
            raise ValueError("entropy likelihoods must be finite and positive")
        bits = -torch.log2(likelihood).sum()
        total = bits if total is None else total + bits
    if total is None:
        raise AssertionError("nonempty entropy estimate sequence produced no estimate")
    return total / float(scalar_sample_count)
