"""Legacy-compatible floating likelihood estimates, never actual codec evidence."""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Literal

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch import Tensor

LIKELIHOOD_ABI = "bimamba-legacy-estimated-gaussian-bin-mass-v1"
EstimatedSemantic = Literal["estimated_diagnostic"]


@dataclass(frozen=True, slots=True)
class LegacyEstimatedLikelihoodProfile:
    z_initial_log_scale: float
    minimum_scale: float
    maximum_scale: float
    minimum_probability: float

    def __post_init__(self) -> None:
        values = (
            self.z_initial_log_scale,
            self.minimum_scale,
            self.maximum_scale,
            self.minimum_probability,
        )
        if not all(math.isfinite(value) for value in values):
            raise ValueError("estimated likelihood profile values must be finite")
        if self.minimum_scale <= 0 or self.maximum_scale < self.minimum_scale:
            raise ValueError("estimated likelihood scale bounds are invalid")
        if not 0 < self.minimum_probability <= 1:
            raise ValueError("estimated likelihood probability floor must be in (0,1]")


@dataclass(frozen=True, slots=True)
class EstimatedLikelihood:
    values: Tensor
    family: str
    minimum_probability: float
    semantic: EstimatedSemantic = "estimated_diagnostic"
    is_actual_codec_evidence: bool = False


def gaussian_cdf_fp32(tensor: Tensor) -> Tensor:
    value = tensor.float()
    return 0.5 * (1.0 + torch.erf(value / 1.41421356237))


def gaussian_bin_mass_estimate(
    quantized: Tensor,
    mean: Tensor,
    scale: Tensor,
    *,
    minimum_probability: float,
    family: str = "legacy_gaussian_mean_scale_estimate",
) -> EstimatedLikelihood:
    """Return the characterized FP32 Gaussian bin mass as an estimate only."""

    if quantized.shape != mean.shape:
        raise ValueError("estimated likelihood mean must match quantized values")
    if scale.shape != quantized.shape and scale.shape != (
        1,
        quantized.shape[1],
        1,
        1,
        1,
    ):
        raise ValueError("estimated likelihood scale is not broadcast-compatible")
    if not math.isfinite(minimum_probability) or not 0 < minimum_probability <= 1:
        raise ValueError("estimated likelihood probability floor must be in (0,1]")
    value = quantized.float()
    center = mean.float()
    safe_scale = torch.clamp(scale.float(), min=1e-6)
    upper = (value + 0.5 - center) / safe_scale
    lower = (value - 0.5 - center) / safe_scale
    probability = gaussian_cdf_fp32(upper) - gaussian_cdf_fp32(lower)
    probability = torch.clamp(probability, min=minimum_probability)
    return EstimatedLikelihood(
        values=probability,
        family=family,
        minimum_probability=minimum_probability,
    )


def positive_scale_from_parameter(
    raw_scale: Tensor, profile: LegacyEstimatedLikelihoodProfile
) -> Tensor:
    scale = F.softplus(raw_scale.float()) + 1e-6
    return torch.clamp(scale, min=profile.minimum_scale, max=profile.maximum_scale)


class LegacyFactorizedGaussianZ(nn.Module):
    """Characterized z estimate; explicitly not the pinned entropy bottleneck."""

    def __init__(self, channels: int, profile: LegacyEstimatedLikelihoodProfile) -> None:
        super().__init__()
        if isinstance(channels, bool) or not isinstance(channels, int) or channels <= 0:
            raise ValueError("z channels must be a positive integer")
        self.profile = profile
        self.log_scale = nn.Parameter(
            torch.full((1, channels, 1, 1, 1), profile.z_initial_log_scale)
        )

    def scale(self) -> Tensor:
        return positive_scale_from_parameter(self.log_scale, self.profile)

    def forward(self, z_hat: Tensor) -> EstimatedLikelihood:
        if z_hat.ndim != 5 or z_hat.shape[1] != self.log_scale.shape[1]:
            raise ValueError("z estimate requires [B,C_z,D,H,W]")
        return gaussian_bin_mass_estimate(
            z_hat,
            torch.zeros_like(z_hat),
            self.scale(),
            minimum_probability=self.profile.minimum_probability,
            family="legacy_factorized_gaussian_z_estimate",
        )
