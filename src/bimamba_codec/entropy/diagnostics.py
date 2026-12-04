"""Typed numerical diagnostics for floating estimated-likelihood paths."""

from __future__ import annotations

from dataclasses import dataclass

from torch import Tensor

from .likelihoods import EstimatedLikelihood


@dataclass(frozen=True, slots=True)
class ForwardDiagnostics:
    y_likelihood_mean: Tensor
    z_likelihood_mean: Tensor
    y_scale_minimum: Tensor
    y_scale_mean: Tensor
    y_scale_maximum: Tensor
    z_scale_minimum: Tensor
    z_scale_mean: Tensor
    z_scale_maximum: Tensor
    y_probability_floor_ratio: Tensor
    z_probability_floor_ratio: Tensor


def _floor_ratio(likelihood: EstimatedLikelihood) -> Tensor:
    values = likelihood.values.float()
    return (values <= likelihood.minimum_probability * 1.0001).float().mean()


def build_forward_diagnostics(
    y_likelihood: EstimatedLikelihood,
    z_likelihood: EstimatedLikelihood,
    y_scale: Tensor,
    z_scale: Tensor,
) -> ForwardDiagnostics:
    y_values = y_likelihood.values.float()
    z_values = z_likelihood.values.float()
    y_scale_fp32 = y_scale.float()
    z_scale_fp32 = z_scale.float()
    return ForwardDiagnostics(
        y_likelihood_mean=y_values.mean(),
        z_likelihood_mean=z_values.mean(),
        y_scale_minimum=y_scale_fp32.min(),
        y_scale_mean=y_scale_fp32.mean(),
        y_scale_maximum=y_scale_fp32.max(),
        z_scale_minimum=z_scale_fp32.min(),
        z_scale_mean=z_scale_fp32.mean(),
        z_scale_maximum=z_scale_fp32.max(),
        y_probability_floor_ratio=_floor_ratio(y_likelihood),
        z_probability_floor_ratio=_floor_ratio(z_likelihood),
    )
