"""Frozen joint four-modality 3D CNN hyperprior stage interfaces."""

from __future__ import annotations

from dataclasses import dataclass
from typing import TypeAlias, cast

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch import Tensor

from bimamba_codec.entropy.compressai_backend import (
    EntropyBackendNonfiniteError,
    FactorizedEntropyBottleneck3D,
    GaussianMeanScaleConditional3D,
)
from bimamba_codec.entropy.contracts import (
    EntropyEstimate,
    EntropyEstimateMode,
    EntropyHardMode,
    HardEntropyResult,
)
from bimamba_codec.entropy.rng import (
    Y_ENTROPY_NOISE,
    Z_ENTROPY_NOISE,
    EntropyGeneratorName,
    EntropyGeneratorPair,
    NamedEntropyGenerator,
    require_entropy_generator_name,
)

from .blocks3d import ConvBlock3D, UpsampleBlock3D, require_float_5d
from .heads import LinearReconstructionHead3D

MODEL_ABI = "bimamba-joint-cnn-hyperprior-v2"
FORWARD_OUTPUT_ABI = "bimamba-joint-cnn-forward-output-v1"
RAW_SCALE_MAPPING_ABI = "bimamba-h-s-softplus-fp32-plus-1e-6-v1"
METHOD_ID = "joint_cnn_hyperprior"
MODALITY_ORDER = ("t1n", "t1c", "t2w", "t2f")
INPUT_CHANNELS = 4
C_Y = 192
C_Z = 128
BASE_CHANNELS = 64
MAIN_STRIDE = 16
HYPER_STRIDE = 2
AUDITED_TOTAL_STRIDE = MAIN_STRIDE * HYPER_STRIDE
H_S_OUT_CHANNELS = 2 * C_Y
RECONSTRUCTION_ACTIVATION = "linear"
CONTEXT_PROFILE = "cnn_none"

EntropyForwardMode: TypeAlias = EntropyEstimateMode | EntropyHardMode
EntropyForwardResult: TypeAlias = EntropyEstimate | HardEntropyResult


@dataclass(frozen=True, slots=True)
class GaussianParameters:
    raw_h_s: Tensor
    mean: Tensor
    scale: Tensor


@dataclass(frozen=True, slots=True)
class JointCNNForwardOutput:
    entropy_mode: EntropyForwardMode
    x_hat: Tensor
    y: Tensor
    z: Tensor
    y_parameters: GaussianParameters
    z_entropy: EntropyForwardResult
    y_entropy: EntropyForwardResult


class JointCNNHyperprior3D(nn.Module):
    """Joint C=4 CNN baseline with explicit pre-codec stage boundaries."""

    def __init__(
        self,
        z_entropy: FactorizedEntropyBottleneck3D,
        y_entropy: GaussianMeanScaleConditional3D,
    ) -> None:
        super().__init__()

        self.g_a = nn.Sequential(
            ConvBlock3D(INPUT_CHANNELS, BASE_CHANNELS, stride=2),
            ConvBlock3D(BASE_CHANNELS, BASE_CHANNELS, stride=1),
            ConvBlock3D(BASE_CHANNELS, C_Y, stride=2),
            ConvBlock3D(C_Y, C_Y, stride=1),
            ConvBlock3D(C_Y, C_Y, stride=2),
            ConvBlock3D(C_Y, C_Y, stride=2),
        )
        self.h_a = nn.Sequential(
            ConvBlock3D(C_Y, C_Z, stride=2),
            ConvBlock3D(C_Z, C_Z, stride=1),
            ConvBlock3D(C_Z, C_Z, stride=1),
        )
        self.h_s = nn.Sequential(
            UpsampleBlock3D(C_Z, C_Z, stride=2),
            ConvBlock3D(C_Z, C_Z, stride=1),
            ConvBlock3D(C_Z, C_Z, stride=1),
            ConvBlock3D(C_Z, C_Z, stride=1),
            nn.Conv3d(C_Z, H_S_OUT_CHANNELS, kernel_size=1),
        )
        self.g_s = nn.Sequential(
            UpsampleBlock3D(C_Y, C_Y, stride=2),
            ConvBlock3D(C_Y, C_Y, stride=1),
            UpsampleBlock3D(C_Y, C_Y, stride=2),
            ConvBlock3D(C_Y, C_Y, stride=1),
            UpsampleBlock3D(C_Y, BASE_CHANNELS, stride=2),
            ConvBlock3D(BASE_CHANNELS, BASE_CHANNELS, stride=1),
            LinearReconstructionHead3D(BASE_CHANNELS, INPUT_CHANNELS, stride=2),
        )
        self.z_entropy = z_entropy
        self.y_entropy = y_entropy

    @staticmethod
    def _validate_input(tensor: Tensor) -> None:
        require_float_5d(tensor, "x")
        if tensor.shape[1] != INPUT_CHANNELS:
            raise ValueError("joint CNN input must have exactly four channels")
        if any(length <= 0 or length % AUDITED_TOTAL_STRIDE for length in tensor.shape[2:]):
            raise ValueError(
                "joint CNN spatial dimensions must be positive and divisible by the "
                f"audited total stride {AUDITED_TOTAL_STRIDE}"
            )

    @staticmethod
    def _validate_stage(tensor: Tensor, channels: int, label: str) -> None:
        require_float_5d(tensor, label)
        if tensor.shape[1] != channels:
            raise ValueError(f"{label} must have {channels} channels")

    def analyze(self, tensor: Tensor) -> Tensor:
        self._validate_input(tensor)
        result = cast(Tensor, self.g_a(tensor))
        expected = tuple(length // MAIN_STRIDE for length in tensor.shape[2:])
        if result.shape[1] != C_Y or tuple(result.shape[2:]) != expected:
            raise RuntimeError("g_a violated the frozen main-latent tensor contract")
        return result

    def hyper_analyze(self, y: Tensor) -> Tensor:
        self._validate_stage(y, C_Y, "y")
        z = cast(Tensor, self.h_a(y))
        if z.shape[1] != C_Z:
            raise RuntimeError("h_a violated the frozen hyperlatent channel contract")
        return z

    def quantize_z(
        self,
        z: Tensor,
        mode: EntropyForwardMode,
        *,
        generator: NamedEntropyGenerator | None = None,
    ) -> EntropyForwardResult:
        self._validate_stage(z, C_Z, "z")
        self._validate_stage_entropy_mode(mode, generator, expected_name=Z_ENTROPY_NOISE)
        if mode is EntropyEstimateMode.DETERMINISTIC or mode is EntropyEstimateMode.TRAINING:
            return self.z_entropy.estimate(z, mode=mode, generator=generator)
        return self.z_entropy.hard(z)

    def context_from_decoded_z(self, z_hat: Tensor) -> Tensor:
        self._validate_stage(z_hat, C_Z, "z_hat")
        return z_hat

    def y_parameters(self, z_context: Tensor) -> GaussianParameters:
        self._validate_stage(z_context, C_Z, "z_context")
        raw = cast(Tensor, self.h_s(z_context))
        if raw.shape[1] != H_S_OUT_CHANNELS:
            raise RuntimeError("h_s violated the frozen 384-channel output contract")
        mean, raw_scale = raw.chunk(2, dim=1)
        scale = F.softplus(raw_scale.float()) + 1e-6
        return GaussianParameters(raw_h_s=raw, mean=mean, scale=scale)

    def quantize_y(
        self,
        y: Tensor,
        scale: Tensor,
        *,
        mean: Tensor,
        mode: EntropyForwardMode,
        generator: NamedEntropyGenerator | None = None,
    ) -> EntropyForwardResult:
        self._validate_stage(y, C_Y, "y")
        if mean.shape != y.shape or scale.shape != y.shape:
            raise ValueError("y mean and scale must have the exact y tensor shape")
        self._validate_stage_entropy_mode(mode, generator, expected_name=Y_ENTROPY_NOISE)
        if mode is EntropyEstimateMode.DETERMINISTIC or mode is EntropyEstimateMode.TRAINING:
            return self.y_entropy.estimate(
                y,
                scale,
                means=mean,
                mode=mode,
                generator=generator,
            )
        return self.y_entropy.hard(y, scale, means=mean)

    def synthesize(self, y_hat: Tensor) -> Tensor:
        self._validate_stage(y_hat, C_Y, "y_hat")
        result = cast(Tensor, self.g_s(y_hat))
        if result.shape[1] != INPUT_CHANNELS:
            raise RuntimeError("g_s violated the frozen four-channel output contract")
        return result

    def forward(
        self,
        tensor: Tensor,
        mode: EntropyForwardMode,
        *,
        entropy_generators: EntropyGeneratorPair | None = None,
    ) -> JointCNNForwardOutput:
        self._validate_entropy_mode(mode, entropy_generators)
        z_generator = entropy_generators.z_entropy_noise if entropy_generators is not None else None
        y_generator = entropy_generators.y_entropy_noise if entropy_generators is not None else None
        y = self.analyze(tensor)
        z = self.hyper_analyze(y)
        z_entropy = self.quantize_z(z, mode, generator=z_generator)
        z_context = self.context_from_decoded_z(self._dequantized_value(z_entropy))
        parameters = self.y_parameters(z_context)
        if parameters.mean.shape != y.shape:
            raise ValueError(
                "h_s spatial output does not match y; no implicit crop, resize, or retry pad is allowed"
            )
        y_entropy = self.quantize_y(
            y,
            parameters.scale,
            mean=parameters.mean,
            mode=mode,
            generator=y_generator,
        )
        x_hat = self.synthesize(self._dequantized_value(y_entropy))
        if x_hat.shape != tensor.shape:
            raise RuntimeError("joint CNN reconstruction shape differs from its input")
        return JointCNNForwardOutput(
            entropy_mode=mode,
            x_hat=x_hat,
            y=y,
            z=z,
            y_parameters=parameters,
            z_entropy=z_entropy,
            y_entropy=y_entropy,
        )

    def named_entropy_auxiliary_parameters(self) -> tuple[tuple[str, nn.Parameter], ...]:
        """Return exactly the registered z entropy quantiles under model names."""

        parameters = tuple(
            (f"z_entropy.{name}", parameter)
            for name, parameter in self.z_entropy.named_auxiliary_parameters()
        )
        if tuple(name for name, _ in parameters) != ("z_entropy._backend.quantiles",):
            raise RuntimeError(
                "model auxiliary parameter must be exactly z_entropy._backend.quantiles"
            )
        live_parameters = dict(self.named_parameters(remove_duplicate=False))
        for name, parameter in parameters:
            if live_parameters.get(name) is not parameter:
                raise RuntimeError("model auxiliary parameter identity does not match registration")
            if not parameter.requires_grad or parameter.dtype != torch.float32:
                raise RuntimeError("model auxiliary quantiles must be trainable FP32")
        return parameters

    def entropy_auxiliary_loss(self) -> Tensor:
        """Return the separate z-quantile objective; never a main RD loss term."""

        loss = self.z_entropy.auxiliary_loss()
        if (
            loss.ndim != 0
            or loss.dtype != torch.float32
            or not loss.requires_grad
        ):
            raise RuntimeError(
                "model entropy auxiliary loss must be finite differentiable scalar FP32"
            )
        if not bool(torch.isfinite(loss).item()):
            raise EntropyBackendNonfiniteError("model entropy auxiliary loss must be finite")
        return loss

    def _validate_entropy_mode(
        self,
        mode: EntropyForwardMode,
        entropy_generators: EntropyGeneratorPair | None,
    ) -> None:
        if mode is EntropyEstimateMode.TRAINING:
            if not self.training:
                raise ValueError("training entropy mode requires model.train()")
            if entropy_generators is None:
                raise ValueError("training entropy mode requires EntropyGeneratorPair")
            if not isinstance(entropy_generators, EntropyGeneratorPair):
                raise TypeError("training entropy mode requires EntropyGeneratorPair")
            entropy_generators.validate()
            return
        if mode not in {EntropyEstimateMode.DETERMINISTIC, EntropyHardMode.EVALUATION}:
            raise ValueError(f"unsupported entropy mode: {mode!r}")
        if entropy_generators is not None:
            raise ValueError("deterministic and hard entropy modes forbid training generators")
        if self.training:
            raise ValueError("deterministic and hard entropy modes require eval mode")

    def _validate_stage_entropy_mode(
        self,
        mode: EntropyForwardMode,
        generator: NamedEntropyGenerator | None,
        *,
        expected_name: EntropyGeneratorName,
    ) -> None:
        if mode is EntropyEstimateMode.TRAINING:
            if not self.training:
                raise ValueError("training entropy mode requires model.train()")
            if generator is None:
                raise ValueError("training entropy stage requires its named generator")
            require_entropy_generator_name(generator, expected_name)
            return
        if mode not in {EntropyEstimateMode.DETERMINISTIC, EntropyHardMode.EVALUATION}:
            raise ValueError(f"unsupported entropy mode: {mode!r}")
        if generator is not None:
            raise ValueError("deterministic and hard entropy stages forbid training generators")
        if self.training:
            raise ValueError("deterministic and hard entropy modes require eval mode")

    @staticmethod
    def _dequantized_value(result: EntropyForwardResult) -> Tensor:
        if isinstance(result, EntropyEstimate):
            return result.value
        return result.dequantized
