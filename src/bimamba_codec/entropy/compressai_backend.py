"""Narrow project-owned wrappers around exact CompressAI entropy classes.

The module imports CompressAI only when a caller requests a real backend. Tests
inject synthetic ``nn.Module`` doubles, so repository validation neither
installs nor imports the external dependency. No coder method is forwarded.
"""

from __future__ import annotations

from collections.abc import Callable, Mapping
from importlib import import_module, metadata
from typing import Final, cast

import torch
import torch.nn as nn
from torch import Tensor

from .contracts import (
    EntropyEstimate,
    EntropyEstimateMode,
    EntropyIndexes,
    EntropyStateManifest,
    EntropyTableFreshness,
    HardEntropyResult,
)
from .rng import (
    Y_ENTROPY_NOISE,
    Z_ENTROPY_NOISE,
    EntropyGeneratorName,
    NamedEntropyGenerator,
    require_entropy_generator_name,
    run_entropy_training_operation,
)
from .state import build_entropy_state_manifest
from .symbols import channel_indexes, residual_symbols

COMPRESSAI_VERSION: Final = "1.2.8"
C_Y: Final = 192
C_Z: Final = 128
FACTORIZED_WRAPPER_ABI: Final = "bimamba-compressai-factorized-3d-wrapper-v1"
GAUSSIAN_WRAPPER_ABI: Final = "bimamba-compressai-gaussian-3d-wrapper-v1"
FACTORIZED_FAMILY: Final = "pinned_factorized_entropy_bottleneck"
GAUSSIAN_FAMILY: Final = "pinned_gaussian_mean_scale_conditional"

_EB_REQUIRED_OPTIONS = frozenset(
    {
        "tail_mass",
        "init_scale",
        "filters",
        "likelihood_bound",
        "entropy_coder",
        "entropy_coder_precision",
    }
)
_GC_REQUIRED_OPTIONS = frozenset(
    {
        "scale_table",
        "scale_bound",
        "tail_mass",
        "likelihood_bound",
        "entropy_coder",
        "entropy_coder_precision",
    }
)


class EntropyBackendError(RuntimeError):
    """Base error for unavailable or incompatible entropy backends."""


class EntropyBackendUnavailableError(EntropyBackendError):
    """Raised when the exact admitted CompressAI dependency is unavailable."""


class EntropyBackendContractError(EntropyBackendError):
    """Raised when tensors or backend behavior violate the wrapper contract."""


class EntropyBackendNonfiniteError(EntropyBackendContractError):
    """Numeric NaN/Inf eligible for the training transaction's single replay."""


class FactorizedEntropyBottleneck3D(nn.Module):
    """Project boundary for a rank-5 CompressAI ``EntropyBottleneck``."""

    def __init__(
        self,
        *,
        backend_identity: str,
        backend_options: Mapping[str, object] | None = None,
        _backend: nn.Module | None = None,
    ) -> None:
        super().__init__()
        self._backend_identity = _require_identity(backend_identity)
        self._backend = _construct_backend(
            class_name="EntropyBottleneck",
            required_options=_EB_REQUIRED_OPTIONS,
            backend_options=backend_options,
            injected_backend=_backend,
            positional_arguments=(C_Z,),
        )

    @property
    def implementation_identity(self) -> str:
        """Return the portable implementation hash supplied at construction."""

        return self._backend_identity

    def estimate(
        self,
        inputs: Tensor,
        *,
        mode: EntropyEstimateMode = EntropyEstimateMode.DETERMINISTIC,
        generator: NamedEntropyGenerator | None = None,
    ) -> EntropyEstimate:
        """Return a deterministic or named-generator training estimate."""

        _validate_tensor(inputs, channels=C_Z, label="z")
        _validate_backend_device(self._backend, inputs.device)
        training = _validate_estimate_generator(
            mode,
            generator,
            expected_name=Z_ENTROPY_NOISE,
            reference=inputs,
        )

        def operation() -> tuple[Tensor, Tensor]:
            value, likelihood = _forward_pair(self._backend, inputs, training=training)
            _validate_pair(value, likelihood, reference=inputs, label="z estimate")
            return value, likelihood

        if training:
            if generator is None:
                raise AssertionError("validated z training mode has no generator")
            value, likelihood = run_entropy_training_operation(generator, operation)
        else:
            value, likelihood = operation()
        return EntropyEstimate(
            value=value,
            likelihood=likelihood,
            family=FACTORIZED_FAMILY,
            implementation_identity=self._backend_identity,
            mode=mode,
        )

    def hard(self, inputs: Tensor) -> HardEntropyResult:
        """Return model-side integer symbols and dequantized z without coding."""

        _validate_tensor(inputs, channels=C_Z, label="z")
        _validate_backend_device(self._backend, inputs.device)
        medians_method = _backend_method(self._backend, "_get_medians")
        medians = cast(Tensor, medians_method())
        expected_symbols = residual_symbols(inputs, medians.reshape(1, C_Z, 1, 1, 1))
        symbols = _factorized_quantize(self._backend, inputs, medians, mode="symbols")
        if symbols.dtype != torch.int32 or not torch.equal(symbols, expected_symbols):
            raise EntropyBackendContractError("z symbols violate the centered int32 contract")
        dequantized = _factorized_quantize(
            self._backend,
            inputs,
            medians,
            mode="dequantize",
        )
        _, likelihood = _forward_pair(self._backend, inputs, training=False)
        _validate_hard(symbols, dequantized, likelihood, reference=inputs, label="z hard")
        return HardEntropyResult(
            symbols=symbols,
            dequantized=dequantized,
            likelihood=likelihood,
            family=FACTORIZED_FAMILY,
            implementation_identity=self._backend_identity,
            indexes=EntropyIndexes(values=channel_indexes(inputs), family=FACTORIZED_FAMILY,
                                   implementation_identity=self._backend_identity),
        )

    def auxiliary_loss(self) -> Tensor:
        """Expose the backend quantile objective without constructing an optimizer."""

        loss = cast(Tensor, _backend_method(self._backend, "loss")())
        if (
            loss.ndim != 0
            or loss.dtype != torch.float32
            or not loss.requires_grad
        ):
            raise EntropyBackendContractError(
                "entropy auxiliary loss must be a finite differentiable scalar FP32 tensor"
            )
        if not bool(torch.isfinite(loss).item()):
            raise EntropyBackendNonfiniteError("entropy auxiliary loss must be finite")
        return loss

    def named_auxiliary_parameters(self) -> tuple[tuple[str, nn.Parameter], ...]:
        """Return the exact sorted backend quantile group."""

        parameters = tuple(
            (name, parameter)
            for name, parameter in sorted(self.named_parameters(), key=lambda item: item[0])
            if name.rsplit(".", 1)[-1] == "quantiles"
        )
        names = tuple(name for name, _ in parameters)
        if names != ("_backend.quantiles",):
            raise EntropyBackendContractError(
                "factorized auxiliary parameter must be exactly _backend.quantiles"
            )
        parameter = parameters[0][1]
        if not parameter.requires_grad or parameter.dtype != torch.float32:
            raise EntropyBackendContractError(
                "factorized quantiles must be trainable canonical FP32"
            )
        return parameters

    def state_manifest(
        self,
        *,
        table_freshness: EntropyTableFreshness = EntropyTableFreshness.UNINITIALIZED,
        source_state_sha256: str | None = None,
    ) -> EntropyStateManifest:
        """Return structural state identity without learned tensor values."""

        auxiliary_names = tuple(name for name, _ in self.named_auxiliary_parameters())
        return build_entropy_state_manifest(
            self,
            wrapper_abi=FACTORIZED_WRAPPER_ABI,
            backend_identity=self._backend_identity,
            auxiliary_parameter_names=auxiliary_names,
            table_freshness=table_freshness,
            source_state_sha256=source_state_sha256,
        )


class GaussianMeanScaleConditional3D(nn.Module):
    """Project boundary for a rank-5 CompressAI ``GaussianConditional``."""

    def __init__(
        self,
        *,
        backend_identity: str,
        backend_options: Mapping[str, object] | None = None,
        _backend: nn.Module | None = None,
    ) -> None:
        super().__init__()
        self._backend_identity = _require_identity(backend_identity)
        self._backend = _construct_backend(
            class_name="GaussianConditional",
            required_options=_GC_REQUIRED_OPTIONS,
            backend_options=backend_options,
            injected_backend=_backend,
            positional_arguments=(),
        )

    @property
    def implementation_identity(self) -> str:
        """Return the portable implementation hash supplied at construction."""

        return self._backend_identity

    def estimate(
        self,
        inputs: Tensor,
        scales: Tensor,
        *,
        means: Tensor,
        mode: EntropyEstimateMode = EntropyEstimateMode.DETERMINISTIC,
        generator: NamedEntropyGenerator | None = None,
    ) -> EntropyEstimate:
        """Return a deterministic or named-generator estimate from y parameters."""

        _validate_conditional_inputs(inputs, scales, means)
        _validate_backend_device(self._backend, inputs.device)
        training = _validate_estimate_generator(
            mode,
            generator,
            expected_name=Y_ENTROPY_NOISE,
            reference=inputs,
        )

        def operation() -> tuple[Tensor, Tensor]:
            value, likelihood = _forward_pair(
                self._backend,
                inputs,
                training=training,
                scales=scales,
                means=means,
            )
            _validate_pair(value, likelihood, reference=inputs, label="y estimate")
            return value, likelihood

        if training:
            if generator is None:
                raise AssertionError("validated y training mode has no generator")
            value, likelihood = run_entropy_training_operation(generator, operation)
        else:
            value, likelihood = operation()
        return EntropyEstimate(
            value=value,
            likelihood=likelihood,
            family=GAUSSIAN_FAMILY,
            implementation_identity=self._backend_identity,
            mode=mode,
        )

    def build_indexes(self, scales: Tensor) -> EntropyIndexes:
        """Build model-side scale indexes without invoking a coder."""

        _validate_tensor(scales, channels=C_Y, label="y scales")
        if not bool(torch.all(scales > 0).item()):
            raise EntropyBackendContractError("y scales must be strictly positive")
        _validate_backend_device(self._backend, scales.device)
        values = cast(Tensor, _backend_method(self._backend, "build_indexes")(scales))
        _validate_integer_output(values, reference=scales, label="y indexes")
        return EntropyIndexes(
            values=values,
            family=GAUSSIAN_FAMILY,
            implementation_identity=self._backend_identity,
        )

    def hard(self, inputs: Tensor, scales: Tensor, *, means: Tensor) -> HardEntropyResult:
        """Return residual symbols, indexes, and dequantized y without coding."""

        _validate_conditional_inputs(inputs, scales, means)
        _validate_backend_device(self._backend, inputs.device)
        expected_symbols = residual_symbols(inputs, means)
        symbols = cast(
            Tensor,
            _backend_method(self._backend, "quantize")(inputs, "symbols", means),
        )
        if symbols.dtype != torch.int32 or not torch.equal(symbols, expected_symbols):
            raise EntropyBackendContractError("y symbols violate the centered int32 contract")
        dequantized = cast(
            Tensor,
            _backend_method(self._backend, "quantize")(inputs, "dequantize", means),
        )
        _, likelihood = _forward_pair(
            self._backend,
            inputs,
            training=False,
            scales=scales,
            means=means,
        )
        indexes = self.build_indexes(scales)
        _validate_hard(symbols, dequantized, likelihood, reference=inputs, label="y hard")
        return HardEntropyResult(
            symbols=symbols,
            dequantized=dequantized,
            likelihood=likelihood,
            family=GAUSSIAN_FAMILY,
            implementation_identity=self._backend_identity,
            indexes=indexes,
        )

    def state_manifest(
        self,
        *,
        table_freshness: EntropyTableFreshness = EntropyTableFreshness.UNINITIALIZED,
        source_state_sha256: str | None = None,
    ) -> EntropyStateManifest:
        """Return structural state identity without learned tensor values."""

        return build_entropy_state_manifest(
            self,
            wrapper_abi=GAUSSIAN_WRAPPER_ABI,
            backend_identity=self._backend_identity,
            table_freshness=table_freshness,
            source_state_sha256=source_state_sha256,
        )


def _construct_backend(
    *,
    class_name: str,
    required_options: frozenset[str],
    backend_options: Mapping[str, object] | None,
    injected_backend: nn.Module | None,
    positional_arguments: tuple[object, ...],
) -> nn.Module:
    if injected_backend is not None:
        if backend_options is not None:
            raise EntropyBackendContractError(
                "test backend injection and real backend options are mutually exclusive"
            )
        if not isinstance(injected_backend, nn.Module):
            raise TypeError("injected entropy backend must be an nn.Module")
        return injected_backend
    if backend_options is None:
        raise EntropyBackendUnavailableError(
            "real CompressAI construction requires an explicit approved option mapping"
        )
    options = dict(backend_options)
    missing = required_options - options.keys()
    extra = options.keys() - required_options
    if missing or extra:
        details = []
        if missing:
            details.append("missing " + ", ".join(sorted(missing)))
        if extra:
            details.append("unexpected " + ", ".join(sorted(extra)))
        raise EntropyBackendContractError(
            "CompressAI backend options must be exact: " + "; ".join(details)
        )
    if class_name == "GaussianConditional" and isinstance(options["scale_table"], tuple):
        # CompressAI 1.2.8 documents tuple support but compares the value with
        # ``sorted(...)`` (a list), causing every tuple to be rejected. Keep the
        # project option immutable and adapt only the upstream call boundary.
        options["scale_table"] = list(options["scale_table"])
    backend_class = _load_compressai_class(class_name)
    backend = backend_class(*positional_arguments, **options)
    if not isinstance(backend, nn.Module):
        raise EntropyBackendContractError("CompressAI entropy class is not an nn.Module")
    return backend


def _load_compressai_class(class_name: str) -> Callable[..., object]:
    try:
        installed_version = metadata.version("compressai")
    except metadata.PackageNotFoundError as error:
        raise EntropyBackendUnavailableError(
            "CompressAI is not installed; dependency installation is outside this task"
        ) from error
    if installed_version != COMPRESSAI_VERSION:
        raise EntropyBackendUnavailableError(
            f"CompressAI version mismatch: {installed_version!r} != {COMPRESSAI_VERSION!r}"
        )
    try:
        entropy_models = import_module("compressai.entropy_models")
    except ImportError as error:
        raise EntropyBackendUnavailableError(
            "the exact CompressAI entropy module could not be imported"
        ) from error
    backend_class = getattr(entropy_models, class_name, None)
    if not callable(backend_class):
        raise EntropyBackendUnavailableError(
            f"CompressAI {COMPRESSAI_VERSION} does not expose {class_name}"
        )
    return cast(Callable[..., object], backend_class)


def _require_identity(value: str) -> str:
    if not isinstance(value, str) or not value.strip():
        raise EntropyBackendContractError("backend identity must be a nonempty string")
    return value


def _validate_estimate_generator(
    mode: EntropyEstimateMode,
    generator: NamedEntropyGenerator | None,
    *,
    expected_name: EntropyGeneratorName,
    reference: Tensor,
) -> bool:
    if mode is EntropyEstimateMode.DETERMINISTIC:
        if generator is not None:
            raise EntropyBackendContractError(
                "deterministic entropy estimate forbids a training generator"
            )
        return False
    if mode is EntropyEstimateMode.TRAINING:
        if generator is None:
            raise EntropyBackendContractError(
                "training entropy estimate requires its named generator"
            )
        require_entropy_generator_name(generator, expected_name)
        if generator.generator.device != reference.device:
            raise EntropyBackendContractError(
                "training entropy generator must match the input device"
            )
        return True
    raise EntropyBackendContractError(f"unsupported entropy estimate mode: {mode!r}")


def _validate_tensor(tensor: Tensor, *, channels: int, label: str) -> None:
    if tensor.ndim != 5:
        raise EntropyBackendContractError(f"{label} must be rank-5 [N,C,D,H,W]")
    if tensor.shape[1] != channels:
        raise EntropyBackendContractError(f"{label} must have exactly {channels} channels")
    if tensor.dtype != torch.float32:
        raise EntropyBackendContractError(f"{label} must use canonical torch.float32")
    if any(int(size) <= 0 for size in tensor.shape):
        raise EntropyBackendContractError(f"{label} dimensions must be positive")
    if not bool(torch.all(torch.isfinite(tensor)).item()):
        raise EntropyBackendNonfiniteError(f"{label} must contain only finite values")


def _validate_conditional_inputs(inputs: Tensor, scales: Tensor, means: Tensor) -> None:
    _validate_tensor(inputs, channels=C_Y, label="y")
    _validate_tensor(scales, channels=C_Y, label="y scales")
    _validate_tensor(means, channels=C_Y, label="y means")
    if inputs.shape != scales.shape or inputs.shape != means.shape:
        raise EntropyBackendContractError("y, scales, and means must have identical shapes")
    if inputs.dtype != scales.dtype or inputs.dtype != means.dtype:
        raise EntropyBackendContractError("y, scales, and means must have identical dtypes")
    if inputs.device != scales.device or inputs.device != means.device:
        raise EntropyBackendContractError("y, scales, and means must share one device")
    if not bool(torch.all(scales > 0).item()):
        raise EntropyBackendContractError("y scales must be strictly positive")


def _validate_backend_device(backend: nn.Module, expected: torch.device) -> None:
    devices = {
        tensor.device
        for _, tensor in (*tuple(backend.named_parameters()), *tuple(backend.named_buffers()))
        if tensor.numel() > 0
    }
    if len(devices) > 1:
        raise EntropyBackendContractError("entropy backend state spans multiple devices")
    if devices and devices != {expected}:
        observed = next(iter(devices))
        raise EntropyBackendContractError(
            f"entropy backend device {observed} does not match input device {expected}"
        )


def _validate_broadcast_reference(value: Tensor, reference: Tensor, *, label: str) -> None:
    if value.dtype != reference.dtype or value.device != reference.device:
        raise EntropyBackendContractError(f"{label} must match input dtype and device")
    aligned = zip(reversed(value.shape), reversed(reference.shape))
    if any(left != right and left != 1 and right != 1 for left, right in aligned):
        raise EntropyBackendContractError(f"{label} is not broadcast-compatible")
    if not bool(torch.all(torch.isfinite(value)).item()):
        raise EntropyBackendNonfiniteError(f"{label} must contain only finite values")


def _factorized_quantize(
    backend: nn.Module,
    inputs: Tensor,
    medians: Tensor,
    *,
    mode: str,
) -> Tensor:
    """Mirror the pinned rank-generic channel-first quantization layout."""

    channel_first = inputs.permute(1, 0, 2, 3, 4).contiguous()
    flattened = channel_first.reshape(channel_first.shape[0], 1, -1)
    _validate_broadcast_reference(medians, flattened, label="z medians")
    result = _backend_method(backend, "quantize")(flattened, mode, medians)
    if not isinstance(result, Tensor) or result.shape != flattened.shape:
        raise EntropyBackendContractError(
            "factorized backend quantization must preserve the flattened input shape"
        )
    return result.reshape(channel_first.shape).permute(1, 0, 2, 3, 4).contiguous()


def _backend_method(backend: nn.Module, name: str) -> Callable[..., object]:
    method = getattr(backend, name, None)
    if not callable(method):
        raise EntropyBackendContractError(f"entropy backend does not expose required {name}")
    return cast(Callable[..., object], method)


def _forward_pair(
    backend: nn.Module,
    inputs: Tensor,
    *,
    training: bool,
    scales: Tensor | None = None,
    means: Tensor | None = None,
) -> tuple[Tensor, Tensor]:
    forward = cast(Callable[..., object], backend)
    result = (
        forward(inputs, training=training)
        if scales is None
        else forward(inputs, scales, means=means, training=training)
    )
    if not isinstance(result, tuple) or len(result) != 2:
        raise EntropyBackendContractError(
            "entropy backend forward must return (dequantized, likelihood)"
        )
    value, likelihood = result
    if not isinstance(value, Tensor) or not isinstance(likelihood, Tensor):
        raise EntropyBackendContractError("entropy backend forward outputs must be tensors")
    return value, likelihood


def _validate_pair(value: Tensor, likelihood: Tensor, *, reference: Tensor, label: str) -> None:
    if value.shape != reference.shape or likelihood.shape != reference.shape:
        raise EntropyBackendContractError(f"{label} must preserve the input shape")
    if value.dtype != reference.dtype or likelihood.dtype != reference.dtype:
        raise EntropyBackendContractError(f"{label} must preserve canonical FP32 dtype")
    if value.device != reference.device or likelihood.device != reference.device:
        raise EntropyBackendContractError(f"{label} must preserve the input device")
    if not bool(torch.all(torch.isfinite(value)).item()):
        raise EntropyBackendNonfiniteError(f"{label} values must be finite")
    if not bool(torch.all(torch.isfinite(likelihood)).item()):
        raise EntropyBackendNonfiniteError(f"{label} likelihoods must be finite and positive")
    if not bool(torch.all(likelihood > 0).item()):
        raise EntropyBackendContractError(f"{label} likelihoods must be finite and positive")


def _validate_integer_output(value: Tensor, *, reference: Tensor, label: str) -> None:
    if value.shape != reference.shape or value.device != reference.device:
        raise EntropyBackendContractError(f"{label} must preserve input shape and device")
    if value.dtype not in {torch.int8, torch.int16, torch.int32, torch.int64, torch.uint8}:
        raise EntropyBackendContractError(f"{label} must use an integer dtype")


def _validate_hard(
    symbols: Tensor,
    dequantized: Tensor,
    likelihood: Tensor,
    *,
    reference: Tensor,
    label: str,
) -> None:
    _validate_integer_output(symbols, reference=reference, label=f"{label} symbols")
    _validate_pair(dequantized, likelihood, reference=reference, label=label)
