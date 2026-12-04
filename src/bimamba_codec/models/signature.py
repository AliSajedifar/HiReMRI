"""Portable tensor traces and architecture signatures for the joint CNN."""

from __future__ import annotations

import dataclasses
import math
from collections.abc import Mapping
from dataclasses import dataclass
from typing import Final, cast

import torch
import torch.nn as nn
from torch import Tensor

from bimamba_codec.entropy.compressai_backend import (
    FACTORIZED_FAMILY,
    FACTORIZED_WRAPPER_ABI,
    GAUSSIAN_FAMILY,
    GAUSSIAN_WRAPPER_ABI,
)
from bimamba_codec.entropy.contracts import (
    ENTROPY_CONTRACT_ABI,
    ENTROPY_STATE_SCHEMA_ABI,
    EntropyEstimateMode,
    EntropyHardMode,
    EntropyStateManifest,
    HardEntropyResult,
)
from bimamba_codec.entropy.signature import (
    ENTROPY_IMPLEMENTATION_SIGNATURE_ABI,
    EntropyImplementationSignature,
    validate_entropy_implementation_eligibility,
)
from bimamba_codec.utils.hashing import canonical_sha256, is_sha256

from .cnn_hyperprior import (
    AUDITED_TOTAL_STRIDE,
    BASE_CHANNELS,
    C_Y,
    C_Z,
    CONTEXT_PROFILE,
    FORWARD_OUTPUT_ABI,
    H_S_OUT_CHANNELS,
    HYPER_STRIDE,
    INPUT_CHANNELS,
    MAIN_STRIDE,
    METHOD_ID,
    MODALITY_ORDER,
    MODEL_ABI,
    RAW_SCALE_MAPPING_ABI,
    RECONSTRUCTION_ACTIVATION,
    GaussianParameters,
    JointCNNForwardOutput,
    JointCNNHyperprior3D,
)

SIGNATURE_ABI: Final = "bimamba-model-signature-v3"
TENSOR_TRACE_ABI: Final = "bimamba-tensor-trace-v2"
HISTORICAL_SIGNATURE_ABIS: Final = frozenset(
    {"bimamba-model-signature-v1", "bimamba-model-signature-v2"}
)
FROZEN_TRANSFORM_SHA256: Final = {
    "g_a": "77b72cb8ff2394260219e8931bc312e1a035a07ef968c8af065ad65f6d68d186",
    "g_s": "be70ee963d1be261260142413536320b8776c2d326f3d98e25d2bb558ffc11d4",
    "h_a": "ec3af40c6b06f9bfae189997ab66e8fc34943338e71c7d84dd2612c96794dd3e",
    "h_s": "74dc69491ba91951e857e386918f522846ba491d89d3c919f40f5f23202efc6e",
}
_FORWARD_FIELDS: Final = (
    "entropy_mode",
    "x_hat",
    "y",
    "z",
    "y_parameters",
    "z_entropy",
    "y_entropy",
)
_GAUSSIAN_PARAMETER_FIELDS: Final = ("raw_h_s", "mean", "scale")
_ENTROPY_MODES: Final = (
    EntropyEstimateMode.TRAINING.value,
    EntropyEstimateMode.DETERMINISTIC.value,
    EntropyHardMode.EVALUATION.value,
)


@dataclass(frozen=True, slots=True)
class TensorTraceEntry:
    stage_index: int
    stage_name: str
    tensor_role: str
    shape: tuple[int, ...]
    dtype: str
    spatial_stride_from_x: tuple[int, int, int]


@dataclass(frozen=True, slots=True)
class TensorTrace:
    abi: str
    model_abi: str
    method_id: str
    modality_order: tuple[str, str, str, str]
    input_shape: tuple[int, int, int, int, int]
    entries: tuple[TensorTraceEntry, ...]
    z_axis_token_counts: tuple[int, int, int]
    n_z: int
    trace_sha256: str


@dataclass(frozen=True, slots=True)
class ArchitectureSignature:
    abi: str
    model_abi: str
    method_id: str
    transform_sha256: dict[str, str]
    architecture_graph_sha256: str
    payload: dict[str, object]


def _entry(
    index: int,
    stage_name: str,
    role: str,
    tensor: Tensor,
    input_spatial: tuple[int, int, int],
) -> TensorTraceEntry:
    spatial = cast(tuple[int, int, int], tuple(int(value) for value in tensor.shape[-3:]))
    if any(size <= 0 for size in spatial):
        raise ValueError("tensor trace contains an empty spatial dimension")
    if any(source % target for source, target in zip(input_spatial, spatial, strict=True)):
        raise ValueError("tensor trace stage has a nonintegral stride relative to x")
    stride = cast(
        tuple[int, int, int],
        tuple(source // target for source, target in zip(input_spatial, spatial, strict=True)),
    )
    return TensorTraceEntry(
        stage_index=index,
        stage_name=stage_name,
        tensor_role=role,
        shape=tuple(int(value) for value in tensor.shape),
        dtype=str(tensor.dtype).removeprefix("torch."),
        spatial_stride_from_x=stride,
    )


def build_tensor_trace(
    model: JointCNNHyperprior3D,
    input_shape: tuple[int, int, int, int, int],
) -> TensorTrace:
    """Build a hard model-side structural trace without coder or table calls."""

    if len(input_shape) != 5 or input_shape[1] != INPUT_CHANNELS:
        raise ValueError("tensor trace input must be [B,4,D,H,W]")
    parameter = next(model.parameters())
    tensor = torch.empty(input_shape, dtype=torch.float32, device=parameter.device)
    input_spatial = input_shape[2:]
    with torch.no_grad():
        y = model.analyze(tensor)
        z = model.hyper_analyze(y)
        z_result = model.quantize_z(z, EntropyHardMode.EVALUATION)
        if not isinstance(z_result, HardEntropyResult):
            raise TypeError("tensor trace z hard path returned the wrong result contract")
        z_context = model.context_from_decoded_z(z_result.dequantized)
        parameters = model.y_parameters(z_context)
        if parameters.mean.shape != y.shape:
            raise ValueError("tensor trace found an h_s/y spatial mismatch")
        y_result = model.quantize_y(
            y,
            parameters.scale,
            mean=parameters.mean,
            mode=EntropyHardMode.EVALUATION,
        )
        if not isinstance(y_result, HardEntropyResult):
            raise TypeError("tensor trace y hard path returned the wrong result contract")
        x_hat = model.synthesize(y_result.dequantized)
    values = (
        ("input", "x", tensor),
        ("analyze", "y", y),
        ("hyper_analyze", "z", z),
        ("quantize_z", "z_hat", z_result.dequantized),
        ("context_from_decoded_z", "z_context", z_context),
        ("y_parameters", "h_s", parameters.raw_h_s),
        ("y_parameters", "mean", parameters.mean),
        ("y_parameters", "scale", parameters.scale),
        ("quantize_y", "y_hat", y_result.dequantized),
        ("synthesize", "x_hat", x_hat),
    )
    entries = tuple(
        _entry(index, name, role, value, input_spatial)
        for index, (name, role, value) in enumerate(values)
    )
    z_tokens = cast(tuple[int, int, int], tuple(int(value) for value in z.shape[-3:]))
    payload = {
        "abi": TENSOR_TRACE_ABI,
        "model_abi": MODEL_ABI,
        "method_id": METHOD_ID,
        "modality_order": list(MODALITY_ORDER),
        "input_shape": list(input_shape),
        "entries": [dataclasses.asdict(entry) for entry in entries],
        "z_axis_token_counts": list(z_tokens),
        "n_z": math.prod(z_tokens),
    }
    return TensorTrace(
        abi=TENSOR_TRACE_ABI,
        model_abi=MODEL_ABI,
        method_id=METHOD_ID,
        modality_order=MODALITY_ORDER,
        input_shape=input_shape,
        entries=entries,
        z_axis_token_counts=z_tokens,
        n_z=math.prod(z_tokens),
        trace_sha256=canonical_sha256(payload),
    )


def _sequence(value: object) -> object:
    if isinstance(value, tuple):
        return list(value)
    return value


def _module_settings(module: nn.Module) -> dict[str, object]:
    if isinstance(module, nn.Conv3d):
        return {
            "in_channels": module.in_channels,
            "out_channels": module.out_channels,
            "kernel_size": list(module.kernel_size),
            "stride": list(module.stride),
            "padding": list(module.padding),
            "dilation": list(module.dilation),
            "groups": module.groups,
            "bias": module.bias is not None,
            "padding_mode": module.padding_mode,
        }
    if isinstance(module, nn.Upsample):
        return {
            "size": _sequence(module.size),
            "scale_factor": _sequence(module.scale_factor),
            "mode": module.mode,
            "align_corners": module.align_corners,
            "recompute_scale_factor": module.recompute_scale_factor,
        }
    if isinstance(module, nn.GELU):
        return {"approximate": module.approximate}
    if isinstance(module, nn.Sequential):
        return {"ordered_children": list(module._modules)}
    return {}


def _module_payload(module: nn.Module) -> dict[str, object]:
    modules = []
    for name, child in module.named_modules():
        parameters = [
            {
                "name": parameter_name,
                "shape": list(parameter.shape),
                "dtype": str(parameter.dtype).removeprefix("torch."),
                "requires_grad": parameter.requires_grad,
            }
            for parameter_name, parameter in child.named_parameters(recurse=False)
        ]
        buffers = [
            {
                "name": buffer_name,
                "shape": list(buffer.shape),
                "dtype": str(buffer.dtype).removeprefix("torch."),
            }
            for buffer_name, buffer in child.named_buffers(recurse=False)
        ]
        modules.append(
            {
                "name": name,
                "class": f"{child.__class__.__module__}.{child.__class__.__qualname__}",
                "settings": _module_settings(child),
                "parameters": parameters,
                "buffers": buffers,
            }
        )
    return {"modules": modules}


def module_signature_sha256(module: nn.Module) -> str:
    """Hash module structure without tensor values or device placement."""

    return canonical_sha256(_module_payload(module))


def _conv_downsampling_factors(module: nn.Module, stage_name: str) -> tuple[int, ...]:
    factors: list[int] = []
    for child in module.modules():
        if not isinstance(child, nn.Conv3d):
            continue
        stride = tuple(int(value) for value in child.stride)
        if len(set(stride)) != 1:
            raise ValueError(f"{stage_name} contains an anisotropic downsampling stride")
        if stride[0] > 1:
            factors.append(stride[0])
    return tuple(factors)


def derive_main_stride(model: JointCNNHyperprior3D) -> int:
    """Derive x-to-y stride from the instantiated g_a graph."""

    return math.prod(_conv_downsampling_factors(model.g_a, "g_a"))


def derive_audited_total_stride(model: JointCNNHyperprior3D) -> int:
    """Derive Protocol S_total from every analysis-side downsampling factor."""

    return derive_main_stride(model) * math.prod(_conv_downsampling_factors(model.h_a, "h_a"))


def _state_structure_payload(manifest: EntropyStateManifest) -> dict[str, object]:
    return {
        "abi": manifest.abi,
        "wrapper_abi": manifest.wrapper_abi,
        "backend_identity": manifest.backend_identity,
        "parameters": [dataclasses.asdict(entry) for entry in manifest.parameters],
        "buffers": [dataclasses.asdict(entry) for entry in manifest.buffers],
        "state_schema_sha256": manifest.state_schema_sha256,
    }


def _wrapper_identity(module: object, label: str) -> str:
    identity = getattr(module, "implementation_identity", None)
    if not is_sha256(identity):
        raise ValueError(f"{label} wrapper portable implementation identity is unresolved")
    return cast(str, identity)


def build_architecture_signature(
    model: JointCNNHyperprior3D,
    entropy_implementation: EntropyImplementationSignature,
) -> ArchitectureSignature:
    """Build v3 from integrated model structure and explicit entropy policy."""

    validate_entropy_implementation_eligibility(
        entropy_implementation,
        require_production=False,
    )
    z_identity = _wrapper_identity(model.z_entropy, "z")
    y_identity = _wrapper_identity(model.y_entropy, "y")
    if z_identity != y_identity or z_identity != entropy_implementation.signature_sha256:
        raise ValueError("z/y wrapper identities must match the entropy implementation hash")
    if entropy_implementation.payload["raw_scale_mapping_abi"] != RAW_SCALE_MAPPING_ABI:
        raise ValueError("entropy implementation raw scale mapping ABI mismatch")

    main_stride = derive_main_stride(model)
    audited_total_stride = derive_audited_total_stride(model)
    if main_stride != MAIN_STRIDE:
        raise ValueError(
            f"g_a graph derives main stride {main_stride}, expected frozen {MAIN_STRIDE}"
        )
    if audited_total_stride != AUDITED_TOTAL_STRIDE:
        raise ValueError(
            "analysis graph derives audited total stride "
            f"{audited_total_stride}, expected {AUDITED_TOTAL_STRIDE}"
        )
    transforms = {
        "g_a": module_signature_sha256(model.g_a),
        "g_s": module_signature_sha256(model.g_s),
        "h_a": module_signature_sha256(model.h_a),
        "h_s": module_signature_sha256(model.h_s),
    }
    if transforms != FROZEN_TRANSFORM_SHA256:
        raise ValueError("frozen CNN transform structure changed; v3 issuance is forbidden")

    forward_fields = tuple(field.name for field in dataclasses.fields(JointCNNForwardOutput))
    gaussian_fields = tuple(field.name for field in dataclasses.fields(GaussianParameters))
    if forward_fields != _FORWARD_FIELDS or gaussian_fields != _GAUSSIAN_PARAMETER_FIELDS:
        raise ValueError("forward output record does not match its declared ABI")

    z_manifest = model.z_entropy.state_manifest()
    y_manifest = model.y_entropy.state_manifest()
    for manifest, wrapper_abi, label in (
        (z_manifest, FACTORIZED_WRAPPER_ABI, "z"),
        (y_manifest, GAUSSIAN_WRAPPER_ABI, "y"),
    ):
        if manifest.abi != ENTROPY_STATE_SCHEMA_ABI:
            raise ValueError(f"{label} entropy state schema ABI mismatch")
        if manifest.wrapper_abi != wrapper_abi:
            raise ValueError(f"{label} entropy wrapper ABI mismatch")
        if manifest.backend_identity != entropy_implementation.signature_sha256:
            raise ValueError(f"{label} entropy state implementation identity mismatch")
    auxiliary_names = tuple(name for name, _ in model.named_entropy_auxiliary_parameters())

    payload: dict[str, object] = {
        "abi": SIGNATURE_ABI,
        "model_abi": MODEL_ABI,
        "method_id": METHOD_ID,
        "frozen_model_contract": {
            "input_channels": INPUT_CHANNELS,
            "modality_order": list(MODALITY_ORDER),
            "base_channels": BASE_CHANNELS,
            "C_y": C_Y,
            "C_z": C_Z,
            "main_stride": main_stride,
            "hyper_stride": HYPER_STRIDE,
            "audited_total_stride": audited_total_stride,
            "h_s_out_channels": H_S_OUT_CHANNELS,
            "reconstruction_activation": RECONSTRUCTION_ACTIVATION,
            "context_profile": CONTEXT_PROFILE,
        },
        "transforms": transforms,
        "entropy": {
            "contract_abi": ENTROPY_CONTRACT_ABI,
            "implementation": {
                "abi": ENTROPY_IMPLEMENTATION_SIGNATURE_ABI,
                "signature_sha256": entropy_implementation.signature_sha256,
            },
            "state_schema": {
                "abi": ENTROPY_STATE_SCHEMA_ABI,
                "z_schema_sha256": z_manifest.state_schema_sha256,
                "y_schema_sha256": y_manifest.state_schema_sha256,
            },
            "z": {"family": FACTORIZED_FAMILY, "wrapper_abi": FACTORIZED_WRAPPER_ABI},
            "y": {"family": GAUSSIAN_FAMILY, "wrapper_abi": GAUSSIAN_WRAPPER_ABI},
            "modes": list(_ENTROPY_MODES),
        },
        "forward_output": {
            "abi": FORWARD_OUTPUT_ABI,
            "fields": list(_FORWARD_FIELDS),
            "gaussian_parameter_fields": list(_GAUSSIAN_PARAMETER_FIELDS),
            "estimate_result_contract": "EntropyEstimate",
            "hard_result_contract": "HardEntropyResult",
            "claim_status": "non_claim",
        },
        "tensor_trace_abi": TENSOR_TRACE_ABI,
        "integrated_model_structure": {
            "module_graph": _module_payload(model),
            "auxiliary_parameter_names": list(auxiliary_names),
            "z_entropy_state": _state_structure_payload(z_manifest),
            "y_entropy_state": _state_structure_payload(y_manifest),
        },
    }
    return ArchitectureSignature(
        abi=SIGNATURE_ABI,
        model_abi=MODEL_ABI,
        method_id=METHOD_ID,
        transform_sha256=transforms,
        architecture_graph_sha256=canonical_sha256(payload),
        payload=payload,
    )


def active_model_identity_record(
    signature: ArchitectureSignature,
    entropy_implementation: EntropyImplementationSignature,
) -> dict[str, object]:
    """Return strict metadata for a future pre-mutation identity boundary."""

    if signature.abi != SIGNATURE_ABI or signature.model_abi != MODEL_ABI:
        raise ValueError("active model identity requires signature v3 and model v2")
    if canonical_sha256(signature.payload) != signature.architecture_graph_sha256:
        raise ValueError("active architecture signature hash mismatch")
    entropy_implementation.validate()
    entropy = _mapping(signature.payload["entropy"], "signature entropy")
    implementation = _mapping(entropy["implementation"], "signature entropy implementation")
    state_schema = _mapping(entropy["state_schema"], "signature entropy state schema")
    if implementation != {
        "abi": ENTROPY_IMPLEMENTATION_SIGNATURE_ABI,
        "signature_sha256": entropy_implementation.signature_sha256,
    }:
        raise ValueError("architecture and entropy implementation identities disagree")
    return {
        "model_abi": MODEL_ABI,
        "architecture_signature": {
            "abi": SIGNATURE_ABI,
            "graph_sha256": signature.architecture_graph_sha256,
        },
        "forward_output_abi": FORWARD_OUTPUT_ABI,
        "entropy": {
            "implementation_abi": ENTROPY_IMPLEMENTATION_SIGNATURE_ABI,
            "implementation_sha256": entropy_implementation.signature_sha256,
            "contract_abi": ENTROPY_CONTRACT_ABI,
            "state_schema_abi": ENTROPY_STATE_SCHEMA_ABI,
            "z_wrapper_abi": FACTORIZED_WRAPPER_ABI,
            "y_wrapper_abi": GAUSSIAN_WRAPPER_ABI,
            "z_state_schema_sha256": state_schema["z_schema_sha256"],
            "y_state_schema_sha256": state_schema["y_schema_sha256"],
        },
    }


def validate_declared_model_identity(
    declared: Mapping[str, object],
    signature: ArchitectureSignature,
    entropy_implementation: EntropyImplementationSignature,
    *,
    require_production: bool = True,
) -> None:
    """Reject stale, incomplete, or downgraded identity before state mutation."""

    validate_entropy_implementation_eligibility(
        entropy_implementation,
        require_production=require_production,
    )
    expected = active_model_identity_record(signature, entropy_implementation)
    if declared != expected:
        raise ValueError("declared model identity does not exactly match active v3 identity")


def validate_historical_signature_payload(
    payload: Mapping[str, object],
    expected_sha256: str,
) -> None:
    """Validate immutable v1/v2 payload evidence without making it active."""

    if payload.get("abi") not in HISTORICAL_SIGNATURE_ABIS:
        raise ValueError("historical signature payload must use v1 or v2 ABI")
    if not is_sha256(expected_sha256):
        raise ValueError("historical signature expected hash must be a lowercase SHA-256")
    if canonical_sha256(payload) != expected_sha256:
        raise ValueError("historical signature payload hash mismatch")


def _config_value(root: Mapping[str, object], *path: str) -> object:
    value: object = root
    for part in path:
        if not isinstance(value, Mapping) or part not in value:
            raise ValueError(f"model config is missing /{'/'.join(path)}")
        value = value[part]
    return value


def _validate_config_hash(
    model_config: Mapping[str, object],
    path: tuple[str, ...],
    expected: str,
    *,
    require_signed: bool,
) -> None:
    actual = _config_value(model_config, *path)
    pointer = "/" + "/".join(path)
    if actual is None:
        if require_signed:
            raise ValueError(f"model config {pointer} is unresolved")
        return
    if actual != expected:
        raise ValueError(f"model config {pointer} does not match the architecture graph")


def validate_model_config_binding(
    model: JointCNNHyperprior3D,
    model_config: Mapping[str, object],
    entropy_implementation: EntropyImplementationSignature,
    *,
    require_signed: bool = False,
) -> ArchitectureSignature:
    """Bind config 1.3 to model v2 and explicit entropy identity, fail closed."""

    signature = build_architecture_signature(model, entropy_implementation)
    entropy_payload = _mapping(signature.payload["entropy"], "signature entropy")
    state_schema = _mapping(entropy_payload["state_schema"], "signature state schema")
    expected_values: tuple[tuple[tuple[str, ...], object], ...] = (
        (("schema_version",), "1.3"),
        (("model_abi",), MODEL_ABI),
        (("method_id",), METHOD_ID),
        (("input", "channels"), INPUT_CHANNELS),
        (("input", "modality_order"), list(MODALITY_ORDER)),
        (("latent", "C_y"), C_Y),
        (("hyperlatent", "C_z"), C_Z),
        (("main_stride",), derive_main_stride(model)),
        (("h_s_out_channels",), H_S_OUT_CHANNELS),
        (("spatial_contract", "audited_total_stride"), derive_audited_total_stride(model)),
        (("spatial_contract", "derivation"), "product_of_all_spatial_downsampling_factors"),
        (
            ("spatial_contract", "signature_binding"),
            "model.architecture_signature.graph_sha256",
        ),
        (("transforms", "synthesis_output_activation"), RECONSTRUCTION_ACTIVATION),
        (("architecture_signature", "abi"), SIGNATURE_ABI),
        (("forward_output", "abi"), FORWARD_OUTPUT_ABI),
        (("entropy", "z_family"), FACTORIZED_FAMILY),
        (("entropy", "y_family"), GAUSSIAN_FAMILY),
        (("entropy", "implementation", "abi"), ENTROPY_IMPLEMENTATION_SIGNATURE_ABI),
        (("entropy", "wrappers", "z_abi"), FACTORIZED_WRAPPER_ABI),
        (("entropy", "wrappers", "y_abi"), GAUSSIAN_WRAPPER_ABI),
        (("entropy", "contract_abi"), ENTROPY_CONTRACT_ABI),
        (("entropy", "state_schema", "abi"), ENTROPY_STATE_SCHEMA_ABI),
        (("entropy", "modes"), list(_ENTROPY_MODES)),
    )
    for path, expected in expected_values:
        actual = _config_value(model_config, *path)
        if actual != expected:
            pointer = "/" + "/".join(path)
            raise ValueError(
                f"model config {pointer} does not match the architecture graph: "
                f"{actual!r} != {expected!r}"
            )

    _validate_config_hash(
        model_config,
        ("architecture_signature", "graph_sha256"),
        signature.architecture_graph_sha256,
        require_signed=require_signed,
    )
    _validate_config_hash(
        model_config,
        ("entropy", "implementation", "signature_sha256"),
        entropy_implementation.signature_sha256,
        require_signed=require_signed,
    )
    _validate_config_hash(
        model_config,
        ("entropy", "state_schema", "z_schema_sha256"),
        cast(str, state_schema["z_schema_sha256"]),
        require_signed=require_signed,
    )
    _validate_config_hash(
        model_config,
        ("entropy", "state_schema", "y_schema_sha256"),
        cast(str, state_schema["y_schema_sha256"]),
        require_signed=require_signed,
    )
    for transform_name, expected_hash in signature.transform_sha256.items():
        _validate_config_hash(
            model_config,
            ("transforms", f"{transform_name}_signature_sha256"),
            expected_hash,
            require_signed=require_signed,
        )
    if require_signed:
        entropy_implementation.require_production_eligible()
    return signature


def _mapping(value: object, label: str) -> Mapping[str, object]:
    if not isinstance(value, Mapping):
        raise ValueError(f"{label} must be a mapping")
    return cast(Mapping[str, object], value)


__all__ = [
    "FROZEN_TRANSFORM_SHA256",
    "HISTORICAL_SIGNATURE_ABIS",
    "SIGNATURE_ABI",
    "TENSOR_TRACE_ABI",
    "ArchitectureSignature",
    "TensorTrace",
    "TensorTraceEntry",
    "active_model_identity_record",
    "build_architecture_signature",
    "build_tensor_trace",
    "canonical_sha256",
    "derive_audited_total_stride",
    "derive_main_stride",
    "module_signature_sha256",
    "validate_declared_model_identity",
    "validate_historical_signature_payload",
    "validate_model_config_binding",
]
