"""Store q99.5 scales bit for bit in FP32. Division and multiplication round in FP32."""

from __future__ import annotations

from dataclasses import dataclass
from typing import cast

import numpy as np
import numpy.typing as npt

from .hashing import canonical_sha256
from .types import DataFoundationError, Role

MODALITY_ORDER = (Role.T1N, Role.T1C, Role.T2W, Role.T2F)
NORMALIZATION_QUANTILE = 0.995
MINIMUM_VALID_SCALE = 1.0e-8
SCALE_DTYPE = np.dtype("<f4")
Float32Array = npt.NDArray[np.float32]
ModalitiesXYZ = tuple[npt.ArrayLike, npt.ArrayLike, npt.ArrayLike, npt.ArrayLike]


@dataclass(frozen=True, slots=True)
class NormalizationMetadata:
    profile_sha256: str
    modality_order: tuple[Role, Role, Role, Role]
    source_shape_xyz: tuple[int, int, int]
    scales: tuple[float, float, float, float]
    scales_little_endian_hex: str
    scale_dtype: str
    scale_id: str


@dataclass(frozen=True, slots=True)
class NormalizedModalities:
    modalities_xyz: tuple[Float32Array, Float32Array, Float32Array, Float32Array]
    metadata: NormalizationMetadata


def normalization_profile_sha256() -> str:
    """Hash the frozen transform ABI without claiming a signed data release."""

    return canonical_sha256(
        {
            "abi": "bimamba-q99.5-scale-only-v1",
            "modality_order": tuple(role.value for role in MODALITY_ORDER),
            "population": "finite_nonzero_absolute_values",
            "quantile": NORMALIZATION_QUANTILE,
            "compute_dtype": "cpu-float64",
            "method": "linear",
            "serialized_scale_dtype": "little-endian-float32",
            "minimum_valid_scale": MINIMUM_VALID_SCALE,
            "center": False,
            "clip": False,
            "winsorize": False,
            "clamp": False,
            "forward": "float32(x/scale_float32)",
            "inverse": "float32(scale_float32*y_hat)",
        }
    )


def _metadata_body(
    source_shape_xyz: tuple[int, int, int],
    scales: tuple[float, float, float, float],
    scales_little_endian_hex: str,
) -> dict[str, object]:
    return {
        "profile_sha256": normalization_profile_sha256(),
        "modality_order": tuple(role.value for role in MODALITY_ORDER),
        "source_shape_xyz": source_shape_xyz,
        "scales": scales,
        "scales_little_endian_hex": scales_little_endian_hex,
        "scale_dtype": "little-endian-float32",
    }


def validate_normalization_metadata(metadata: NormalizationMetadata) -> None:
    if metadata.profile_sha256 != normalization_profile_sha256():
        raise DataFoundationError("normalization profile signature mismatch")
    if metadata.modality_order != MODALITY_ORDER:
        raise DataFoundationError("normalization modality order mismatch")
    if metadata.scale_dtype != "little-endian-float32":
        raise DataFoundationError("normalization scale dtype mismatch")
    if len(metadata.source_shape_xyz) != 3 or any(
        length <= 0 for length in metadata.source_shape_xyz
    ):
        raise DataFoundationError("normalization source shape is invalid")
    if len(metadata.scales_little_endian_hex) != 32:
        raise DataFoundationError("normalization scale byte encoding has the wrong length")
    try:
        encoded = bytes.fromhex(metadata.scales_little_endian_hex)
    except ValueError as error:
        raise DataFoundationError("normalization scale byte encoding is invalid") from error
    decoded = np.frombuffer(encoded, dtype=SCALE_DTYPE)
    declared = np.asarray(metadata.scales, dtype=SCALE_DTYPE)
    if decoded.shape != (4,) or not np.array_equal(decoded.view("<u4"), declared.view("<u4")):
        raise DataFoundationError("normalization scale values do not match serialized bits")
    if not np.isfinite(decoded).all() or bool(np.any(decoded <= MINIMUM_VALID_SCALE)):
        raise DataFoundationError("normalization scale is nonfinite or <=1e-8")
    expected_id = canonical_sha256(
        _metadata_body(
            metadata.source_shape_xyz,
            cast(tuple[float, float, float, float], tuple(float(value) for value in decoded)),
            metadata.scales_little_endian_hex,
        )
    )
    if metadata.scale_id != expected_id:
        raise DataFoundationError("normalization scale metadata hash mismatch")


def _source_array(array: npt.ArrayLike, role: Role) -> Float32Array:
    source = np.asarray(array)
    if source.ndim != 3:
        raise DataFoundationError(f"{role.value} normalization input must be exactly 3D")
    if source.dtype != np.dtype(np.float32):
        raise DataFoundationError(f"{role.value} normalization input must be canonical float32")
    if not np.isfinite(source).all():
        raise DataFoundationError(f"{role.value} normalization input contains nonfinite values")
    return np.asarray(source, dtype="<f4", order="C")


def _scale_for_modality(source: Float32Array, role: Role) -> np.float32:
    absolute = source.astype(np.float64, copy=True)
    np.abs(absolute, out=absolute)
    population = absolute[absolute != 0.0]
    if population.size == 0:
        raise DataFoundationError(f"{role.value} normalization support is empty")
    # Boolean selection owns this private FP64 population; partition may mutate
    # it without touching source voxels. Same full population and linear method.
    scale64 = float(np.quantile(population, NORMALIZATION_QUANTILE, method="linear",
                               overwrite_input=True))
    scale32 = np.asarray(scale64, dtype=SCALE_DTYPE)[()]
    if not np.isfinite(scale32) or float(scale32) <= MINIMUM_VALID_SCALE:
        raise DataFoundationError(f"{role.value} normalization scale is nonfinite or <=1e-8")
    return np.float32(scale32)


def _source_and_scales(
    modalities_xyz: ModalitiesXYZ,
) -> tuple[tuple[Float32Array, ...], tuple[int, int, int], tuple[np.float32, ...]]:
    source = tuple(
        _source_array(array, role)
        for array, role in zip(modalities_xyz, MODALITY_ORDER, strict=True)
    )
    shape = cast(tuple[int, int, int], tuple(int(value) for value in source[0].shape))
    if any(array.shape != shape for array in source[1:]):
        raise DataFoundationError("normalization modalities must have one shared XYZ shape")
    scale_values = tuple(
        _scale_for_modality(array, role) for array, role in zip(source, MODALITY_ORDER, strict=True)
    )
    return source, shape, scale_values


def modality_scales_xyz(modalities_xyz: ModalitiesXYZ) -> Float32Array:
    """Validate all four modalities and return only their ordered FP32 scales."""
    _, _, scale_values = _source_and_scales(modalities_xyz)
    return np.asarray(scale_values, dtype=SCALE_DTYPE)


def normalize_modalities_xyz(modalities_xyz: ModalitiesXYZ) -> NormalizedModalities:
    """Normalize four complete XYZ modalities without clipping or centering."""
    source, shape, scale_values = _source_and_scales(modalities_xyz)
    normalized = tuple(
        normalize_with_scale(array, scale)
        for array, scale in zip(source, scale_values, strict=True)
    )
    return assemble_normalized(shape, scale_values, normalized)


def normalize_with_scale(array, scale):
    result = np.asarray(np.divide(array, scale, dtype=np.float32), dtype="<f4", order="C")
    result.setflags(write=False)
    return result


def assemble_normalized(shape, scale_values, normalized):
    """Internal assembly of independently admitted canonical modality results."""
    scale_array = np.asarray(scale_values, dtype=SCALE_DTYPE)
    scale_hex = scale_array.tobytes(order="C").hex()
    scales = cast(tuple[float, float, float, float], tuple(float(value) for value in scale_array))
    body = _metadata_body(shape, scales, scale_hex)
    metadata = NormalizationMetadata(
        profile_sha256=normalization_profile_sha256(),
        modality_order=MODALITY_ORDER,
        source_shape_xyz=shape,
        scales=scales,
        scales_little_endian_hex=scale_hex,
        scale_dtype="little-endian-float32",
        scale_id=canonical_sha256(body),
    )
    for array in normalized:
        array.setflags(write=False)
    validate_normalization_metadata(metadata)
    return NormalizedModalities(
        modalities_xyz=cast(
            tuple[Float32Array, Float32Array, Float32Array, Float32Array], normalized
        ),
        metadata=metadata,
    )


def inverse_normalization_cdhw(
    normalized_cdhw: npt.ArrayLike, metadata: NormalizationMetadata
) -> Float32Array:
    """Apply the exact serialized scales to a reconstructed C,D,H,W tensor."""

    validate_normalization_metadata(metadata)
    normalized = np.asarray(normalized_cdhw)
    if normalized.ndim != 4 or normalized.shape[0] != 4:
        raise DataFoundationError("normalization inverse requires [4,D,H,W]")
    if normalized.dtype != np.dtype(np.float32) or not np.isfinite(normalized).all():
        raise DataFoundationError("normalization inverse requires finite float32 values")
    scales = np.frombuffer(bytes.fromhex(metadata.scales_little_endian_hex), dtype=SCALE_DTYPE)
    restored = np.multiply(
        normalized,
        scales.reshape(4, 1, 1, 1),
        dtype=np.float32,
    )
    return np.asarray(restored, dtype="<f4", order="C")
