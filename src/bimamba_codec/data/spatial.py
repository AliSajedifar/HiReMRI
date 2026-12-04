"""Original-orientation axis mapping and exact symmetric stride padding."""

from __future__ import annotations

from dataclasses import dataclass
from typing import cast

import numpy as np
import numpy.typing as npt

from .hashing import canonical_sha256
from .normalization import MODALITY_ORDER
from .types import DataFoundationError, NiftiGeometry, Role

Float32Array = npt.NDArray[np.float32]
BoolArray = npt.NDArray[np.bool_]


@dataclass(frozen=True, slots=True)
class AxisMappingMetadata:
    profile_sha256: str
    modality_order: tuple[Role, Role, Role, Role]
    source_axes: tuple[str, str, str]
    model_axes: tuple[str, str, str, str]
    source_shape_xyz: tuple[int, int, int]
    model_shape_cdhw: tuple[int, int, int, int]


@dataclass(frozen=True, slots=True)
class PadMetadata:
    profile_sha256: str
    total_stride: int
    original_shape_dhw: tuple[int, int, int]
    padded_shape_dhw: tuple[int, int, int]
    d_low: int
    d_high: int
    h_low: int
    h_high: int
    w_low: int
    w_high: int


@dataclass(frozen=True, slots=True)
class PaddedTensor:
    tensor_cdhw: Float32Array
    metadata: PadMetadata


def axis_mapping_profile_sha256() -> str:
    return canonical_sha256(
        {
            "abi": "bimamba-original-orientation-axis-map-v1",
            "modality_order": tuple(role.value for role in MODALITY_ORDER),
            "source_axes": ("X", "Y", "Z"),
            "model_axes": ("C", "D=Z", "H=Y", "W=X"),
            "forward_transpose": (0, 3, 2, 1),
            "inverse_transpose": (0, 3, 2, 1),
            "reorient": False,
            "resample": False,
        }
    )


def spatial_profile_sha256(total_stride: int) -> str:
    _validate_stride(total_stride)
    return canonical_sha256(
        {
            "abi": "bimamba-minimal-symmetric-zero-pad-v1",
            "axis_mapping_profile_sha256": axis_mapping_profile_sha256(),
            "total_stride": total_stride,
            "per_axis_total": "(S-(n mod S)) mod S",
            "low": "floor(total/2)",
            "high": "total-low",
            "mode": "constant-zero",
            "retry_padding": False,
        }
    )


def _validate_stride(total_stride: int) -> None:
    if isinstance(total_stride, bool) or not isinstance(total_stride, int) or total_stride <= 0:
        raise DataFoundationError("audited total stride must be a positive integer")


def _shape3(shape: tuple[int, ...], label: str) -> tuple[int, int, int]:
    if len(shape) != 3 or any(value <= 0 for value in shape):
        raise DataFoundationError(f"{label} must contain three positive dimensions")
    return cast(tuple[int, int, int], tuple(int(value) for value in shape))


def modalities_xyz_to_cdhw(
    modalities_xyz: tuple[npt.ArrayLike, npt.ArrayLike, npt.ArrayLike, npt.ArrayLike],
) -> tuple[Float32Array, AxisMappingMetadata]:
    """Map ordered XYZ modalities to C,D=Z,H=Y,W=X without reorientation."""

    arrays = tuple(np.asarray(array) for array in modalities_xyz)
    if any(array.ndim != 3 for array in arrays):
        raise DataFoundationError("axis mapping requires four exactly 3D modalities")
    if any(array.dtype != np.dtype(np.float32) for array in arrays):
        raise DataFoundationError("axis mapping requires canonical float32 modalities")
    if any(not np.isfinite(array).all() for array in arrays):
        raise DataFoundationError("axis mapping requires finite modalities")
    source_shape = _shape3(arrays[0].shape, "source XYZ shape")
    if any(array.shape != source_shape for array in arrays[1:]):
        raise DataFoundationError("axis mapping modalities must share one XYZ shape")
    stacked_cxyz = np.stack(arrays, axis=0)
    mapped = np.asarray(np.transpose(stacked_cxyz, (0, 3, 2, 1)), dtype="<f4", order="C")
    mapped.setflags(write=False)
    model_shape = cast(tuple[int, int, int, int], tuple(int(value) for value in mapped.shape))
    metadata = AxisMappingMetadata(
        profile_sha256=axis_mapping_profile_sha256(),
        modality_order=MODALITY_ORDER,
        source_axes=("X", "Y", "Z"),
        model_axes=("C", "D=Z", "H=Y", "W=X"),
        source_shape_xyz=source_shape,
        model_shape_cdhw=model_shape,
    )
    return mapped, metadata


def validate_axis_mapping_metadata(metadata: AxisMappingMetadata) -> None:
    if metadata.profile_sha256 != axis_mapping_profile_sha256():
        raise DataFoundationError("axis mapping profile signature mismatch")
    if metadata.modality_order != MODALITY_ORDER:
        raise DataFoundationError("axis mapping modality order mismatch")
    if metadata.source_axes != ("X", "Y", "Z") or metadata.model_axes != (
        "C",
        "D=Z",
        "H=Y",
        "W=X",
    ):
        raise DataFoundationError("axis mapping metadata has unknown axes")
    _shape3(metadata.source_shape_xyz, "axis source XYZ shape")
    expected = (
        4,
        metadata.source_shape_xyz[2],
        metadata.source_shape_xyz[1],
        metadata.source_shape_xyz[0],
    )
    if metadata.model_shape_cdhw != expected:
        raise DataFoundationError("axis mapping shape metadata is inconsistent")


def cdhw_to_modalities_xyz(
    tensor_cdhw: npt.ArrayLike, metadata: AxisMappingMetadata
) -> tuple[Float32Array, Float32Array, Float32Array, Float32Array]:
    validate_axis_mapping_metadata(metadata)
    tensor = np.asarray(tensor_cdhw)
    if tensor.shape != metadata.model_shape_cdhw or tensor.dtype != np.dtype(np.float32):
        raise DataFoundationError("inverse axis mapping tensor does not match metadata")
    if not np.isfinite(tensor).all():
        raise DataFoundationError("inverse axis mapping requires finite values")
    cxyz = np.asarray(np.transpose(tensor, (0, 3, 2, 1)), dtype="<f4", order="C")
    result = tuple(np.array(cxyz[index], dtype="<f4", order="C", copy=True) for index in range(4))
    for array in result:
        array.setflags(write=False)
    return cast(tuple[Float32Array, Float32Array, Float32Array, Float32Array], result)


def compute_pad_metadata(
    original_shape_dhw: tuple[int, int, int], total_stride: int
) -> PadMetadata:
    _validate_stride(total_stride)
    shape = _shape3(original_shape_dhw, "original DHW shape")
    totals = tuple((total_stride - (length % total_stride)) % total_stride for length in shape)
    lows = tuple(total // 2 for total in totals)
    highs = tuple(total - low for total, low in zip(totals, lows, strict=True))
    padded = cast(
        tuple[int, int, int],
        tuple(length + total for length, total in zip(shape, totals, strict=True)),
    )
    return PadMetadata(
        profile_sha256=spatial_profile_sha256(total_stride),
        total_stride=total_stride,
        original_shape_dhw=shape,
        padded_shape_dhw=padded,
        d_low=lows[0],
        d_high=highs[0],
        h_low=lows[1],
        h_high=highs[1],
        w_low=lows[2],
        w_high=highs[2],
    )


def validate_pad_metadata(metadata: PadMetadata) -> None:
    if metadata.profile_sha256 != spatial_profile_sha256(metadata.total_stride):
        raise DataFoundationError("spatial padding profile signature mismatch")
    expected = compute_pad_metadata(metadata.original_shape_dhw, metadata.total_stride)
    if metadata != expected:
        raise DataFoundationError("spatial padding metadata is inconsistent")
    if any(length % metadata.total_stride for length in metadata.padded_shape_dhw):
        raise DataFoundationError("padded shape is not divisible by total stride")


def pad_cdhw(tensor_cdhw: npt.ArrayLike, total_stride: int) -> PaddedTensor:
    tensor = np.asarray(tensor_cdhw)
    if tensor.ndim != 4 or tensor.shape[0] != 4:
        raise DataFoundationError("spatial padding requires [4,D,H,W]")
    if tensor.dtype != np.dtype(np.float32) or not np.isfinite(tensor).all():
        raise DataFoundationError("spatial padding requires finite float32 values")
    shape = _shape3(tensor.shape[1:], "tensor DHW shape")
    metadata = compute_pad_metadata(shape, total_stride)
    pad_width = (
        (0, 0),
        (metadata.d_low, metadata.d_high),
        (metadata.h_low, metadata.h_high),
        (metadata.w_low, metadata.w_high),
    )
    padded = np.asarray(
        np.pad(tensor, pad_width, mode="constant", constant_values=0.0),
        dtype="<f4",
        order="C",
    )
    padded.setflags(write=False)
    return PaddedTensor(tensor_cdhw=padded, metadata=metadata)


def _unpad_slices(metadata: PadMetadata) -> tuple[slice, slice, slice]:
    return (
        slice(metadata.d_low, metadata.d_low + metadata.original_shape_dhw[0]),
        slice(metadata.h_low, metadata.h_low + metadata.original_shape_dhw[1]),
        slice(metadata.w_low, metadata.w_low + metadata.original_shape_dhw[2]),
    )


def unpad_cdhw(padded_cdhw: npt.ArrayLike, metadata: PadMetadata) -> Float32Array:
    validate_pad_metadata(metadata)
    padded = np.asarray(padded_cdhw)
    expected_shape = (4, *metadata.padded_shape_dhw)
    if padded.shape != expected_shape or padded.dtype != np.dtype(np.float32):
        raise DataFoundationError("padded tensor does not match spatial metadata")
    d_slice, h_slice, w_slice = _unpad_slices(metadata)
    restored = np.array(padded[:, d_slice, h_slice, w_slice], dtype="<f4", order="C", copy=True)
    restored.setflags(write=False)
    return restored


def pad_support_dhw(support_dhw: npt.ArrayLike, metadata: PadMetadata) -> BoolArray:
    validate_pad_metadata(metadata)
    support = np.asarray(support_dhw)
    if support.shape != metadata.original_shape_dhw or support.dtype != np.dtype(np.bool_):
        raise DataFoundationError("support mask does not match unpadded spatial metadata")
    padded = np.asarray(
        np.pad(
            support,
            (
                (metadata.d_low, metadata.d_high),
                (metadata.h_low, metadata.h_high),
                (metadata.w_low, metadata.w_high),
            ),
            mode="constant",
            constant_values=False,
        ),
        dtype=np.bool_,
        order="C",
    )
    padded.setflags(write=False)
    return padded


def restore_modalities_xyz(
    padded_cdhw: npt.ArrayLike,
    axis_metadata: AxisMappingMetadata,
    pad_metadata: PadMetadata,
) -> tuple[Float32Array, Float32Array, Float32Array, Float32Array]:
    unpadded = unpad_cdhw(padded_cdhw, pad_metadata)
    if unpadded.shape != axis_metadata.model_shape_cdhw:
        raise DataFoundationError("spatial and axis metadata do not reconcile")
    return cdhw_to_modalities_xyz(unpadded, axis_metadata)


def restore_geometry(geometry: NiftiGeometry, axis_metadata: AxisMappingMetadata) -> NiftiGeometry:
    """Validate and return unchanged original geometry; no resampling is allowed."""

    validate_axis_mapping_metadata(axis_metadata)
    if geometry.shape_xyz != axis_metadata.source_shape_xyz:
        raise DataFoundationError("geometry shape does not match source-axis metadata")
    return geometry
