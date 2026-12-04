"""Canonical structural and value hashing hooks for entropy backend state."""

from __future__ import annotations

import hashlib
from collections.abc import Iterable
from dataclasses import dataclass

import torch
import torch.nn as nn
from torch import Tensor

from bimamba_codec.utils.hashing import canonical_json_bytes, canonical_sha256, is_sha256

from .contracts import (
    ENTROPY_STATE_SCHEMA_ABI,
    EntropyStateEntry,
    EntropyStateManifest,
    EntropyStateRole,
    EntropyTableFreshness,
)

_DERIVED_TABLE_BUFFER_NAMES = frozenset({"_offset", "_quantized_cdf", "_cdf_length", "scale_table"})


class EntropyStateError(ValueError):
    """Raised when entropy state cannot be represented canonically."""


@dataclass(frozen=True, slots=True)
class EntropyTableLifecycle:
    """Pure binding between learned entropy source state and derived tables."""

    freshness: EntropyTableFreshness
    current_source_state_sha256: str
    table_source_state_sha256: str | None
    derived_state_sha256: str | None
    last_invalidation_reason: str | None = None

    def __post_init__(self) -> None:
        _require_state_hash(self.current_source_state_sha256, "current source state")
        if self.table_source_state_sha256 is not None:
            _require_state_hash(self.table_source_state_sha256, "table source state")
        if self.derived_state_sha256 is not None:
            _require_state_hash(self.derived_state_sha256, "derived state")
        if self.last_invalidation_reason is not None and not self.last_invalidation_reason.strip():
            raise EntropyStateError("freshness invalidation reason must be nonempty")
        if self.freshness is EntropyTableFreshness.UNINITIALIZED:
            if self.table_source_state_sha256 is not None or self.derived_state_sha256 is not None:
                raise EntropyStateError("uninitialized entropy tables cannot bind derived state")
        elif self.freshness is EntropyTableFreshness.FRESH:
            if (
                self.table_source_state_sha256 != self.current_source_state_sha256
                or self.derived_state_sha256 is None
            ):
                raise EntropyStateError(
                    "fresh entropy tables must bind the current source and derived state"
                )
        elif self.freshness is EntropyTableFreshness.STALE:
            if self.table_source_state_sha256 is None or self.derived_state_sha256 is None:
                raise EntropyStateError("stale entropy tables must retain their prior binding")
            if self.last_invalidation_reason is None:
                raise EntropyStateError("stale entropy tables require an invalidation reason")
        else:
            raise EntropyStateError(f"unsupported entropy table freshness: {self.freshness!r}")


def build_entropy_state_manifest(
    module: nn.Module,
    *,
    wrapper_abi: str,
    backend_identity: str,
    auxiliary_parameter_names: Iterable[str] = (),
    table_freshness: EntropyTableFreshness = EntropyTableFreshness.UNINITIALIZED,
    source_state_sha256: str | None = None,
) -> EntropyStateManifest:
    """Describe entropy state structure without including learned tensor values."""

    if not wrapper_abi.strip() or not backend_identity.strip():
        raise EntropyStateError("wrapper ABI and backend identity must be nonempty")
    auxiliary_names = tuple(sorted(auxiliary_parameter_names))
    if len(auxiliary_names) != len(set(auxiliary_names)):
        raise EntropyStateError("auxiliary parameter names must be unique")

    named_parameters = tuple(sorted(module.named_parameters(), key=lambda item: item[0]))
    parameter_names = {name for name, _ in named_parameters}
    unknown_auxiliary = set(auxiliary_names) - parameter_names
    if unknown_auxiliary:
        raise EntropyStateError(
            "auxiliary manifest names unknown parameters: " + ", ".join(sorted(unknown_auxiliary))
        )

    parameters = tuple(
        _entry(
            name,
            tensor,
            EntropyStateRole.AUXILIARY_QUANTILE
            if name in auxiliary_names
            else EntropyStateRole.MAIN_PARAMETER,
            requires_grad=tensor.requires_grad,
        )
        for name, tensor in named_parameters
    )
    buffers = tuple(
        _entry(
            name,
            tensor,
            EntropyStateRole.DERIVED_TABLE_BUFFER
            if name.rsplit(".", 1)[-1] in _DERIVED_TABLE_BUFFER_NAMES
            else EntropyStateRole.PERSISTENT_BUFFER,
            requires_grad=False,
        )
        for name, tensor in sorted(module.named_buffers(), key=lambda item: item[0])
    )
    all_entries = tuple(sorted((*parameters, *buffers), key=lambda entry: entry.name))
    parameters = tuple(
        entry
        for entry in all_entries
        if entry.role in {EntropyStateRole.MAIN_PARAMETER, EntropyStateRole.AUXILIARY_QUANTILE}
    )
    buffers = tuple(
        entry
        for entry in all_entries
        if entry.role in {EntropyStateRole.PERSISTENT_BUFFER, EntropyStateRole.DERIVED_TABLE_BUFFER}
    )
    schema_payload = {
        "abi": ENTROPY_STATE_SCHEMA_ABI,
        "wrapper_abi": wrapper_abi,
        "backend_identity": backend_identity,
        "parameters": parameters,
        "buffers": buffers,
    }
    return EntropyStateManifest(
        abi=ENTROPY_STATE_SCHEMA_ABI,
        wrapper_abi=wrapper_abi,
        backend_identity=backend_identity,
        parameters=parameters,
        buffers=buffers,
        table_freshness=table_freshness,
        source_state_sha256=source_state_sha256,
        state_schema_sha256=canonical_sha256(schema_payload),
    )


def entropy_state_value_sha256(module: nn.Module) -> str:
    """Hash sorted tensor names, metadata, and exact contiguous CPU value bytes."""

    digest = hashlib.sha256()
    state = module.state_dict()
    for name in sorted(state):
        tensor = state[name]
        if tensor.layout != torch.strided:
            raise EntropyStateError(f"entropy state tensor {name!r} must be strided")
        value = tensor.detach().to(device="cpu").contiguous()
        header = {
            "name": name,
            "shape": list(value.shape),
            "dtype": str(value.dtype).removeprefix("torch."),
        }
        header_bytes = canonical_json_bytes(header)
        digest.update(len(header_bytes).to_bytes(8, byteorder="little", signed=False))
        digest.update(header_bytes)
        raw_bytes = value.reshape(-1).view(torch.uint8).numpy().tobytes(order="C")
        digest.update(len(raw_bytes).to_bytes(8, byteorder="little", signed=False))
        digest.update(raw_bytes)
    return digest.hexdigest()


def entropy_source_state_sha256(module: nn.Module) -> str:
    """Hash parameters and persistent buffers, excluding derived table buffers."""

    state = module.state_dict()
    return _hash_state_subset(
        (
            (name, tensor)
            for name, tensor in state.items()
            if name.rsplit(".", 1)[-1] not in _DERIVED_TABLE_BUFFER_NAMES
        ),
        domain="entropy_source_state_v1",
    )


def entropy_derived_table_state_sha256(module: nn.Module) -> str:
    """Hash only derived table buffers without updating or exporting them."""

    state = module.state_dict()
    return _hash_state_subset(
        (
            (name, tensor)
            for name, tensor in state.items()
            if name.rsplit(".", 1)[-1] in _DERIVED_TABLE_BUFFER_NAMES
        ),
        domain="entropy_derived_table_state_v1",
    )


def entropy_derived_state_sha256(module: nn.Module) -> str:
    """Short alias for the derived-table state hash."""

    return entropy_derived_table_state_sha256(module)


def uninitialized_entropy_table_lifecycle(
    current_source_state_sha256: str,
) -> EntropyTableLifecycle:
    """Create an explicit no-table lifecycle record."""

    return EntropyTableLifecycle(
        freshness=EntropyTableFreshness.UNINITIALIZED,
        current_source_state_sha256=current_source_state_sha256,
        table_source_state_sha256=None,
        derived_state_sha256=None,
    )


def bind_fresh_entropy_table_lifecycle(
    current_source_state_sha256: str,
    derived_state_sha256: str,
) -> EntropyTableLifecycle:
    """Validate a future table binding without building or exporting tables."""

    return EntropyTableLifecycle(
        freshness=EntropyTableFreshness.FRESH,
        current_source_state_sha256=current_source_state_sha256,
        table_source_state_sha256=current_source_state_sha256,
        derived_state_sha256=derived_state_sha256,
    )


def transition_entropy_table_freshness(
    lifecycle: EntropyTableLifecycle,
    *,
    current_source_state_sha256: str,
    invalidation_reason: str,
) -> EntropyTableLifecycle:
    """Apply one source-state transition; forward-only reuse is a no-op."""

    if not isinstance(lifecycle, EntropyTableLifecycle):
        raise TypeError("freshness transition requires EntropyTableLifecycle")
    _require_state_hash(current_source_state_sha256, "current source state")
    if not isinstance(invalidation_reason, str) or not invalidation_reason.strip():
        raise EntropyStateError("freshness transition requires a nonempty reason")
    if current_source_state_sha256 == lifecycle.current_source_state_sha256:
        return lifecycle
    if lifecycle.freshness is EntropyTableFreshness.UNINITIALIZED:
        return EntropyTableLifecycle(
            freshness=EntropyTableFreshness.UNINITIALIZED,
            current_source_state_sha256=current_source_state_sha256,
            table_source_state_sha256=None,
            derived_state_sha256=None,
            last_invalidation_reason=invalidation_reason,
        )
    return EntropyTableLifecycle(
        freshness=EntropyTableFreshness.STALE,
        current_source_state_sha256=current_source_state_sha256,
        table_source_state_sha256=lifecycle.table_source_state_sha256,
        derived_state_sha256=lifecycle.derived_state_sha256,
        last_invalidation_reason=invalidation_reason,
    )


def _hash_state_subset(
    named_tensors: Iterable[tuple[str, Tensor]],
    *,
    domain: str,
) -> str:
    digest = hashlib.sha256()
    domain_bytes = canonical_json_bytes({"domain": domain})
    digest.update(len(domain_bytes).to_bytes(8, byteorder="little", signed=False))
    digest.update(domain_bytes)
    entries = tuple(sorted(named_tensors, key=lambda item: item[0]))
    names = tuple(name for name, _ in entries)
    if len(names) != len(set(names)):
        raise EntropyStateError("entropy state subset contains duplicate names")
    for name, tensor in entries:
        if tensor.layout != torch.strided:
            raise EntropyStateError(f"entropy state tensor {name!r} must be strided")
        value = tensor.detach().to(device="cpu").contiguous()
        header = canonical_json_bytes(
            {
                "name": name,
                "shape": list(value.shape),
                "dtype": str(value.dtype).removeprefix("torch."),
            }
        )
        digest.update(len(header).to_bytes(8, byteorder="little", signed=False))
        digest.update(header)
        raw = value.reshape(-1).view(torch.uint8).numpy().tobytes(order="C")
        digest.update(len(raw).to_bytes(8, byteorder="little", signed=False))
        digest.update(raw)
    return digest.hexdigest()


def _require_state_hash(value: str, label: str) -> None:
    if not is_sha256(value):
        raise EntropyStateError(f"{label} must be a lowercase SHA-256")


def _entry(
    name: str,
    tensor: Tensor,
    role: EntropyStateRole,
    *,
    requires_grad: bool,
) -> EntropyStateEntry:
    return EntropyStateEntry(
        name=name,
        role=role,
        shape=tuple(int(size) for size in tensor.shape),
        dtype=str(tensor.dtype).removeprefix("torch."),
        requires_grad=requires_grad,
    )
