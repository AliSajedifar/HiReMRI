"""Project-owned model-side entropy contracts with no codec or rate claims."""

from __future__ import annotations

from dataclasses import dataclass, field
from enum import StrEnum
from typing import Literal, TypeAlias

import torch
from torch import Tensor

ENTROPY_CONTRACT_ABI = "bimamba-entropy-contracts-v1"
ENTROPY_STATE_SCHEMA_ABI = "bimamba-entropy-state-schema-v1"
ENTROPY_TABLE_EXPORT_ABI = "bimamba-entropy-table-export-v1"

EstimatedSemantic: TypeAlias = Literal["estimated_diagnostic"]
HardSemantic: TypeAlias = Literal["hard_model_side"]
IndexSemantic: TypeAlias = Literal["model_side_entropy_indexes"]
TableSemantic: TypeAlias = Literal["model_side_entropy_tables"]
FalseFlag: TypeAlias = Literal[False]


class EntropyEstimateMode(StrEnum):
    """Explicit estimate modes; training noise remains a separate gated path."""

    DETERMINISTIC = "deterministic_dequantized_estimate"
    TRAINING = "training_estimate"


class EntropyHardMode(StrEnum):
    """The only model-side hard mode exposed by the foundation."""

    EVALUATION = "hard_evaluation"


class EntropyTableFreshness(StrEnum):
    """Placeholder lifecycle for derived integer entropy tables."""

    UNINITIALIZED = "uninitialized"
    STALE = "stale"
    FRESH = "fresh"


class EntropyStateRole(StrEnum):
    """Stable project roles for backend parameters and buffers."""

    MAIN_PARAMETER = "main_parameter"
    AUXILIARY_QUANTILE = "auxiliary_quantile"
    PERSISTENT_BUFFER = "persistent_buffer"
    DERIVED_TABLE_BUFFER = "derived_table_buffer"


@dataclass(frozen=True, slots=True)
class EntropyIndexes:
    """Shape-preserving model-side indexes, never a coded payload."""

    values: Tensor
    family: str
    implementation_identity: str
    source_state_sha256: str | None = None
    semantic: IndexSemantic = field(init=False, default="model_side_entropy_indexes")
    is_actual_codec_evidence: FalseFlag = field(init=False, default=False)
    is_coder_output: FalseFlag = field(init=False, default=False)

    def __post_init__(self) -> None:
        _require_nonempty_identity(self.family, "index family")
        _require_nonempty_identity(self.implementation_identity, "implementation identity")
        _require_integer_tensor(self.values, "entropy indexes")


@dataclass(frozen=True, slots=True)
class EntropyEstimate:
    """Floating estimated likelihood evidence with an explicit non-claim semantic."""

    value: Tensor
    likelihood: Tensor
    family: str
    implementation_identity: str
    mode: EntropyEstimateMode
    semantic: EstimatedSemantic = field(init=False, default="estimated_diagnostic")
    is_actual_codec_evidence: FalseFlag = field(init=False, default=False)
    is_coder_output: FalseFlag = field(init=False, default=False)

    def __post_init__(self) -> None:
        _require_nonempty_identity(self.family, "estimate family")
        _require_nonempty_identity(self.implementation_identity, "implementation identity")
        _require_float_pair(self.value, self.likelihood, "entropy estimate")


@dataclass(frozen=True, slots=True)
class HardEntropyResult:
    """Hard model-side symbols/dequantization, explicitly not coder output."""

    symbols: Tensor
    dequantized: Tensor
    likelihood: Tensor
    family: str
    implementation_identity: str
    indexes: EntropyIndexes | None = None
    source_state_sha256: str | None = None
    mode: EntropyHardMode = field(init=False, default=EntropyHardMode.EVALUATION)
    semantic: HardSemantic = field(init=False, default="hard_model_side")
    is_actual_codec_evidence: FalseFlag = field(init=False, default=False)
    is_coder_output: FalseFlag = field(init=False, default=False)

    def __post_init__(self) -> None:
        _require_nonempty_identity(self.family, "hard-result family")
        _require_nonempty_identity(self.implementation_identity, "implementation identity")
        _require_integer_tensor(self.symbols, "hard entropy symbols")
        _require_float_pair(self.dequantized, self.likelihood, "hard entropy result")
        if self.symbols.shape != self.dequantized.shape:
            raise ValueError("hard symbols and dequantized values must have the same shape")
        if self.indexes is not None and self.indexes.values.shape != self.symbols.shape:
            raise ValueError("entropy indexes must have the same shape as hard symbols")


@dataclass(frozen=True, slots=True)
class EntropyStateEntry:
    """One structural parameter/buffer entry in an entropy state manifest."""

    name: str
    role: EntropyStateRole
    shape: tuple[int, ...]
    dtype: str
    requires_grad: bool

    def __post_init__(self) -> None:
        _require_nonempty_identity(self.name, "state entry name")
        _require_nonempty_identity(self.dtype, "state entry dtype")
        if any(
            isinstance(size, bool) or not isinstance(size, int) or size < 0 for size in self.shape
        ):
            raise ValueError("state entry dimensions must be nonnegative integers")


@dataclass(frozen=True, slots=True)
class EntropyStateManifest:
    """Canonical structural entropy state plus placeholder table freshness."""

    abi: str
    wrapper_abi: str
    backend_identity: str
    parameters: tuple[EntropyStateEntry, ...]
    buffers: tuple[EntropyStateEntry, ...]
    table_freshness: EntropyTableFreshness
    source_state_sha256: str | None
    state_schema_sha256: str

    def __post_init__(self) -> None:
        _require_nonempty_identity(self.abi, "state manifest ABI")
        _require_nonempty_identity(self.wrapper_abi, "wrapper ABI")
        _require_nonempty_identity(self.backend_identity, "backend identity")
        _require_sha256_text(self.state_schema_sha256, "state schema SHA-256")
        if self.source_state_sha256 is not None:
            _require_sha256_text(self.source_state_sha256, "source state SHA-256")
        parameter_names = [entry.name for entry in self.parameters]
        buffer_names = [entry.name for entry in self.buffers]
        if parameter_names != sorted(parameter_names) or buffer_names != sorted(buffer_names):
            raise ValueError("entropy state manifest entry groups must be sorted by name")
        names = [*parameter_names, *buffer_names]
        if len(names) != len(set(names)):
            raise ValueError("entropy state manifest entries must have unique names")


@dataclass(frozen=True, slots=True)
class ExportedEntropyTables:
    """Immutable model-side integer tables with no codec payload surface."""

    abi: str
    family: str
    implementation_identity: str
    precision: int
    cdf: tuple[tuple[int, ...], ...]
    offsets: tuple[int, ...]
    cdf_lengths: tuple[int, ...]
    scale_table: tuple[float, ...] | None
    source_state_sha256: str
    state_schema_sha256: str
    table_content_sha256: str
    freshness: EntropyTableFreshness
    semantic: TableSemantic = field(init=False, default="model_side_entropy_tables")
    is_actual_codec_evidence: FalseFlag = field(init=False, default=False)
    is_coder_output: FalseFlag = field(init=False, default=False)

    def __post_init__(self) -> None:
        _require_nonempty_identity(self.abi, "table ABI")
        _require_nonempty_identity(self.family, "table family")
        _require_nonempty_identity(self.implementation_identity, "implementation identity")
        _require_sha256_text(self.source_state_sha256, "source state SHA-256")
        _require_sha256_text(self.state_schema_sha256, "state schema SHA-256")
        _require_sha256_text(self.table_content_sha256, "table content SHA-256")


def _require_nonempty_identity(value: str, label: str) -> None:
    if not isinstance(value, str) or not value.strip():
        raise ValueError(f"{label} must be a nonempty string")


def _require_sha256_text(value: str, label: str) -> None:
    if len(value) != 64 or any(character not in "0123456789abcdef" for character in value):
        raise ValueError(f"{label} must be a lowercase SHA-256")


def _require_integer_tensor(tensor: Tensor, label: str) -> None:
    if tensor.dtype not in {
        torch.int8,
        torch.int16,
        torch.int32,
        torch.int64,
        torch.uint8,
    }:
        raise TypeError(f"{label} must use an integer dtype")


def _require_float_pair(value: Tensor, likelihood: Tensor, label: str) -> None:
    if value.shape != likelihood.shape:
        raise ValueError(f"{label} value and likelihood shapes must match")
    if not torch.is_floating_point(value) or not torch.is_floating_point(likelihood):
        raise TypeError(f"{label} values and likelihoods must be floating tensors")
    if value.dtype != likelihood.dtype or value.device != likelihood.device:
        raise ValueError(f"{label} values and likelihoods must share dtype and device")
    if not bool(torch.all(torch.isfinite(value)).item()):
        raise ValueError(f"{label} values must be finite")
    if not bool(torch.all(torch.isfinite(likelihood)).item()) or not bool(
        torch.all(likelihood > 0).item()
    ):
        raise ValueError(f"{label} likelihoods must be finite and positive")
