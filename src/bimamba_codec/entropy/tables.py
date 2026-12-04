"""Immutable project-side entropy table records; no coder or payload output."""

from __future__ import annotations

import math
from collections.abc import Sequence

from bimamba_codec.utils.hashing import canonical_sha256, require_sha256

from .contracts import (
    ENTROPY_TABLE_EXPORT_ABI,
    EntropyTableFreshness,
    ExportedEntropyTables,
)


class EntropyTableError(ValueError):
    """Raised when a model-side integer table record is invalid."""


def build_exported_entropy_tables(
    *,
    family: str,
    implementation_identity: str,
    precision: int,
    cdf: Sequence[Sequence[int]],
    offsets: Sequence[int],
    cdf_lengths: Sequence[int],
    scale_table: Sequence[float] | None,
    source_state_sha256: str,
    state_schema_sha256: str,
    freshness: EntropyTableFreshness,
) -> ExportedEntropyTables:
    """Validate and freeze exact integer table values into tuple-backed records."""

    if not family.strip() or not implementation_identity.strip():
        raise EntropyTableError("table family and implementation identity must be nonempty")
    if isinstance(precision, bool) or not isinstance(precision, int) or precision != 16:
        raise EntropyTableError("entropy table precision must be the frozen value 16")
    if freshness is not EntropyTableFreshness.FRESH:
        raise EntropyTableError("only fresh entropy tables may be exported")
    try:
        state_hash = require_sha256(source_state_sha256, "source state SHA-256")
        schema_hash = require_sha256(state_schema_sha256, "state schema SHA-256")
    except ValueError as error:
        raise EntropyTableError(str(error)) from error

    frozen_cdf = tuple(tuple(row) for row in cdf)
    frozen_offsets = tuple(offsets)
    frozen_lengths = tuple(cdf_lengths)
    frozen_scales = None if scale_table is None else tuple(scale_table)
    row_count = len(frozen_cdf)
    if row_count == 0 or len(frozen_offsets) != row_count or len(frozen_lengths) != row_count:
        raise EntropyTableError("CDF rows, offsets, and lengths must be nonempty and aligned")

    terminal = 1 << precision
    for row_index, (row, length) in enumerate(zip(frozen_cdf, frozen_lengths, strict=True)):
        if (
            isinstance(length, bool)
            or not isinstance(length, int)
            or length < 2
            or length > len(row)
        ):
            raise EntropyTableError(
                f"CDF row {row_index} length must select at least two stored entries"
            )
        if any(isinstance(value, bool) or not isinstance(value, int) for value in row):
            raise EntropyTableError(f"CDF row {row_index} must contain integers")
        active_row = row[:length]
        if active_row[0] != 0 or active_row[-1] != terminal:
            raise EntropyTableError(
                f"CDF row {row_index} must start at zero and terminate at 2^precision"
            )
        if any(left >= right for left, right in zip(active_row, active_row[1:])):
            raise EntropyTableError(f"CDF row {row_index} must be strictly increasing")
    if any(isinstance(value, bool) or not isinstance(value, int) for value in frozen_offsets):
        raise EntropyTableError("CDF offsets must be integers")
    if frozen_scales is not None:
        if len(frozen_scales) != row_count or any(
            not isinstance(value, int | float)
            or isinstance(value, bool)
            or not math.isfinite(float(value))
            or value <= 0
            for value in frozen_scales
        ):
            raise EntropyTableError("scale table values must be finite and positive")
        if any(left >= right for left, right in zip(frozen_scales, frozen_scales[1:])):
            raise EntropyTableError("scale table values must be strictly increasing")

    content = {
        "abi": ENTROPY_TABLE_EXPORT_ABI,
        "family": family,
        "implementation_identity": implementation_identity,
        "precision": precision,
        "cdf": frozen_cdf,
        "offsets": frozen_offsets,
        "cdf_lengths": frozen_lengths,
        "scale_table": frozen_scales,
        "source_state_sha256": state_hash,
        "state_schema_sha256": schema_hash,
    }
    return ExportedEntropyTables(
        abi=ENTROPY_TABLE_EXPORT_ABI,
        family=family,
        implementation_identity=implementation_identity,
        precision=precision,
        cdf=frozen_cdf,
        offsets=frozen_offsets,
        cdf_lengths=frozen_lengths,
        scale_table=frozen_scales,
        source_state_sha256=state_hash,
        state_schema_sha256=schema_hash,
        table_content_sha256=canonical_sha256(content),
        freshness=freshness,
    )
