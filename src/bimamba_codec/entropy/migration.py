"""Read-only entropy migration classification; never fills missing learned state."""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
from enum import StrEnum

import torch
from torch import Tensor

from .foundation import TABLE_NAMES, EntropyProfile


class MigrationVerdict(StrEnum):
    MIGRATABLE_WITHOUT_RETRAINING = "MIGRATABLE_WITHOUT_RETRAINING"
    REQUIRES_ENTROPY_CALIBRATION = "REQUIRES_ENTROPY_CALIBRATION"
    REQUIRES_RETRAINING_UNDER_FINAL_ENTROPY_MODEL = "REQUIRES_RETRAINING_UNDER_FINAL_ENTROPY_MODEL"


@dataclass(frozen=True)
class MigrationAssessment:
    verdict: MigrationVerdict | None
    reasons: tuple[str, ...]
    missing: tuple[str, ...]
    unexpected: tuple[str, ...]
    incompatible: tuple[str, ...]


def assess_migration(
    state: Mapping[str, Tensor],
    expected_state: Mapping[str, Tensor],
    *,
    source_profile: EntropyProfile,
    final_profile: EntropyProfile | None,
) -> MigrationAssessment:
    """Compare a verified source schema and an explicitly chosen final scale policy.

    Callers must verify checkpoint identity and source entropy semantics first.
    This function cannot authenticate those facts from tensor keys alone. It assumes
    the retained 1.2.8 families, center rules and learned density stay fixed. Changing
    a nonlearned scale table is a calibration/export migration, not a silent resume.
    """
    missing = tuple(sorted(set(expected_state) - set(state)))
    unexpected = tuple(sorted(set(state) - set(expected_state)))
    incompatible = []
    for name in sorted(set(state) & set(expected_state)):
        value, expected = state[name], expected_state[name]
        is_table = name.rsplit(".", 1)[-1] in TABLE_NAMES
        if (
            value.dtype != expected.dtype
            or value.device.type != "cpu"
            or (not is_table and value.shape != expected.shape)
            or (value.is_floating_point() and not bool(torch.isfinite(value).all()))
        ):
            incompatible.append(name)
    if missing or unexpected or incompatible:
        return MigrationAssessment(
            MigrationVerdict.REQUIRES_RETRAINING_UNDER_FINAL_ENTROPY_MODEL,
            ("incompatible source schema; no missing learned values may be initialized",),
            missing,
            unexpected,
            tuple(incompatible),
        )
    if final_profile is None:
        return MigrationAssessment(
            None, ("final scale table has not been supplied/frozen",), (), (), ()
        )
    if source_profile != final_profile:
        return MigrationAssessment(
            MigrationVerdict.REQUIRES_ENTROPY_CALIBRATION,
            (
                "replace the explicitly changed nonlearned scale table on a derivative and regenerate CDFs; "
                "requalify indexes and rate estimates; retain every learned parameter",
            ),
            (),
            (),
            (),
        )
    return MigrationAssessment(
        MigrationVerdict.MIGRATABLE_WITHOUT_RETRAINING,
        (
            "all source parameters/buffers match; identical numerical policy; "
            "CDF generation with update_quantiles=False is deterministic export, not training",
        ),
        (),
        (),
        (),
    )
