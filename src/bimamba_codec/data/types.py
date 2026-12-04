"""Immutable governance records shared by Dataset Foundation Batch A."""

from __future__ import annotations

from dataclasses import dataclass
from enum import StrEnum
from typing import TypeAlias

JSONValue: TypeAlias = None | bool | int | float | str | list["JSONValue"] | dict[str, "JSONValue"]


class DataFoundationError(ValueError):
    """Base class for fail-closed dataset-governance errors."""


class Role(StrEnum):
    T1N = "t1n"
    T1C = "t1c"
    T2W = "t2w"
    T2F = "t2f"
    SEG = "seg"


ROLE_ORDER = (Role.T1N, Role.T1C, Role.T2W, Role.T2F, Role.SEG)


class FindingStatus(StrEnum):
    PASS = "PASS"
    WARN = "WARN"
    FAIL = "FAIL"
    QUARANTINE = "QUARANTINE"


class Partition(StrEnum):
    TRAIN = "train"
    VALIDATION = "validation"
    TEST = "test"


@dataclass(frozen=True, slots=True)
class PatientRecord:
    patient_id: str


@dataclass(frozen=True, slots=True)
class ExaminationRecord:
    examination_id: str
    patient_id: str
    timepoint_id: str
    site_category: str


@dataclass(frozen=True, slots=True)
class FileRecord:
    file_id: str
    examination_id: str
    role: Role
    relative_path: str
    byte_count: int
    source_sha256: str


@dataclass(frozen=True, slots=True)
class QuarantineRecord:
    relative_path: str
    reason_code: str
    detail: str


@dataclass(frozen=True, slots=True)
class InventoryManifest:
    schema_version: str
    release_id: str
    release_sha256: str
    crosswalk_sha256: str
    alias_grammar_sha256: str
    expected_candidate_examinations: int
    patients: tuple[PatientRecord, ...]
    examinations: tuple[ExaminationRecord, ...]
    files: tuple[FileRecord, ...]
    quarantines: tuple[QuarantineRecord, ...]
    manifest_sha256: str


@dataclass(frozen=True, slots=True)
class NiftiGeometry:
    shape_xyz: tuple[int, int, int]
    spacing_xyz_mm: tuple[float, float, float]
    affine: tuple[tuple[float, float, float, float], ...]
    qform: tuple[tuple[float, float, float, float], ...] | None
    sform: tuple[tuple[float, float, float, float], ...] | None
    orientation: tuple[str, str, str]
    handedness: int


@dataclass(frozen=True, slots=True)
class NiftiRecord:
    file_id: str
    source_sha256: str
    decompressed_sha256: str
    canonical_voxel_sha256: str
    declared_dtype: str
    effective_dtype: str
    slope: float
    intercept: float
    geometry: NiftiGeometry
    finite: bool
    pre_cast_finite: bool = True
    post_cast_finite: bool = True
    audit_v4: dict[str, JSONValue] | None = None


@dataclass(frozen=True, slots=True)
class Finding:
    finding_id: str
    examination_id: str
    file_id: str | None
    check_code: str
    status: FindingStatus
    measured_value: float | int | str | None
    unit: str | None
    threshold_reference: str
    evidence_sha256: str | None
    reason_code: str


@dataclass(frozen=True, slots=True)
class ReviewEvidence:
    examination_id: str
    selection_reason: str
    evidence_sha256: str
    relative_path: str


@dataclass(frozen=True, slots=True)
class AdjudicationRecord:
    adjudication_id: str
    finding_id: str
    disposition: str
    reason_code: str
    reviewer_ids: tuple[str, ...]
    reviewer_signature_sha256: tuple[str, ...]
    waiver_rule_id: str | None
    supersedes: str | None


@dataclass(frozen=True, slots=True)
class AcceptedCohortManifest:
    schema_version: str
    inventory_sha256: str
    qc_profile_sha256: str
    review_profile_sha256: str
    adjudication_ledger_sha256: str
    accepted_patient_ids: tuple[str, ...]
    accepted_examination_ids: tuple[str, ...]
    rejected_examination_ids: tuple[str, ...]
    manifest_sha256: str


@dataclass(frozen=True, slots=True)
class BalanceRow:
    patient_id: str
    site_category: str
    examination_count_class: str
    et_present: bool
    wt_burden_quartile: str
    tc_burden_quartile: str
    et_burden_quartile: str


@dataclass(frozen=True, slots=True)
class BalanceSpecification:
    specification_sha256: str
    candidate_abi_sha256: str
    category_order: tuple[str, ...]


@dataclass(frozen=True, slots=True)
class CandidateScore:
    maximum_absolute_standardized_imbalance: float
    total_imbalance: float
    assignment_sha256: str


@dataclass(frozen=True, slots=True)
class SplitManifest:
    schema_version: str
    accepted_cohort_sha256: str
    balance_specification_sha256: str
    candidate_abi_sha256: str
    generator: str
    seed: int
    candidate_count: int
    selected_candidate_index: int
    selected_score: CandidateScore
    train_patient_ids: tuple[str, ...]
    validation_patient_ids: tuple[str, ...]
    test_patient_count: int
    test_manifest_sha256: str
    overlap_audit_sha256: str
    manifest_sha256: str


@dataclass(frozen=True, slots=True)
class InternalTestManifest:
    schema_version: str
    accepted_cohort_sha256: str
    patient_ids: tuple[str, ...]
    manifest_sha256: str


@dataclass(frozen=True, slots=True)
class AccessEvent:
    actor: str
    job_class: str
    action: str
    allowed: bool
    manifest_sha256: str
    reason: str
