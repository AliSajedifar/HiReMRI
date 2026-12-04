"""Owner-frozen explicit final scale table and nonlearned buffer migration only."""

from __future__ import annotations

import copy
import hashlib
import json
import struct
from pathlib import Path
from typing import cast

import torch

from .compressai_backend import FactorizedEntropyBottleneck3D, GaussianMeanScaleConditional3D
from .contracts import EntropyTableFreshness
from .foundation import (
    TABLE_NAMES,
    CandidateTables,
    EntropyProfile,
    load_exact_tables,
    source_state_sha256,
    validate_source,
)
from .state import entropy_state_value_sha256
from .tables import build_exported_entropy_tables

FINAL_PROFILE_ID = "gaussian-scale-table-log64-0p11-256-fp32-v1"
FINAL_SCALE_JSON_SHA256 = "c980f98b52840de5d89a1cb9fb7a29bcd51e53258ed3f9a4dfdfaece5529e55f"
FINAL_SCALE_FP32_SHA256 = "c8bdaad683932b580eaf8e0cfb2934d4872c4033cb5955af5d75056c85e98e06"
FINAL_DECISION_SHA256 = "af815f22009e6bbfa18cd17f70655a9b81214a09534a74cec2f7bb05683031b0"
DECISION_FILENAME = "PHASE3A_FINAL_GAUSSIAN_SCALE_TABLE_DECISION.json"


def require_final_profile(profile: EntropyProfile) -> None:
    raw = b"".join(struct.pack("<f", value) for value in profile.scale_table)
    if len(profile.scale_table) != 64 or hashlib.sha256(raw).hexdigest() != FINAL_SCALE_FP32_SHA256:
        raise ValueError("profile contradicts the owner-frozen explicit FP32 scale table")
    if profile.y_options()["scale_bound"] != profile.scale_table[0]:
        raise ValueError("scale bound must equal the first canonical FP32 entry")


def load_final_profile(scale_table_path: Path) -> EntropyProfile:
    """Read the authoritative bytes; no formula, defaults or silent canonicalization."""
    raw = scale_table_path.read_bytes()
    if hashlib.sha256(raw).hexdigest() != FINAL_SCALE_JSON_SHA256:
        raise ValueError("final scale-table JSON SHA-256 mismatch")
    decision_raw = scale_table_path.with_name(DECISION_FILENAME).read_bytes()
    if hashlib.sha256(decision_raw).hexdigest() != FINAL_DECISION_SHA256:
        raise ValueError("frozen owner decision SHA-256 mismatch")
    values: object = json.loads(raw)
    if not isinstance(values, list) or any(type(value) is not float for value in values):
        raise ValueError("final scale table must contain explicit JSON floating values")
    scales = tuple(cast(list[float], values))
    profile = EntropyProfile(scales)
    if profile.scale_table != scales:
        raise ValueError("explicit final values must already be exact FP32")
    require_final_profile(profile)
    return profile


def final_profile_record(profile: EntropyProfile) -> dict[str, object]:
    require_final_profile(profile)
    return {
        "abi": "bimamba-phase3a-frozen-final-profile-v1",
        "profile_id": FINAL_PROFILE_ID,
        "status": "FROZEN_OWNER_DECISION",
        "owner_decision_sha256": FINAL_DECISION_SHA256,
        "scale_table_json_sha256": FINAL_SCALE_JSON_SHA256,
        "ordered_f32_little_endian_bytes_sha256": FINAL_SCALE_FP32_SHA256,
        "entropy_profile": profile.record(),
        "signature_sha256": profile.signature_sha256,
        "migration_classification": "REQUIRES_ENTROPY_CALIBRATION",
        "retraining_required": False,
        "quantile_changes_authorized": False,
        "learned_tensor_changes_authorized": False,
        "actual_codec_evidence": False,
    }


def derive_final_entropy_buffers(
    z: FactorizedEntropyBottleneck3D,
    y: GaussianMeanScaleConditional3D,
    *,
    source_profile: EntropyProfile,
    final_profile: EntropyProfile,
) -> tuple[FactorizedEntropyBottleneck3D, GaussianMeanScaleConditional3D]:
    """Copy wrappers, rebind implementation metadata, replace only the y scale table.

    Existing y CDFs are invalidated to their uninitialized state. z state, including
    quantiles and tables, is byte-identical. No quantile, optimizer or coder operation.
    """
    require_final_profile(final_profile)
    validate_source(z, source_profile)
    validate_source(y, source_profile)
    if source_profile.z_options() != final_profile.z_options():
        raise ValueError("z policy changes are not authorized")
    source_options, final_options = source_profile.y_options(), final_profile.y_options()
    if {k: v for k, v in source_options.items() if k != "scale_table"} != {
        k: v for k, v in final_options.items() if k != "scale_table"
    }:
        raise ValueError("only a nonlearned y scale-table change is authorized")
    before_z, before_y = entropy_state_value_sha256(z), entropy_state_value_sha256(y)
    final_z, final_y = copy.deepcopy(z), copy.deepcopy(y)
    final_z._backend_identity = final_profile.signature_sha256
    final_y._backend_identity = final_profile.signature_sha256
    final_y._backend._buffers["scale_table"] = torch.tensor(
        final_profile.scale_table, dtype=torch.float32
    )
    for name in TABLE_NAMES:
        final_y._backend._buffers[name] = torch.empty(0, dtype=torch.int32)
    validate_source(final_z, final_profile)
    validate_source(final_y, final_profile)
    if entropy_state_value_sha256(final_z) != before_z:
        raise ValueError("z state changed during final-profile binding")
    new_y_state = final_y.state_dict()
    for name, value in y.state_dict().items():
        if name.rsplit(".", 1)[-1] not in TABLE_NAMES | {"scale_table"}:
            if not torch.equal(value, new_y_state[name]):
                raise ValueError(f"unauthorized y state change: {name}")
    if entropy_state_value_sha256(z) != before_z or entropy_state_value_sha256(y) != before_y:
        raise ValueError("original wrapper mutated during final-profile binding")
    return final_z, final_y


def rebind_preserved_z_tables(
    source_z: FactorizedEntropyBottleneck3D,
    final_z: FactorizedEntropyBottleneck3D,
    *,
    source_profile: EntropyProfile,
    final_profile: EntropyProfile,
    source_tables: CandidateTables,
) -> CandidateTables:
    """Bind unchanged z CDF bytes to the final metadata; never regenerate z tables."""
    require_final_profile(final_profile)
    source_tables.validate_for(source_z, source_profile)
    validate_source(final_z, final_profile)
    if entropy_state_value_sha256(source_z) != entropy_state_value_sha256(final_z):
        raise ValueError("z tensors must be unchanged before metadata rebinding")
    loaded = load_exact_tables(source_z, source_profile, source_tables)
    loaded._backend_identity = final_profile.signature_sha256
    t = source_tables.tables
    source_hash = source_state_sha256(final_z)
    rebound = build_exported_entropy_tables(
        family=t.family,
        implementation_identity=final_profile.signature_sha256,
        precision=t.precision,
        cdf=t.cdf,
        offsets=t.offsets,
        cdf_lengths=t.cdf_lengths,
        scale_table=t.scale_table,
        source_state_sha256=source_hash,
        state_schema_sha256=loaded.state_manifest().state_schema_sha256,
        freshness=EntropyTableFreshness.FRESH,
    )
    result = CandidateTables(final_profile.signature_sha256, rebound, source_hash)
    result.validate_for(final_z, final_profile)
    return result
