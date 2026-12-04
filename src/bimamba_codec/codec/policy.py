"""Trusted local, source-bound adopted owner decisions (never package defaults)."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from bimamba_codec.utils.hashing import canonical_json_bytes, canonical_sha256

ROOT = Path(__file__).parent
POLICY: dict[str, Any] = json.loads((ROOT / "policy.json").read_bytes())
VALUES: dict[str, Any] = POLICY["values"]
LIMITS: dict[str, int | list[int]] = {
    name.removeprefix("limits."): spec["value"]
    for name, spec in VALUES.items()
    if name.startswith("limits.maximum_")
}
RANS_ABI = {
    "record_abi": "bimamba-phase3b-rans-record-v1",
    "approval_sha256": POLICY["approval_sha256"],
    "coder_id": 1,
    "cdf_precision_bits": 16,
    "values": {k: v for k, v in VALUES.items() if k.startswith("rans.")},
    "reference_scope": POLICY["clarifications"]["rans_reference_scope"],
}
SCHEMA = {
    "record_abi": "bimamba-b3mc-schema-v1",
    "approval_sha256": POLICY["approval_sha256"],
    "values": {k: v for k, v in VALUES.items() if k.startswith("b3mc.")},
    "frozen": {k: v for k, v in POLICY["frozen"].items() if k.startswith("b3mc.")},
}
RESOURCE_RECORD = {
    "record_abi": "bimamba-b3mc-host-resource-limits-v1",
    "approval_sha256": POLICY["approval_sha256"],
    "values": {k: v for k, v in VALUES.items() if k.startswith("limits.")},
    "memory_scope": POLICY["clarifications"]["memory_limit_scope"],
    "primary_output_channels": 4,
    "latent_channels": {"z": 128, "y": 192},
}
ABI_SHA256 = canonical_sha256(RANS_ABI)
SCHEMA_SHA256 = canonical_sha256(SCHEMA)
LIMITS_SHA256 = canonical_sha256(RESOURCE_RECORD)
POLICY_SHA256 = canonical_sha256(POLICY)


def cap(name: str) -> int:
    value = LIMITS["maximum_" + name]
    if type(value) is not int:
        raise TypeError(f"scalar limit required: {name}")
    return value


def reference() -> dict[str, Any]:
    return dict(json.loads((ROOT / "reference.json").read_bytes()))


def policy_members() -> dict[str, bytes]:
    return {
        "codec/rans_abi.json": canonical_json_bytes(RANS_ABI),
        "codec/b3mc_schema.json": canonical_json_bytes(SCHEMA),
        "codec/resource_limits.json": canonical_json_bytes(RESOURCE_RECORD),
    }
