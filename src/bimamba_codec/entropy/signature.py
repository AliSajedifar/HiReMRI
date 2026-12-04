"""Portable entropy implementation identity with fail-closed eligibility.

This module describes model-side entropy semantics only. It intentionally does
not capture learned state, generated tables, checkpoints, framework builds,
hardware, or codec implementations.
"""

from __future__ import annotations

import math
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from enum import StrEnum
from types import MappingProxyType
from typing import Final, cast

from bimamba_codec.utils.hashing import canonical_sha256, is_sha256

from .compressai_backend import (
    C_Y,
    C_Z,
    FACTORIZED_FAMILY,
    FACTORIZED_WRAPPER_ABI,
    GAUSSIAN_FAMILY,
    GAUSSIAN_WRAPPER_ABI,
)
from .contracts import ENTROPY_CONTRACT_ABI, ENTROPY_STATE_SCHEMA_ABI
from .rng import (
    ENTROPY_NOISE_STREAM_ABI,
    ENTROPY_RNG_ADAPTER_ABI,
    Y_ENTROPY_NOISE,
    Z_ENTROPY_NOISE,
)

ENTROPY_IMPLEMENTATION_SIGNATURE_ABI: Final = "bimamba-entropy-implementation-signature-v1"

_TOP_LEVEL_KEYS = frozenset(
    {
        "abi",
        "eligibility",
        "backend",
        "contracts",
        "rng",
        "raw_scale_mapping_abi",
        "model_side_numerical_policy",
        "approval",
    }
)
_FORBIDDEN_KEY_FRAGMENTS = frozenset(
    {
        "weight",
        "parameter_value",
        "buffer_value",
        "learned_state",
        "source_state",
        "derived_state",
        "checkpoint",
        "cdf",
        "quantized_cdf",
        "table_content",
        "framework",
        "pytorch",
        "python_build",
        "cuda",
        "hardware",
        "device",
        "hostname",
        "compiler",
        "wheel",
        "native_build",
        "codec",
        "coder",
        "rans",
        "b3mc",
        "bitstream",
    }
)


class EntropySignatureError(ValueError):
    """Raised when portable entropy identity is incomplete or contaminated."""


class EntropyImplementationEligibility(StrEnum):
    """Explicit issuance class; test records cannot satisfy production gates."""

    DRAFT_TEST_ONLY = "draft_test_only"
    PRODUCTION_ELIGIBLE = "production_eligible"


@dataclass(frozen=True, slots=True)
class EntropyImplementationSignature:
    """Canonical portable entropy identity and its eligibility classification."""

    abi: str
    eligibility: EntropyImplementationEligibility
    payload: Mapping[str, object]
    signature_sha256: str

    def validate(self) -> None:
        """Validate exact shape, exclusions, eligibility, and canonical hash."""

        if self.abi != ENTROPY_IMPLEMENTATION_SIGNATURE_ABI:
            raise EntropySignatureError("entropy implementation signature ABI mismatch")
        if not isinstance(self.eligibility, EntropyImplementationEligibility):
            raise EntropySignatureError("entropy implementation eligibility has wrong type")
        _validate_payload_shape(self.payload)
        if self.payload["abi"] != self.abi:
            raise EntropySignatureError("entropy implementation payload ABI mismatch")
        if self.payload["eligibility"] != self.eligibility.value:
            raise EntropySignatureError("entropy implementation eligibility mismatch")
        validate_entropy_signature_exclusions(self.payload)
        if not is_sha256(self.signature_sha256):
            raise EntropySignatureError(
                "entropy implementation signature must be a lowercase SHA-256"
            )
        if canonical_sha256(self.payload) != self.signature_sha256:
            raise EntropySignatureError("entropy implementation signature hash mismatch")
        _validate_approval(self.payload, self.eligibility)

    def require_production_eligible(self) -> None:
        """Reject draft/test-only records at a production or signed boundary."""

        self.validate()
        if self.eligibility is not EntropyImplementationEligibility.PRODUCTION_ELIGIBLE:
            raise EntropySignatureError(
                "entropy implementation identity is not production eligible"
            )

    def as_record(self) -> dict[str, object]:
        """Return a detached JSON-compatible record for evidence or fixtures."""

        return {
            "signature_sha256": self.signature_sha256,
            "payload": _thaw(self.payload),
        }


def build_entropy_implementation_signature(
    *,
    eligibility: EntropyImplementationEligibility,
    backend_package: str,
    backend_semantic_version: str,
    z_backend_class: str,
    y_backend_class: str,
    raw_scale_mapping_abi: str,
    model_side_numerical_policy: Mapping[str, object],
    numerical_policy_approval_sha256: str | None = None,
    known_answer_evidence_sha256: Sequence[str] = (),
) -> EntropyImplementationSignature:
    """Build identity from an explicit policy without selecting or defaulting it."""

    if not isinstance(eligibility, EntropyImplementationEligibility):
        raise TypeError("entropy implementation eligibility must be explicit")
    for value, label in (
        (backend_package, "backend package"),
        (backend_semantic_version, "backend semantic version"),
        (z_backend_class, "z backend class"),
        (y_backend_class, "y backend class"),
        (raw_scale_mapping_abi, "raw scale mapping ABI"),
    ):
        if not isinstance(value, str) or not value.strip():
            raise EntropySignatureError(f"{label} must be a nonempty string")
    if not isinstance(model_side_numerical_policy, Mapping):
        raise TypeError("model-side numerical policy must be a mapping")
    if not model_side_numerical_policy:
        raise EntropySignatureError("model-side numerical policy cannot be empty")
    evidence = tuple(known_answer_evidence_sha256)
    body: dict[str, object] = {
        "abi": ENTROPY_IMPLEMENTATION_SIGNATURE_ABI,
        "eligibility": eligibility.value,
        "backend": {
            "package": backend_package,
            "semantic_version": backend_semantic_version,
            "z_class": z_backend_class,
            "y_class": y_backend_class,
        },
        "contracts": {
            "entropy_contract_abi": ENTROPY_CONTRACT_ABI,
            "state_schema_abi": ENTROPY_STATE_SCHEMA_ABI,
            "z": {
                "channels": C_Z,
                "family": FACTORIZED_FAMILY,
                "wrapper_abi": FACTORIZED_WRAPPER_ABI,
            },
            "y": {
                "channels": C_Y,
                "family": GAUSSIAN_FAMILY,
                "wrapper_abi": GAUSSIAN_WRAPPER_ABI,
            },
        },
        "rng": {
            "adapter_abi": ENTROPY_RNG_ADAPTER_ABI,
            "stream_abi": ENTROPY_NOISE_STREAM_ABI,
            "streams": [
                {"name": Z_ENTROPY_NOISE, "ordinal": 0},
                {"name": Y_ENTROPY_NOISE, "ordinal": 1},
            ],
        },
        "raw_scale_mapping_abi": raw_scale_mapping_abi,
        "model_side_numerical_policy": _thaw(model_side_numerical_policy),
        "approval": {
            "numerical_policy_approval_sha256": numerical_policy_approval_sha256,
            "known_answer_evidence_sha256": list(evidence),
        },
    }
    validate_entropy_signature_exclusions(body)
    frozen = cast(Mapping[str, object], _freeze(body))
    identity = EntropyImplementationSignature(
        abi=ENTROPY_IMPLEMENTATION_SIGNATURE_ABI,
        eligibility=eligibility,
        payload=frozen,
        signature_sha256=canonical_sha256(frozen),
    )
    identity.validate()
    return identity


def load_entropy_implementation_signature(
    record: Mapping[str, object],
) -> EntropyImplementationSignature:
    """Parse one strict JSON-compatible record without relaxing unknown fields."""

    _require_exact_keys(record, {"signature_sha256", "payload"}, "entropy record")
    payload = record["payload"]
    if not isinstance(payload, Mapping):
        raise EntropySignatureError("entropy implementation payload must be a mapping")
    eligibility_value = payload.get("eligibility")
    if not isinstance(eligibility_value, str):
        raise EntropySignatureError("unknown entropy implementation eligibility")
    try:
        eligibility = EntropyImplementationEligibility(eligibility_value)
    except (TypeError, ValueError) as error:
        raise EntropySignatureError("unknown entropy implementation eligibility") from error
    identity = EntropyImplementationSignature(
        abi=cast(str, payload.get("abi")),
        eligibility=eligibility,
        payload=cast(Mapping[str, object], _freeze(payload)),
        signature_sha256=cast(str, record["signature_sha256"]),
    )
    identity.validate()
    return identity


def validate_entropy_implementation_eligibility(
    identity: EntropyImplementationSignature,
    *,
    require_production: bool,
) -> None:
    """Validate one identity and optionally require production eligibility."""

    if not isinstance(identity, EntropyImplementationSignature):
        raise TypeError("entropy implementation identity has the wrong type")
    if require_production:
        identity.require_production_eligible()
    else:
        identity.validate()


def validate_entropy_signature_exclusions(payload: Mapping[str, object]) -> None:
    """Reject prohibited identity domains anywhere in a portable payload."""

    def visit(value: object, pointer: str) -> None:
        if isinstance(value, Mapping):
            for key, item in value.items():
                if not isinstance(key, str):
                    raise EntropySignatureError(
                        f"entropy identity mapping key at {pointer} must be a string"
                    )
                normalized = key.casefold().replace("-", "_")
                fragment = next(
                    (term for term in _FORBIDDEN_KEY_FRAGMENTS if term in normalized),
                    None,
                )
                if fragment is not None:
                    raise EntropySignatureError(
                        f"entropy identity contains forbidden field {pointer}/{key}"
                    )
                visit(item, f"{pointer}/{key}")
            return
        if isinstance(value, Sequence) and not isinstance(value, str | bytes | bytearray):
            for index, item in enumerate(value):
                visit(item, f"{pointer}/{index}")
            return
        if value is None or isinstance(value, bool | int | str):
            return
        if isinstance(value, float) and math.isfinite(value):
            return
        raise EntropySignatureError(
            f"entropy identity contains nonportable value at {pointer}: {type(value).__name__}"
        )

    visit(payload, "")


def _validate_payload_shape(payload: Mapping[str, object]) -> None:
    _require_exact_keys(payload, _TOP_LEVEL_KEYS, "entropy payload")
    if payload["abi"] != ENTROPY_IMPLEMENTATION_SIGNATURE_ABI:
        raise EntropySignatureError("entropy payload ABI mismatch")

    backend = _mapping(payload["backend"], "backend")
    _require_exact_keys(
        backend,
        {"package", "semantic_version", "z_class", "y_class"},
        "backend",
    )
    for key in ("package", "semantic_version", "z_class", "y_class"):
        if not isinstance(backend[key], str) or not cast(str, backend[key]).strip():
            raise EntropySignatureError(f"entropy backend {key} must be nonempty")

    contracts = _mapping(payload["contracts"], "contracts")
    _require_exact_keys(
        contracts,
        {"entropy_contract_abi", "state_schema_abi", "z", "y"},
        "contracts",
    )
    if contracts["entropy_contract_abi"] != ENTROPY_CONTRACT_ABI:
        raise EntropySignatureError("entropy contract ABI mismatch")
    if contracts["state_schema_abi"] != ENTROPY_STATE_SCHEMA_ABI:
        raise EntropySignatureError("entropy state schema ABI mismatch")
    _validate_family_contract(
        _mapping(contracts["z"], "contracts/z"),
        channels=C_Z,
        family=FACTORIZED_FAMILY,
        wrapper_abi=FACTORIZED_WRAPPER_ABI,
        label="z",
    )
    _validate_family_contract(
        _mapping(contracts["y"], "contracts/y"),
        channels=C_Y,
        family=GAUSSIAN_FAMILY,
        wrapper_abi=GAUSSIAN_WRAPPER_ABI,
        label="y",
    )

    rng = _mapping(payload["rng"], "rng")
    _require_exact_keys(rng, {"adapter_abi", "stream_abi", "streams"}, "rng")
    if rng["adapter_abi"] != ENTROPY_RNG_ADAPTER_ABI:
        raise EntropySignatureError("entropy RNG adapter ABI mismatch")
    if rng["stream_abi"] != ENTROPY_NOISE_STREAM_ABI:
        raise EntropySignatureError("entropy RNG stream ABI mismatch")
    if _thaw(rng["streams"]) != [
        {"name": Z_ENTROPY_NOISE, "ordinal": 0},
        {"name": Y_ENTROPY_NOISE, "ordinal": 1},
    ]:
        raise EntropySignatureError("entropy RNG stream names or ordinals mismatch")

    raw_scale_mapping = payload["raw_scale_mapping_abi"]
    if not isinstance(raw_scale_mapping, str) or not raw_scale_mapping.strip():
        raise EntropySignatureError("raw scale mapping ABI must be nonempty")
    policy = payload["model_side_numerical_policy"]
    if not isinstance(policy, Mapping) or not policy:
        raise EntropySignatureError("model-side numerical policy must be a nonempty mapping")
    approval = _mapping(payload["approval"], "approval")
    _require_exact_keys(
        approval,
        {"numerical_policy_approval_sha256", "known_answer_evidence_sha256"},
        "approval",
    )


def _validate_family_contract(
    value: Mapping[str, object],
    *,
    channels: int,
    family: str,
    wrapper_abi: str,
    label: str,
) -> None:
    _require_exact_keys(value, {"channels", "family", "wrapper_abi"}, f"contracts/{label}")
    expected = {"channels": channels, "family": family, "wrapper_abi": wrapper_abi}
    if dict(value) != expected:
        raise EntropySignatureError(f"entropy {label} contract mismatch")


def _validate_approval(
    payload: Mapping[str, object],
    eligibility: EntropyImplementationEligibility,
) -> None:
    approval = _mapping(payload["approval"], "approval")
    policy_approval = approval["numerical_policy_approval_sha256"]
    evidence = approval["known_answer_evidence_sha256"]
    if not isinstance(evidence, Sequence) or isinstance(evidence, str | bytes | bytearray):
        raise EntropySignatureError("known-answer evidence must be an ordered sequence")
    if eligibility is EntropyImplementationEligibility.DRAFT_TEST_ONLY:
        if policy_approval is not None or len(evidence) != 0:
            raise EntropySignatureError(
                "draft/test-only entropy identity cannot carry approval evidence"
            )
        return
    if not is_sha256(policy_approval):
        raise EntropySignatureError(
            "production-eligible entropy identity requires policy approval SHA-256"
        )
    if not evidence or any(not is_sha256(item) for item in evidence):
        raise EntropySignatureError(
            "production-eligible entropy identity requires known-answer evidence"
        )
    if len(set(cast(Sequence[str], evidence))) != len(evidence):
        raise EntropySignatureError("known-answer evidence hashes must be unique")


def _mapping(value: object, label: str) -> Mapping[str, object]:
    if not isinstance(value, Mapping):
        raise EntropySignatureError(f"entropy {label} must be a mapping")
    return cast(Mapping[str, object], value)


def _require_exact_keys(
    value: Mapping[str, object], expected: set[str] | frozenset[str], label: str
) -> None:
    actual = set(value)
    if actual != set(expected):
        missing = sorted(set(expected) - actual)
        unknown = sorted(actual - set(expected))
        raise EntropySignatureError(
            f"{label} keys mismatch; missing={missing!r}, unknown={unknown!r}"
        )


def _freeze(value: object) -> object:
    if isinstance(value, Mapping):
        return MappingProxyType({str(key): _freeze(item) for key, item in value.items()})
    if isinstance(value, Sequence) and not isinstance(value, str | bytes | bytearray):
        return tuple(_freeze(item) for item in value)
    return value


def _thaw(value: object) -> object:
    if isinstance(value, Mapping):
        return {str(key): _thaw(item) for key, item in value.items()}
    if isinstance(value, Sequence) and not isinstance(value, str | bytes | bytearray):
        return [_thaw(item) for item in value]
    return value


__all__ = [
    "ENTROPY_IMPLEMENTATION_SIGNATURE_ABI",
    "EntropyImplementationEligibility",
    "EntropyImplementationSignature",
    "EntropySignatureError",
    "build_entropy_implementation_signature",
    "load_entropy_implementation_signature",
    "validate_entropy_implementation_eligibility",
    "validate_entropy_signature_exclusions",
]
