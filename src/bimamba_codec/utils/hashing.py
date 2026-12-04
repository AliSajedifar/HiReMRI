"""Canonical engineering serialization and SHA-256 helpers."""

from __future__ import annotations

import dataclasses
import hashlib
import json
import math
import unicodedata
from collections.abc import Mapping, Sequence
from enum import Enum
from pathlib import Path
from typing import TypeAlias, cast

CanonicalJSON: TypeAlias = (
    None
    | bool
    | int
    | float
    | str
    | list["CanonicalJSON"]
    | dict[str, "CanonicalJSON"]
)


class EngineeringHashError(ValueError):
    """Raised when engineering evidence cannot be serialized canonically."""


def _primitive(value: object) -> CanonicalJSON:
    if dataclasses.is_dataclass(value) and not isinstance(value, type):
        fields = dataclasses.fields(value)
        return _primitive({field.name: getattr(value, field.name) for field in fields})
    if isinstance(value, Enum):
        return _primitive(value.value)
    if value is None or isinstance(value, bool):
        return value
    if isinstance(value, int):
        return value
    if isinstance(value, float):
        if not math.isfinite(value):
            raise EngineeringHashError("canonical engineering evidence contains NaN or infinity")
        return 0.0 if value == 0.0 else value
    if isinstance(value, str):
        return unicodedata.normalize("NFC", value)
    if isinstance(value, Mapping):
        normalized: dict[str, CanonicalJSON] = {}
        for key, item in value.items():
            if not isinstance(key, str):
                raise EngineeringHashError("canonical mappings require string keys")
            normalized_key = unicodedata.normalize("NFC", key)
            if normalized_key in normalized:
                raise EngineeringHashError("mapping keys collide after Unicode normalization")
            normalized[normalized_key] = _primitive(item)
        return normalized
    if isinstance(value, Sequence) and not isinstance(value, str | bytes | bytearray):
        return [_primitive(item) for item in value]
    raise EngineeringHashError(f"unsupported canonical type: {type(value).__name__}")


def canonical_json_bytes(value: object) -> bytes:
    """Return compact, sorted, NFC-normalized UTF-8 JSON bytes."""

    return json.dumps(
        _primitive(value),
        allow_nan=False,
        ensure_ascii=False,
        separators=(",", ":"),
        sort_keys=True,
    ).encode("utf-8")


def sha256_bytes(payload: bytes) -> str:
    """Return lowercase SHA-256 for bytes."""

    return hashlib.sha256(payload).hexdigest()


def canonical_sha256(value: object) -> str:
    """Return lowercase SHA-256 for canonical engineering JSON."""

    return sha256_bytes(canonical_json_bytes(value))


def sha256_file(path: Path, chunk_bytes: int = 1024 * 1024) -> str:
    """Hash a regular file without loading it wholly into memory."""

    if chunk_bytes <= 0:
        raise EngineeringHashError("chunk_bytes must be positive")
    if path.is_symlink() or not path.is_file():
        raise EngineeringHashError(f"hash target must be a regular non-symlink file: {path}")
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        while chunk := handle.read(chunk_bytes):
            digest.update(chunk)
    return digest.hexdigest()


def is_sha256(value: object) -> bool:
    """Return whether *value* is a canonical lowercase SHA-256."""

    return (
        isinstance(value, str)
        and len(value) == 64
        and all(character in "0123456789abcdef" for character in value)
    )


def require_sha256(value: object, label: str) -> str:
    """Return a validated lowercase SHA-256 or fail closed."""

    if not is_sha256(value):
        raise EngineeringHashError(f"{label} must be a resolved lowercase SHA-256")
    return cast(str, value)
