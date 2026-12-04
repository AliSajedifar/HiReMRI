"""Canonical dataset hashing and verified atomic file promotion."""

from __future__ import annotations

import dataclasses
import hashlib
import json
import math
import os
import tempfile
import unicodedata
from collections.abc import Iterable, Mapping, Sequence
from enum import Enum
from pathlib import Path

from .types import DataFoundationError, JSONValue


def _primitive(value: object) -> JSONValue:
    if dataclasses.is_dataclass(value) and not isinstance(value, type):
        return _primitive(dataclasses.asdict(value))
    if isinstance(value, Enum):
        return _primitive(value.value)
    if value is None or isinstance(value, bool):
        return value
    if isinstance(value, int):
        return value
    if isinstance(value, float):
        if not math.isfinite(value):
            raise DataFoundationError("canonical data contains NaN or infinity")
        # DATA-03 v3 freezes PRESERVE_SIGNED_ZERO.  Python's JSON encoder
        # emits ``-0.0`` deterministically, so returning the original value
        # keeps the decimal form consistent with companion IEEE-754 evidence.
        return value
    if isinstance(value, str):
        return unicodedata.normalize("NFC", value)
    if isinstance(value, Mapping):
        result: dict[str, JSONValue] = {}
        for key, item in value.items():
            if not isinstance(key, str):
                raise DataFoundationError("canonical mappings require string keys")
            result[unicodedata.normalize("NFC", key)] = _primitive(item)
        return result
    if isinstance(value, Sequence) and not isinstance(value, (str, bytes, bytearray)):
        return [_primitive(item) for item in value]
    raise DataFoundationError(f"unsupported canonical type: {type(value).__name__}")


def canonical_json_bytes(value: object) -> bytes:
    """Serialize supported immutable records as compact canonical UTF-8 JSON."""

    return json.dumps(
        _primitive(value),
        allow_nan=False,
        ensure_ascii=False,
        separators=(",", ":"),
        sort_keys=True,
    ).encode("utf-8")


def canonical_jsonl_bytes(rows: Iterable[object]) -> bytes:
    """Serialize caller-ordered rows as newline-terminated canonical JSONL."""

    encoded = [canonical_json_bytes(row) for row in rows]
    return b"".join(row + b"\n" for row in encoded)


def sha256_bytes(payload: bytes | memoryview) -> str:
    return hashlib.sha256(payload).hexdigest()


def canonical_sha256(value: object) -> str:
    return sha256_bytes(canonical_json_bytes(value))


def sha256_file(path: Path, chunk_bytes: int = 1024 * 1024) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        while chunk := handle.read(chunk_bytes):
            digest.update(chunk)
    return digest.hexdigest()


def atomic_write_bytes(path: Path, payload: bytes) -> str:
    """Write once via a verified sibling temporary file and atomic promotion."""

    if path.exists():
        raise DataFoundationError(f"immutable output already exists: {path}")
    path.parent.mkdir(parents=True, exist_ok=True)
    descriptor, temporary_name = tempfile.mkstemp(prefix=f".{path.name}.", dir=path.parent)
    temporary = Path(temporary_name)
    expected = sha256_bytes(payload)
    try:
        with os.fdopen(descriptor, "wb") as handle:
            handle.write(payload)
            handle.flush()
            os.fsync(handle.fileno())
        if sha256_file(temporary) != expected:
            raise DataFoundationError("temporary artifact hash mismatch")
        os.replace(temporary, path)
    finally:
        if temporary.exists():
            temporary.unlink()
    return expected


def write_canonical_json(path: Path, value: object) -> str:
    return atomic_write_bytes(path, canonical_json_bytes(value))


def write_canonical_jsonl(path: Path, rows: Iterable[object]) -> str:
    return atomic_write_bytes(path, canonical_jsonl_bytes(rows))
