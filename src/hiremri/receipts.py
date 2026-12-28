"""Local evidence for scoring. No model, native kernel or stream parser required."""

import hashlib
import json
import os
import stat
from pathlib import Path

import numpy as np

from .common import (
    FACTORS,
    OFFSET_POLICIES,
    ROLES,
    PC96Error,
    canonical,
    digest,
    file_identity,
    need,
    sha,
)

SCHEMA = "hiremri.pc96.result.v1"


def voxel_hashes(arrays):
    """Hash each effective XYZ volume in C order, separately from CDHW traces."""
    return {
        role: digest(np.ascontiguousarray(array, dtype="<f4"))
        for role, array in zip(ROLES, arrays, strict=True)
    }


def receipt(report, spatial, voxels, *, source_voxels=None):
    """Extend the unpacked file report without copying paths or NIfTI text."""
    result = {
        **report,
        "schema": SCHEMA,
        "producer": "receiver" if source_voxels is None else "encoder",
        "spatial_sha256": sha(canonical(spatial)),
        "voxels": voxels,
    }
    if source_voxels is not None:
        result["source_voxels"] = source_voxels
    return result


def read_json(path, label):
    duplicate = None

    def unique(pairs):
        nonlocal duplicate
        obj = dict(pairs)
        if len(obj) != len(pairs) and duplicate is None:
            # Defer the error until we can locate the row without printing a key.
            duplicate = obj
        return obj

    def invalid_number(_):
        raise PC96Error(f"Nonfinite JSON number in {label}")

    try:
        path = Path(path)
        need(path.is_file(), f"Expected a regular file for {label}")
        result = json.loads(
            path.read_bytes(), object_pairs_hook=unique, parse_constant=invalid_number
        )
    except PC96Error:
        raise
    except (OSError, TypeError, ValueError, RecursionError) as error:
        raise PC96Error(f"Cannot read {label} as JSON") from error
    if duplicate is not None:
        if type(result) is dict and type(result.get("examinations")) is list:
            for index, entry in enumerate(result["examinations"], 1):
                if entry is duplicate:
                    raise PC96Error(f"Examination {index}: duplicate JSON key")
        raise PC96Error(f"Duplicate JSON key in {label}")
    return result


def stream_identity(path):
    """Identify, count and hash one open file, including any allocation prefix."""
    checksum = hashlib.sha256()
    size = 0
    try:
        need(path.is_file(), "Expected a regular stream file")
        with path.open("rb") as stream:
            info = os.fstat(stream.fileno())
            need(stat.S_ISREG(info.st_mode), "Expected a regular stream file")
            while block := stream.read(1024 * 1024):
                checksum.update(block)
                size += len(block)
    except OSError as error:
        raise PC96Error("Cannot read the complete stream") from error
    need(size > 0, "A nonempty stream is required for rate")
    return size, checksum.hexdigest(), file_identity(info)


def _check_voxels(actual, expected, label):
    need(
        type(actual) is dict and set(actual) == set(ROLES),
        f"Expected exactly t1n, t1c, t2w and t2f in {label}",
    )
    for role in ROLES:
        need(
            type(actual[role]) is str and actual[role] == expected[role],
            f"{label} differs for {role}",
        )


def _selection(encoder, receiver):
    """Only the producer can declare its policy. Both parties see the chosen offsets."""
    policy = encoder.get("offset_policy")
    if "offset_policy" in encoder:
        need(
            type(policy) is str and policy in OFFSET_POLICIES,
            "Invalid offset_policy in the encoder record",
        )
    choice = encoder.get("offset_choice")
    if "offset_choice" in encoder:
        need(
            type(choice) is str and choice in ("zero", "adjusted"),
            "Invalid offset_choice in the encoder record",
        )

    offsets = None
    for label, record in (
        ("encoder record", encoder),
        ("encoder trace", encoder.get("trace")),
        ("receiver record", receiver),
    ):
        if type(record) is not dict or "offsets" not in record:
            continue
        values = record["offsets"]
        need(
            type(values) is list
            and len(values) == 32
            and all(type(d) is int and -112 <= d <= 112 for d in values),
            f"Expected 32 integer offsets from -112 to 112 in the {label}",
        )
        need(offsets is None or offsets == values, f"Offsets differ in the {label}")
        offsets = values
    if offsets is not None and choice is not None:
        need(
            choice == ("adjusted" if any(offsets) else "zero"),
            "Encoder offset_choice disagrees with the recorded offsets",
        )
    return policy, choice


def match(encoder, receiver, *, size, checksum, spatial, source, restored):
    """Return the common factor and optional producer declarations after matching."""
    geometry = sha(canonical(spatial))
    factors = []
    records = []
    for producer, value in (("encoder", encoder), ("receiver", receiver)):
        label = f"{producer} record"
        record = value if type(value) is dict else read_json(value, label)
        need(type(record) is dict, f"Expected a JSON object for the {label}")
        need(
            type(record.get("schema")) is str and record["schema"] == SCHEMA,
            f"Missing or unsupported {label} schema",
        )
        need(
            type(record.get("producer")) is str and record["producer"] == producer,
            f"Wrong producer for the {label}",
        )
        factor = record.get("factor")
        need(
            type(factor) in (float, int) and factor in FACTORS,
            f"Missing or unsupported factor in the {label}",
        )
        factors.append(factor)
        need(
            type(record.get("complete_bytes")) is int
            and record["complete_bytes"] == size
            and type(record.get("sha256")) is str
            and record["sha256"] == checksum,
            f"Stream length or SHA-256 differs from the {label}",
        )
        need(
            type(record.get("spatial_sha256")) is str
            and record["spatial_sha256"] == geometry,
            f"Spatial geometry differs from the {label}",
        )
        if producer == "encoder":
            _check_voxels(record.get("source_voxels"), source, "Encoder source")
        else:
            need("source_voxels" not in record, "Unexpected source in receiver record")
        _check_voxels(record.get("voxels"), restored, f"{producer} reconstruction")
        records.append(record)
    need(factors[0] == factors[1], "Encoder and receiver factors differ")
    return factors[0], *_selection(*records)
