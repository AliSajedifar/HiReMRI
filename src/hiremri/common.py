"""Constants and exact identities shared by producer and receiver."""

from __future__ import annotations

import hashlib
import json

import numpy as np

ROLES = ("t1n", "t1c", "t2w", "t2f")
FACTORS = (1.25, 1.125, 1.0, 0.8)
OFFSET_POLICIES = ("historical", "complete-size")
XYZ = (240, 240, 155)
DHW = XYZ[::-1]
PAD = ((2, 3), (8, 8), (8, 8))
PADDED = (160, 256, 256)
GRID4 = (40, 64, 64)
GRID2 = (80, 128, 128)
SCALARS = 4 * int(np.prod(XYZ))
NATIVE = ("z.rans", "z.tail", "y.rans", "y.tail")
NATIVE_SHAPES = {"y": [1, 192, 10, 16, 16], "z": [1, 128, 5, 8, 8]}
GEOMETRY = {
    "shape_dhw": list(PADDED),
    "original_shape_dhw": list(DHW),
    "padding": [list(ab) for ab in PAD],
    "parent_layout": "ONE_WHOLE_PADDED_VOLUME",
    "blend": "NONE",
}


class PC96Error(ValueError):
    """A diagnostic safe to show without file names, identifiers or input values."""


def need(ok, message):
    if not ok:
        raise PC96Error(message)


def file_identity(info):
    """Compare a path stat and an open file stat across aliases and hard links."""
    return info.st_dev, info.st_ino


def sha(raw):
    return hashlib.sha256(raw).hexdigest()


def pin(raw):
    return {"bytes": len(raw), "sha256": sha(raw)}


def digest(array):
    return sha(np.ascontiguousarray(array).view(np.uint8))


def canonical(obj):
    return json.dumps(
        obj, sort_keys=True, separators=(",", ":"), allow_nan=False
    ).encode()


def crop(x):
    return np.ascontiguousarray(x[:, 2:157, 8:248, 8:248])


def pad(x):
    return np.pad(x, ((0, 0), *PAD))


def supported(image, mask):
    result = np.ascontiguousarray(image, dtype="<f4")
    result[:, ~mask] = 0.0
    need(np.isfinite(result).all(), "Nonfinite reconstruction")
    return result
