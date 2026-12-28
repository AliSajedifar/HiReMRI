"""Quarter-grid frame layouts and spatial dependencies shared at both ends."""

import hashlib
import struct

import numpy as np

from .common import GRID4, need

HEADER = struct.Struct("<BiII32s")
GROUP = struct.Struct("<HIII")
CHECKER = struct.Struct("<BiII4I32s")
LEGACY = struct.Struct("<BBiII32s")
CHANNEL = struct.Struct("<BBII32s")
EMPTY = 65535
PREVIOUS = (
    (-2, 0, 0),
    (0, -2, 0),
    (0, 0, -2),
    (-1, -1, 0),
    (-1, 1, 0),
    (-1, 0, -1),
    (-1, 0, 1),
    (0, -1, -1),
    (0, -1, 1),
)
ANCHORS = ((-1, 0, 0), (1, 0, 0), (0, -1, 0), (0, 1, 0), (0, 0, -1), (0, 0, 1))


def checksum(dense, required):
    return hashlib.sha256(dense[required].tobytes()).digest()


def phase_sites(required):
    need(
        required.shape == GRID4 and required.dtype == np.bool_, "Invalid SIDE4 support"
    )
    coords = np.argwhere(required)
    odd = (coords.sum(axis=1) & 1).astype(bool)
    return coords[~odd], coords[odd]


def spatial(dense, required, center, sites, stencil):
    """Lower median, then lower median absolute deviation. Respect finite borders."""
    sentinel = np.iinfo(np.int64).max
    stack = np.full((len(sites), len(stencil)), sentinel, np.int64)
    for k, off in enumerate(stencil):
        near = sites + np.asarray(off)
        ids = np.flatnonzero(
            ((near >= 0) & (near < np.asarray(required.shape))).all(axis=1)
        )
        ids = ids[required[tuple(near[ids].T)]]
        stack[ids, k] = dense[tuple(near[ids].T)]
    valid = stack != sentinel
    count = valid.sum(axis=1)
    at = np.arange(len(sites)), np.maximum(count - 1, 0) // 2
    prediction = np.sort(stack, axis=1)[at]
    prediction[count == 0] = center
    dev = np.full_like(stack, sentinel)
    dev[valid] = np.abs(
        stack[valid] - np.broadcast_to(prediction[:, None], stack.shape)[valid]
    )
    activity = np.sort(dev, axis=1)[at]
    activity[count == 0] = 0
    buckets = np.fromiter(
        (min(3, (int(x) + 1).bit_length() - 1) for x in activity),
        np.uint8,
        count=len(sites),
    )
    return prediction, buckets


def mark(history, sites, residual):
    """A channel casts a high vote only above its own phase's lower median."""
    if len(residual):
        absolute = np.abs(residual.astype(np.int64))
        threshold = np.sort(absolute)[(len(absolute) - 1) // 2]
        history[tuple(sites.T)] += (absolute > threshold).astype(np.uint16)
