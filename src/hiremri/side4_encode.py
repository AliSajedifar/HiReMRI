"""Select exact first-residual representations using serialized byte counts."""

import hashlib
import lzma
import math
import zlib

import numpy as np

from .common import GRID4, need
from .side4 import (
    ANCHORS,
    PREVIOUS,
    CHANNEL,
    CHECKER,
    EMPTY,
    GROUP,
    HEADER,
    LEGACY,
    checksum,
    mark,
    phase_sites,
    spatial,
)
from .planes import mapped, pack_planes


def _signed(values, mode):
    lo, hi = int(values.min()), int(values.max())
    width = next(
        w for w in (1, 2, 4) if -(2 ** (8 * w - 1)) <= lo and hi < 2 ** (8 * w - 1)
    )
    planes = (
        values.astype("<i" + str(width))
        .view(np.uint8)
        .reshape(-1, width)
        .T.copy()
        .tobytes()
    )
    data = zlib.compress(planes, 6)
    return (
        CHANNEL.pack(
            mode, width, values.size, len(data), hashlib.sha256(planes).digest()
        )
        + data
    )


def _legacy(dense, required, digest):
    values = dense[required]
    original = min((_signed(values, 0), _signed(dense.ravel(), 1)), key=len)
    u, median, bits = mapped(values)
    packed = pack_planes(u, bits, True)
    bodies = (
        original,
        zlib.compress(pack_planes(u, bits, False), 6),
        zlib.compress(packed, 6),
        lzma.compress(packed, format=lzma.FORMAT_XZ, check=lzma.CHECK_CRC32, preset=6),
    )
    mode = min(range(4), key=lambda k: len(bodies[k]))
    center = median if mode else 0
    return center, LEGACY.pack(
        mode, bits if mode else 0, center, len(values), len(bodies[mode]), digest
    ) + bodies[mode]


def _group(values, book):
    if not len(values):
        return GROUP.pack(EMPTY, 0, 0, 0), b""
    need(
        values.min() >= -(1 << 31) and values.max() < 1 << 31, "SIDE4 residual overflow"
    )
    slots = np.where((values >= -127) & (values <= 127), values + 127, 255)
    counts = np.bincount(slots, minlength=256)
    used = np.flatnonzero(counts)
    scores = [
        math.fsum(int(counts[j]) * math.log2(65536 / int(row[j])) for j in used)
        + 32 * int(counts[255])
        for row in book.frequencies
    ]
    index = min(range(484), key=lambda i: (scores[i], i))
    payload, tails = book.row(index).encode(values, np.zeros(len(values), np.int32))
    return GROUP.pack(index, len(values), len(payload), len(tails)), payload + tails


def _channel(dense, required, sites, book, c, history):
    digest = checksum(dense, required)
    center, original = _legacy(dense, required, digest)
    even, odd = sites
    n = len(even) + len(odd)
    a = dense[tuple(even.T)].astype(np.int64) - center
    pred, bucket = spatial(dense, required, center, odd, ANCHORS)
    b = dense[tuple(odd.T)].astype(np.int64) - pred
    x, xt = book.original.encode(a, np.full(len(a), 2 * c))
    y, yt = book.original.encode(b, np.full(len(b), 2 * c + 1))
    checker = (
        CHECKER.pack(1, center, n, len(a), len(x), len(xt), len(y), len(yt), digest)
        + x
        + xt
        + y
        + yt
    )

    def frame(mode, items, split=b""):
        return (
            HEADER.pack(mode, center, n, len(even), digest)
            + split
            + b"".join(v[0] for v in items)
            + b"".join(v[1] for v in items)
        )

    def encode_buckets(v, labels):
        return [_group(v[labels == k], book) for k in range(4)]

    first = _group(a, book)
    old_odd = encode_buckets(b, bucket)
    best = min(
        (
            b"\0" + original,
            checker,
            frame(2, [first, _group(b, book)]),
            frame(3, [first, *old_odd]),
        ),
        key=len,
    )
    if best[0] != 3:
        return best, None
    # Mode 4 only replaces the anchors. Mode 5 keeps those bytes intact.
    phases = []
    for coords, stencil in zip(sites, (PREVIOUS, ANCHORS + PREVIOUS), strict=True):
        pred, labels = spatial(dense, required, center, coords, stencil)
        residual = dense[tuple(coords.T)].astype(np.int64) - pred
        phases.append((coords, residual, labels))
    anchors = encode_buckets(*phases[0][1:])
    candidate = frame(4, anchors + old_odd)
    if len(candidate) >= len(best):
        return best, None
    best = candidate
    groups = anchors + encode_buckets(*phases[1][1:])
    candidate = frame(5, groups)
    if len(candidate) >= len(best):
        return best, None
    best = candidate
    # Mode 6 may split each of eight logical groups by prior-channel vote.
    activity = 2 * history > c
    split = 0
    entries = []
    for k, parent in enumerate(groups):
        coords, residual, labels = phases[k // 4]
        selected = labels == k % 4
        v = residual[selected]
        high = activity[tuple(coords[selected].T)]
        if c and high.any() and (~high).any():
            children = [_group(v[~high], book), _group(v[high], book)]
            if 2 * GROUP.size + sum(len(x[1]) for x in children) < GROUP.size + len(
                parent[1]
            ):
                split |= 1 << k
                entries.extend(children)
                continue
        entries.append(parent)
    for coords, residual, _ in phases:
        mark(history, coords, residual)
    proposal = frame(6, entries, bytes([split]))
    return best, proposal if split and len(proposal) < len(best) else best


def encode_frames(q4, required, book):
    """Preserve R9 and R12 separately for the final complete-file comparison."""
    need(
        q4.shape == (16, *GRID4)
        and q4.dtype == np.int32
        and not q4[:, ~required].any(),
        "SIDE4 grid or nonrequired integer fill",
    )
    sites = phase_sites(required)
    history = np.zeros(GRID4, np.uint16)
    baseline, cross = [], []
    for c, dense in enumerate(q4):
        old, new = _channel(dense, required, sites, book, c, history)
        baseline.append(old)
        cross.append(new)
    # A prior-stage frame fallback precludes the all-mode-5 R12 precursor.
    if any(v is None for v in cross) or cross == baseline:
        cross = None
    return baseline, cross
