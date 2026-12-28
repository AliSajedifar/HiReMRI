"""Independent bounded reconstruction of the sixteen quarter-grid channels."""

import hashlib
import struct

import numpy as np

from . import planes
from .common import GRID4, PC96Error, need
from .native import causal_phase
from .side4 import (
    ANCHORS,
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


def _legacy(raw, required):
    mode, bits, median, n, size, digest = LEGACY.unpack_from(raw)
    body = raw[LEGACY.size :]
    need(
        mode <= 3 and n == int(required.sum()) and size == len(body),
        "SIDE4 legacy frame",
    )
    dense = np.zeros(GRID4, "<i4")
    if mode == 0:
        need(bits == median == 0, "Invalid signed frame metadata")
        kind, width, count, length, h = CHANNEL.unpack_from(body)
        need(
            kind in (0, 1)
            and width in (1, 2, 4)
            and length == len(body) - CHANNEL.size
            and count == (n if kind == 0 else required.size),
            "Invalid signed frame layout",
        )
        packed = planes.inflate(body[CHANNEL.size :], count * width)
        need(hashlib.sha256(packed).digest() == h, "Signed plane checksum")
        values = (
            np.frombuffer(packed, np.uint8)
            .reshape(width, count)
            .T.copy()
            .ravel()
            .view("<i" + str(width))
        )
        if kind == 0:
            dense[required] = values
        else:
            dense[:] = values.reshape(GRID4)
            need(not dense[~required].any(), "Noncanonical SIDE4 fill")
    else:
        need(1 <= bits <= 33, "Invalid plane width")
        width = next(w for w in (1, 2, 4, 8) if bits <= 8 * w)
        info = dict(
            mode=planes.MODES[mode - 1],
            bits=bits,
            median=median,
            count=n,
            body_bytes=size,
            raw_bytes=n * width if mode == 1 else (n * bits + 7) // 8,
        )
        dense[required] = planes.decode(info, body)
    need(checksum(dense, required) == digest, "Signed channel checksum")
    return dense


def _directory(raw, pos, count, nfirst, mode, split, book):
    cut = 4 if mode >= 4 else 1
    logical = cut + (1 if mode == 2 else 4)
    directory = []
    routes = []
    for k in range(logical):
        route = []
        for _ in range(1 + ((split >> k) & 1)):
            need(pos + GROUP.size <= len(raw), "Truncated group directory")
            row, n, plen, tlen = GROUP.unpack_from(raw, pos)
            pos += GROUP.size
            if n:
                need(
                    row < 484
                    and n <= count
                    and 4 <= plen <= 4 + 2 * n
                    and tlen % 4 == 0
                    and tlen <= 4 * n,
                    "Invalid SIDE4 group",
                )
            else:
                need(
                    (row, plen, tlen) == (EMPTY, 0, 0) and not (split >> k & 1),
                    "Empty group encoding",
                )
            route.append(len(directory))
            directory.append((row, n, plen, tlen))
        routes.append(route)
    need(
        sum(item[1] for item in directory) == count
        and sum(directory[i][1] for route in routes[:cut] for i in route) == nfirst
        and pos + sum(a + b for _, _, a, b in directory) == len(raw),
        "Invalid SIDE4 directory coverage",
    )
    streams = []
    for row, n, a, b in directory:
        streams.append(
            book.row(row).decode(
                raw[pos : pos + a], raw[pos + a : pos + a + b], np.zeros(n, np.int32)
            )
            if n
            else np.empty(0, np.int32)
        )
        pos += a + b
    return streams, routes[:cut], routes[cut:]


def _decode(raw, required, sites, c, book, history):
    need(1 <= len(raw) <= 2 * 1024**2, "Invalid SIDE4 frame size")
    mode = raw[0]
    if mode == 0:
        return _legacy(raw[1:], required)
    if mode == 1:
        _, center, count, nfirst, a, b, d, e, h = CHECKER.unpack_from(raw)
        pos = CHECKER.size
        need(
            nfirst == len(sites[0])
            and count == nfirst + len(sites[1])
            and pos + a + b + d + e == len(raw),
            "Checkerboard directory",
        )
        table = book.original
        streams = [
            table.decode(
                raw[pos : pos + a], raw[pos + a : pos + a + b], np.full(nfirst, 2 * c)
            )
        ]
        pos += a + b
        streams.append(
            table.decode(
                raw[pos : pos + d], raw[pos + d :], np.full(count - nfirst, 2 * c + 1)
            )
        )
        even, odd = [[0]], [[1]]
    else:
        _, center, count, nfirst, h = HEADER.unpack_from(raw)
        need(
            2 <= mode <= 6
            and nfirst == len(sites[0])
            and count == nfirst + len(sites[1]),
            "Wrong SIDE4 frame type or population",
        )
        pos = HEADER.size
        split = 0
        if mode == 6:
            need(c > 0 and len(raw) > pos and raw[pos] != 0, "Degenerate channel split")
            split = raw[pos]
            pos += 1
        streams, even, odd = _directory(raw, pos, count, nfirst, mode, split, book)
    dense = np.zeros(GRID4, np.int64)
    known = np.zeros(GRID4, np.uint8)
    activity = 2 * history > c
    for phase, (coords, routing) in enumerate(zip(sites, (even, odd), strict=True)):
        indices = tuple(coords.T)
        if (phase == 0 and mode >= 4) or (phase == 1 and mode >= 5):
            groups, routes = [], []
            for route in routing:
                routes.append([len(groups), len(groups) + 1 if len(route) == 2 else -1])
                groups.extend(streams[i] for i in route)
            residuals, _ = causal_phase(
                phase, center, required, activity, dense, known, coords, groups, routes
            )
            if mode >= 5:
                mark(history, coords, residuals)
        else:
            if phase == 0:
                prediction = np.full(len(coords), center, np.int64)
                labels = np.zeros(len(coords), np.uint8)
            else:
                prediction, labels = spatial(dense, required, center, coords, ANCHORS)
                if len(routing) == 1:
                    labels.fill(0)
            for k, (group,) in enumerate(routing):
                select = labels == k
                need(int(select.sum()) == len(streams[group]), "SIDE4 group population")
                prediction[select] += streams[group]
            need(
                ((prediction >= -(1 << 31)) & (prediction < 1 << 31)).all(),
                "SIDE4 overflow",
            )
            dense[indices] = prediction
            known[indices] = 1
    out = dense.astype("<i4")
    need(
        np.array_equal(known, required) and checksum(out, required) == h,
        "SIDE4 inverse checksum",
    )
    return out


def decode_frames(frames, required, book):
    need(len(frames) == 16, "Expected sixteen SIDE4 channels")
    sites = phase_sites(required)
    history = np.zeros(GRID4, np.uint16)
    channels = []
    for c, frame in enumerate(frames):
        try:
            channels.append(_decode(frame, required, sites, c, book, history))
        except struct.error as error:
            raise PC96Error(f"SIDE4 channel {c}: truncated frame header") from error
        except PC96Error as error:
            raise PC96Error(f"SIDE4 channel {c}: {error}") from error
    return np.stack(channels)
