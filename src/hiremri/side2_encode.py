"""PC96 initialization, last-pass search, finite row offsets and actual byte fallback."""

import hashlib
from dataclasses import dataclass

import numpy as np

from .common import PC96Error, digest, need
from .context import decisions
from .lp10 import refine
from .profiles import center
from .side2 import CHUNK, GROUP, LENGTHS, Decisions, effective


def encode_bins(values, rows, bins, tables):
    flags = 0
    body = []
    for b in range(4):
        select = bins == b
        if not select.any():
            flags |= 2 << (2 * b)
            continue
        x = values[select]
        try:
            payload, tails = tables[b].encode(x, rows[select])
        except PC96Error as error:
            raise PC96Error(f"bin {b}: {error}") from error
        if 4 * len(x) < len(payload) + len(tails):
            flags |= 1 << (2 * b)
            payload, tails = x.astype("<i4").tobytes(), b""
        body.extend((LENGTHS.pack(len(payload), len(tails)), payload, tails))
    return flags, b"".join(body)


def encode_pair(c, p, values, rows, bins, book):
    parts = []
    for a in range(0, len(values), CHUNK):
        sl = slice(a, a + CHUNK)
        try:
            flags, body = encode_bins(values[sl], rows[sl], bins[sl], book.fractional)
        except PC96Error as error:
            raise PC96Error(
                f"SIDE2 encoding failed at pass {p}, channel {c}, start {a}, {error}"
            ) from error
        parts.extend(
            (
                GROUP.pack(c, p, flags, len(values[sl]), hashlib.sha256(body).digest()),
                body,
            )
        )
    return b"".join(parts)


def best_offset(values, rows, bins, costs):
    if not len(values):
        return 0
    r = values.astype(np.int64)
    slots = np.where((r < -127) | (r > 127), 255, r + 127)
    counts = (
        np.bincount(
            (bins.astype(np.int64) * 113 + rows) * 256 + slots, minlength=4 * 113 * 256
        )
        .reshape(4, 113, 256)
        .astype(np.uint64)
    )
    b, j, k = np.nonzero(counts)
    weights = counts[b, j, k].astype(np.float64)
    tails = 32 * int(counts[:, :, 255].sum())

    def score(d):
        cost = (
            float(np.sum(weights * costs[b, effective(j, d), k], dtype=np.float64))
            + tails
        )
        return cost, abs(d), d

    return min(range(-112, 113), key=score)


@dataclass(frozen=True, slots=True)
class OffsetBundle:
    offsets: tuple[int, ...]
    groups: tuple[bytes, ...]
    effective_rows: str


def _bundle(initial, offsets, groups):
    # Match the receiver's clipped little-endian rows in pass/channel/raster order.
    rows = hashlib.sha256()
    for p, (_, j, _) in enumerate(initial):
        for rel in range(8):
            rows.update(effective(j[rel], offsets[8 * p + rel]).tobytes())
    return OffsetBundle(tuple(offsets), tuple(groups), rows.hexdigest())


def encode_symbols(
    ctx,
    q,
    head,
    book,
    profile,
    decoder,
    source,
    first,
    mask,
    trace,
    *,
    device,
    compare_offsets=False,
):
    initial = []
    log = Decisions()
    trace["q0"] = digest(q)
    for p in range(4):
        values = decisions(head, ctx, p)
        log.observe(*values)
        initial.append(values)
        ctx.commit(p, q)
    need(np.array_equal(ctx.q, q), "Unexpected initial SIDE2 values")
    out, info = refine(
        q,
        ctx.targets(3),
        initial[3],
        book.freq,
        profile,
        decoder,
        source,
        first,
        mask,
        device=device,
    )
    trace["q2"] = digest(q)
    trace["LP10"] = info
    costs = np.log2(65536.0 / book.freq.astype(np.float64))
    original, adjusted, offsets = [], [], []
    for p, (m, j, b) in enumerate(initial):
        target = ctx.targets(p)
        for rel in range(8):
            c = 8 * (p // 2) + rel
            v = center(q[c, target], m[rel])
            rows = j[rel]
            bins = b[rel]
            base = encode_pair(c, p, v, rows, bins, book)
            d = best_offset(v, rows, bins, costs)
            trial = encode_pair(c, p, v, effective(rows, d), bins, book) if d else base
            if len(trial) >= len(base):
                trial, d = base, 0
            original.append(base)
            adjusted.append(trial)
            offsets.append(d)
    # Preserve the historical cutoff. Public v1 carries 32 offsets either way.
    old_schema = "GLOBAL_PARENT_C_SIDE4_CONTEXT_V1"
    new_schema = "GLOBAL_PARENT_C_SIDE2_ROW_OFFSET_V1"
    saved = sum(map(len, original)) - sum(map(len, adjusted))
    choices = [([0] * 32, original), (offsets, adjusted)]
    if saved > 32 + len(new_schema) - len(old_schema):
        choices.reverse()
    # Every retained nonzero offset strictly shortened one pair, so zero
    # savings means the two bundles are identical. Share unchanged pair bytes.
    if not compare_offsets or saved == 0:
        choices.pop()
    trace.update(log.selectors())
    return out, tuple(_bundle(initial, *choice) for choice in choices)
