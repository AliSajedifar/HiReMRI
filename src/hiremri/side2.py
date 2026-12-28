"""The four causal passes are independent of the four fractional-mean bins."""

import hashlib
import struct

import numpy as np

from .common import PC96Error, digest, need
from .context import decisions
from .profiles import recover

GROUP = struct.Struct("<BBHI32s")
LENGTHS = struct.Struct("<II")
CHUNK = 65536


def effective(rows, delta):
    need(-112 <= delta <= 112, "Invalid signed row offset")
    return np.clip(rows.astype(np.int64) + delta, 0, 112).astype("<i4")


def populations(ctx):
    return [n for p in range(4) for n in [int(ctx.targets(p).sum())] * 8]


def layout(counts):
    return [
        (8 * (p // 2) + r, p, min(CHUNK, n - a))
        for p in range(4)
        for r in range(8)
        for n in [counts[8 * p + r]]
        for a in range(0, n, CHUNK)
    ]


def read_groups(body, counts):
    groups = []
    pos = 0
    for chunk, target in enumerate(layout(counts)):
        where = f"SIDE2 pass {target[1]}, channel {target[0]}, chunk {chunk}"
        need(pos + GROUP.size <= len(body), f"{where}: truncated group")
        c, p, flags, n, checksum = GROUP.unpack_from(body, pos)
        need((c, p, n) == target and flags < 256, f"{where}: group order or flags")
        start = pos = pos + GROUP.size
        streams = []
        size = 0
        for b in range(4):
            mode = (flags >> (2 * b)) & 3
            if mode == 2:
                streams.append((2, b"", b""))
                continue
            need(
                mode in (0, 1) and pos + LENGTHS.size <= len(body),
                f"{where}, bin {b}: invalid header",
            )
            a, t = LENGTHS.unpack_from(body, pos)
            pos += LENGTHS.size
            need(
                0 < a <= 4 * n
                and t <= 4 * n
                and t % 4 == 0
                and pos + a + t <= len(body)
                and ((mode == 0 and a >= 4) or (mode == 1 and a % 4 == 0 and t == 0)),
                f"{where}, bin {b}: payload or tail length",
            )
            streams.append((mode, body[pos : pos + a], body[pos + a : pos + a + t]))
            pos += a + t
            size += a + t
        need(
            size <= 4 * n and hashlib.sha256(body[start:pos]).digest() == checksum,
            f"{where}: group checksum or raw bound",
        )
        groups.append((c, p, n, streams))
    need(pos == len(body), "Unconsumed SIDE2 bytes")
    return groups


def decode_bins(streams, rows, bins, tables):
    out = np.empty(len(rows), "<i4")
    for b, (mode, payload, tails) in enumerate(streams):
        target = bins == b
        n = int(target.sum())
        try:
            if not n:
                need(mode == 2 and not payload and not tails, "Noncanonical empty bin")
            elif mode == 1:
                need(len(payload) == 4 * n and not tails, "Raw bin length")
                out[target] = np.frombuffer(payload, "<i4")
            else:
                need(
                    mode == 0 and len(payload) + len(tails) <= 4 * n,
                    "Invalid populated bin",
                )
                out[target] = tables[b].decode(payload, tails, rows[target])
        except PC96Error as error:
            raise PC96Error(f"bin {b}: {error}") from error
    return out


class Decisions:
    """Record canonical digests in logical pass, relative channel and raster order."""

    def __init__(self):
        self.selector = hashlib.sha256()
        self.fraction = hashlib.sha256()
        self.adjusted = hashlib.sha256()

    def observe(self, m, j, b):
        for mu, row, phase in zip(m, j, b, strict=True):
            self.selector.update(mu.tobytes())
            self.selector.update(row.tobytes())
            self.fraction.update(phase.tobytes())

    def selectors(self):
        return {"decisions": self.selector.hexdigest(), "bins": self.fraction.hexdigest()}

    def finish(self, trace):
        trace.update(
            self.selectors(),
            effective_rows=self.adjusted.hexdigest(),
        )


def decode_symbols(ctx, groups, offsets, head, book, trace):
    q = np.zeros_like(ctx.q)
    index = 0
    log = Decisions()
    for p in range(4):
        target = ctx.targets(p)
        n = int(target.sum())
        m, j, b = decisions(head, ctx, p)
        log.observe(m, j, b)
        for rel in range(8):
            c = 8 * (p // 2) + rel
            rows = effective(j[rel], int(offsets[8 * p + rel]))
            log.adjusted.update(rows.tobytes())
            values = np.empty(n, "<i4")
            for start in range(0, n, CHUNK):
                stop = min(start + CHUNK, n)
                where = f"pass {p}, channel {c}, start {start}"
                need(
                    index < len(groups) and groups[index][:3] == (c, p, stop - start),
                    f"Missing or misordered SIDE2 group at {where}",
                )
                sl = slice(start, stop)
                try:
                    residual = decode_bins(
                        groups[index][3], rows[sl], b[rel, sl], book.fractional
                    )
                    values[sl] = recover(residual, m[rel, sl])
                except PC96Error as error:
                    raise PC96Error(
                        f"SIDE2 consumption failed at {where}, {error}"
                    ) from error
                index += 1
            q[c, target] = values
        ctx.commit(p, q)
    need(index == len(groups), "Unconsumed SIDE2 groups")
    need(np.array_equal(ctx.q, q), "Committed SIDE2 symbols differ")
    log.finish(trace)
    trace["q2"] = digest(q)
    return q
