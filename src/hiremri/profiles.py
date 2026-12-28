"""Frozen per-channel fine steps, grouping and empirical probability tables."""

import hashlib
import struct
import zlib

import numpy as np

from .common import FACTORS, need
from .native import Tables

QMIN, QMAX = -65075262, 65075262
RMIN, RMAX = -65075290, 65075294
_SHAPE = (1, 16, 1, 1, 1)


def allocation(parts, factor):
    need(type(factor) in (float, int) and factor in FACTORS, "Unsupported PC96 factor")
    raw = parts["allocation"]
    fine = parts["side2"]
    need(
        raw[:8] == b"S2CR125\n" and raw[8:40] == hashlib.sha256(fine).digest(),
        "Wrong fine profile for PC96 allocation",
    )
    if factor == 1.0:
        return raw
    delta = np.multiply(
        np.frombuffer(raw[40:], "<f4"), np.float32(factor), dtype=np.float32
    )
    return b"S2RDF01\n" + raw[8:40] + delta.tobytes()


class Quantizer:
    def __init__(self, raw, group, steps=None):
        need(
            group in (5, 33)
            and raw[:4] == (b"S4Q1" if group == 5 else b"S2Q1")
            and len(raw) == 132,
            "Invalid residual profile",
        )
        self.group = group
        self.center = np.frombuffer(raw[4:68], "<f4")
        self.delta = np.frombuffer(raw[68:] if steps is None else steps, "<f4")
        self.effective = np.multiply(self.delta, np.float32(group), dtype=np.float32)
        need(
            self.delta.shape == (16,)
            and np.isfinite(self.center).all()
            and np.isfinite(self.effective).all()
            and (self.delta > 0).all(),
            "Invalid channel steps",
        )

    def hard(self, y):
        need(
            y.ndim == 5 and y.shape[:2] == (1, 16) and y.dtype == np.float32,
            "Expected FP32 N16DHW",
        )
        with np.errstate(over="ignore", invalid="ignore"):
            d = np.subtract(y, self.center.reshape(_SHAPE), dtype=np.float32)
            fine = np.rint(np.divide(d, self.delta.reshape(_SHAPE), dtype=np.float32))
        need(
            np.isfinite(fine).all() and fine.min() >= -(2**31) and fine.max() < 2**31,
            "Fine symbol exceeds int32 range",
        )
        q = np.floor_divide(fine.astype(np.int64) + self.group // 2, self.group).astype(
            "<i4"
        )
        return np.ascontiguousarray(q)

    def decode(self, q):
        need(
            q.ndim == 5 and q.shape[:2] == (1, 16) and q.dtype == np.int32,
            "Expected int32 N16DHW",
        )
        if self.group == 33:
            need(q.min() >= QMIN and q.max() <= QMAX, "SIDE2 symbol range")
        v = np.multiply(
            q.astype(np.float32), self.effective.reshape(_SHAPE), dtype=np.float32
        )
        result = np.add(v, self.center.reshape(_SHAPE), dtype=np.float32)
        need(np.isfinite(result).all(), "Nonfinite residual latent")
        return result

    def omission_enabled(self):
        return not self.hard(np.zeros(_SHAPE, np.float32)).any()


def quantizers(parts, factor):
    return Quantizer(parts["side4"], 5), Quantizer(
        parts["side2"], 33, allocation(parts, factor)[40:]
    )


def select(mu, ell):
    """The fractional class depends only on the unrounded mean and its integer center."""
    need(
        mu.dtype == ell.dtype == np.float32
        and mu.shape == ell.shape
        and np.isfinite(mu).all()
        and np.isfinite(ell).all(),
        "Invalid probability head output",
    )
    u = np.clip(mu.astype(np.float64), -32, 28)
    m = np.ceil(u - 0.5).astype("<i4")
    j = np.ceil(16 * (np.clip(ell.astype(np.float64), -2, 5) + 2) - 0.5).astype("<i4")
    b = np.clip(np.floor(4 * (u - m.astype(np.float64) + 0.5)), 0, 3).astype(np.uint8)
    return m, j, b


def center(q, m):
    need(
        q.dtype == m.dtype == np.int32
        and q.shape == m.shape
        and ((q >= QMIN) & (q <= QMAX)).all()
        and ((m >= -32) & (m <= 28)).all(),
        "Center bounds",
    )
    return (q.astype(np.int64) - m).astype("<i4")


def recover(r, m):
    need(
        r.dtype == m.dtype == np.int32
        and r.shape == m.shape
        and ((r >= RMIN) & (r <= RMAX)).all(),
        "Residual bounds",
    )
    q = r.astype(np.int64) + m
    need(((q >= QMIN) & (q <= QMAX)).all(), "Recovered symbol range")
    return q.astype("<i4")


class Codebook:
    """Rows 0..31 are channel/parity. Remaining rows are bin-major, then scale."""

    def __init__(self, parts):
        cb = parts["checkerboard"]
        need(
            struct.unpack_from("<8sHHI32s", cb)
            == (b"S4CBCDF1", 32, 256, 65536, hashlib.sha256(cb[48:]).digest()),
            "Checkerboard bank",
        )
        rows = np.frombuffer(cb[48:], "<u2").reshape(32, 256)
        self.original = Tables.frequencies(rows)
        bank = parts["fractional"]
        size = 113 * 4 * 256 * 2
        need(
            struct.unpack_from("<8sHHHHII", bank)
            == (b"S2FMB01\n", 113, 4, 256, 16, size, len(bank) - 24),
            "Fractional bank",
        )
        decoder = zlib.decompressobj()
        expanded = decoder.decompress(bank[24:], size + 1)
        need(
            len(expanded) == size
            and decoder.eof
            and not decoder.unused_data
            and not decoder.unconsumed_tail,
            "Invalid compressed frequencies",
        )
        self.freq = (
            np.frombuffer(expanded, "<u2")
            .reshape(113, 4, 256)
            .transpose(1, 0, 2)
            .astype(np.int64)
        )
        self.fractional = tuple(Tables.frequencies(f) for f in self.freq)
        self.frequencies = np.vstack((rows, self.freq.reshape(452, 256)))
        self._selected = {}

    def row(self, index):
        need(type(index) is int and 0 <= index < 484, "Invalid codebook row")
        if index not in self._selected:
            self._selected[index] = Tables.frequencies(
                self.frequencies[index : index + 1]
            )
        return self._selected[index]
