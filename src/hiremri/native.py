"""Checked bindings to the four first-party integer kernels built with this wheel."""

import ctypes as ct
import hashlib
import math
import struct
import sysconfig
from pathlib import Path

import numpy as np

from .common import GRID4, need

# Load only our installed, compiled extension. Asset files are always inert.
_lib = ct.CDLL(
    str(Path(__file__).with_name("_kernels" + sysconfig.get_config_var("EXT_SUFFIX")))
)
_ptr, _u, _i, _n = ct.c_void_p, ct.c_uint32, ct.c_int32, ct.c_uint64
_lib.ctx10_encode.argtypes = [_ptr, _u, _u, _u, _ptr, _n, _ptr]
_lib.ctx10_decode.argtypes = [_ptr, _n, _u, _u, _u, _ptr, _n, _ptr]
_lib.batch2_forward_bins_v1.argtypes = [_ptr, _n, _ptr, _n, _n, _ptr]
_lib.side2_rans_v1.argtypes = [
    _ptr,
    _n,
    _ptr,
    _n,
    _ptr,
    _n,
    _ptr,
    _n,
    _ptr,
    _ptr,
    _ptr,
    _n,
    _ptr,
    _n,
    _n,
    _n,
    _n,
    _n,
    _ptr,
]
_lib.side4_causal_phase_v1.argtypes = [
    _u,
    _i,
    _n,
    _ptr,
    _ptr,
    _ptr,
    _ptr,
    _ptr,
    _n,
    _ptr,
    _n,
    _ptr,
    _n,
    _ptr,
    _ptr,
    _ptr,
    _ptr,
    _n,
    _ptr,
    _n,
]

MASK_HEADER = struct.Struct("<8s3IQQ32s32s")
MASK_MAGIC = b"MX10V01\n"


def mask_encode(mask):
    m = np.ascontiguousarray(mask, dtype=np.uint8)
    need(
        m.ndim == 3 and 0 < min(m.shape) and max(m.shape) <= 512 and m.size <= 2**24,
        "Mask dimensions",
    )
    dst = ct.create_string_buffer(2 * m.size + 16)
    written = ct.c_size_t()
    rc = _lib.ctx10_encode(m.ctypes.data, *m.shape, dst, len(dst), ct.byref(written))
    need(rc == 0, f"CTX10 encode failed ({rc})")
    payload = dst.raw[: written.value]
    return (
        MASK_HEADER.pack(
            MASK_MAGIC,
            *m.shape,
            m.size,
            len(payload),
            hashlib.sha256(m).digest(),
            hashlib.sha256(payload).digest(),
        )
        + payload
    )


def mask_decode(frame, shape):
    n = math.prod(shape)
    need(
        type(frame) is bytes
        and MASK_HEADER.size + 5 <= len(frame) <= MASK_HEADER.size + 2 * n + 16,
        "Invalid support frame",
    )
    magic, d, h, w, count, size, mh, ph = MASK_HEADER.unpack_from(frame)
    need(
        magic == MASK_MAGIC
        and (d, h, w) == tuple(shape)
        and count == n
        and n <= 2**24
        and size == len(frame) - MASK_HEADER.size,
        "Invalid support geometry or length",
    )
    payload = frame[MASK_HEADER.size :]
    need(hashlib.sha256(payload).digest() == ph, "Support payload checksum")
    out = np.empty(shape, np.uint8)
    bits = ct.c_size_t()
    rc = _lib.ctx10_decode(payload, size, d, h, w, out.ctypes.data, n, ct.byref(bits))
    need(rc == 0 and bits.value <= 8 * size, f"Noncanonical CTX10 support ({rc})")
    need(hashlib.sha256(out).digest() == mh, "Decoded support checksum")
    return out.view(np.bool_)


class Tables:
    """Up to 128 bounded, fixed, 16-bit CDFs. Length includes the last endpoint."""

    def __init__(self, cdf, offsets, lengths):
        self.cdf = np.ascontiguousarray(cdf, dtype="<u4")
        self.offsets = np.ascontiguousarray(offsets, dtype="<i4")
        self.lengths = np.ascontiguousarray(lengths, dtype="<u4")
        n, stride = self.cdf.shape
        need(
            1 <= n <= 128
            and 3 <= stride <= 65537
            and self.offsets.shape == self.lengths.shape == (n,),
            "CDF dimensions",
        )
        self.starts = np.arange(n, dtype="<u8") * stride
        for row, length in zip(self.cdf, self.lengths, strict=True):
            k = int(length)
            need(
                3 <= k <= stride
                and row[0] == 0
                and row[k - 1] == 65536
                and np.all(row[1:k] > row[: k - 1])
                and not row[k:].any(),
                "Invalid CDF endpoints",
            )

    @classmethod
    def frequencies(cls, freq):
        freq = np.asarray(freq, dtype=np.int64)
        n = len(freq)
        need(
            freq.shape == (n, 256)
            and (freq > 0).all()
            and (freq.sum(1) == 65536).all(),
            "Invalid empirical frequencies",
        )
        cdf = np.column_stack((np.zeros(n, dtype=np.int64), freq.cumsum(axis=1)))
        return cls(cdf, [-127] * n, [257] * n)

    def indexes(self, rows):
        need(np.issubdtype(np.asarray(rows).dtype, np.integer), "Noninteger CDF index")
        ids = np.ascontiguousarray(rows, dtype="<i8").ravel()
        need(
            len(ids) <= 1048576 and np.all((ids >= 0) & (ids < len(self.cdf))),
            "CDF index bounds",
        )
        return ids

    def encode(self, symbols, rows):
        ids = self.indexes(rows)
        x = np.asarray(symbols)
        need(
            x.size == ids.size
            and np.issubdtype(x.dtype, np.signedinteger)
            and np.all((x >= -(2**31)) & (x < 2**31)),
            "Entropy symbol bounds",
        )
        # Outliers are distances from the lower/upper end, in forward symbol order.
        shifted = x.ravel().astype(np.int64) - self.offsets[ids]
        escape = self.lengths[ids].astype(np.int64) - 2
        outlier = (shifted < 0) | (shifted >= escape)
        tail = np.where(shifted < 0, -2 * shifted - 1, 2 * (shifted - escape))[outlier]
        need(np.all((tail >= 0) & (tail <= 0xFFFFFFFF)), "Escape tail overflow")
        slot = np.where(outlier, escape, shifted)
        start = self.cdf[ids, slot]
        bins = np.ascontiguousarray(
            np.column_stack((start, self.cdf[ids, slot + 1] - start)), dtype="<u4"
        )
        out = np.empty(4 + 2 * len(ids), np.uint8)
        receipt = np.empty(2, np.uint64)
        rc = _lib.batch2_forward_bins_v1(
            bins.ctypes.data,
            len(ids),
            out.ctypes.data,
            out.size,
            2,
            receipt.ctypes.data,
        )
        need(rc == 0, f"rANS forward failed ({rc})")
        return out[: 4 + int(receipt[1])].tobytes(), tail.astype("<u4").tobytes()

    def decode(self, payload, tails, rows):
        need(type(payload) is bytes and type(tails) is bytes, "Byte streams required")
        ids = self.indexes(rows)
        out = np.empty(len(ids), dtype="<i4")
        r = np.empty(8, np.uint64)
        rc = _lib.side2_rans_v1(
            payload,
            len(payload),
            tails,
            len(tails),
            ids.ctypes.data,
            len(ids),
            self.cdf.ctypes.data,
            self.cdf.size,
            self.starts.ctypes.data,
            self.lengths.ctypes.data,
            self.offsets.ctypes.data,
            len(self.cdf),
            out.ctypes.data,
            len(out),
            0,
            24 * len(out),
            17,
            2,
            r.ctypes.data,
        )
        need(rc == 0, f"rANS inverse failed (return code {rc})")
        need(
            tuple(r[:2]) == (len(payload), len(tails)),
            "Unconsumed rANS payload or tails",
        )
        need(r[2] == 1 << 23, "Invalid final rANS state")
        need(r[3] == len(ids), "Incomplete rANS symbol consumption")
        return out.reshape(np.shape(rows))


def causal_phase(
    phase, center, required, activity, dense, known, sites, groups, routes
):
    """Reconstruct exactly the requested sites using only previously decoded neighbors."""
    need(
        phase in (0, 1)
        and -(2**31) <= center < 2**31
        and dense.shape == known.shape == required.shape == activity.shape == GRID4
        and dense.dtype == np.int64
        and known.dtype == np.uint8
        and all(a.flags.c_contiguous and a.flags.writeable for a in (dense, known)),
        "Causal phase buffers",
    )
    support = np.ascontiguousarray(required, dtype=np.uint8)
    high = np.ascontiguousarray(activity, dtype=np.uint8)
    coords = np.ascontiguousarray(sites, dtype=np.int64)
    paths = np.ascontiguousarray(routes, dtype=np.int32)
    n = len(coords)
    need(
        coords.shape == (n, 3) and paths.shape == (4, 2) and 4 <= len(groups) <= 8,
        "Causal phase directory",
    )
    values = np.ascontiguousarray(np.concatenate(groups), dtype=np.int64)
    need(values.shape == (n,), "Incorrect phase population")
    ends = np.cumsum([0, *map(len, groups)], dtype=np.uint64)
    counts = np.zeros(len(groups), np.uint64)
    residuals = np.empty(n, np.int64)
    buckets = np.empty(n, np.uint8)
    stats = np.empty(8, np.uint64)
    rc = _lib.side4_causal_phase_v1(
        phase,
        center,
        dense.size,
        support.ctypes.data,
        high.ctypes.data,
        dense.ctypes.data,
        known.ctypes.data,
        coords.ctypes.data,
        n,
        values.ctypes.data,
        n,
        ends.ctypes.data,
        len(groups),
        paths.ctypes.data,
        counts.ctypes.data,
        residuals.ctypes.data,
        buckets.ctypes.data,
        n,
        stats.ctypes.data,
        8,
    )
    need(
        rc == 0 and stats[0] == n and np.array_equal(counts, np.diff(ends)),
        f"SIDE4 causal consumption failed ({rc})",
    )
    return residuals, buckets
