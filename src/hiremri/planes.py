"""Bounded reversible SIDE4 integer plane coding."""

from __future__ import annotations

try:
    import lzma
except ImportError:
    lzma = None
import zlib
import numpy as np

from .common import PC96Error, need as require

BLOCK = 2048
MODES = ("ZZ_BYTES_ZLIB6", "ZZ_BITS_ZLIB6", "ZZ_BITS_XZ6")
MAX_COUNT = 40 * 64 * 64


def inflate(body: bytes, expected: int) -> bytes:
    """Apply the same output limit and stream boundary to both zlib plane layouts."""
    require(0 <= expected <= 8 * MAX_COUNT, "Invalid expanded plane size")
    try:
        obj = zlib.decompressobj()
        raw = obj.decompress(body, expected + 1)
    except zlib.error as error:
        raise PC96Error("Invalid zlib plane payload") from error
    require(
        obj.eof and not obj.unused_data and not obj.unconsumed_tail,
        "Zlib plane boundary differs",
    )
    require(len(raw) == expected, "Expanded plane length differs")
    return raw


def mapped(values: np.ndarray) -> tuple[np.ndarray, int, int]:
    a = np.asarray(values)
    require(
        a.ndim == 1 and a.dtype == np.dtype("<i4") and a.size <= MAX_COUNT,
        "Expected bounded flat little-endian int32",
    )
    median = int(np.partition(a, (len(a) - 1) // 2)[(len(a) - 1) // 2]) if a.size else 0
    # int64 is essential: subtracting two int32 values can require 33 signed bits.
    r = a.astype(np.int64) - np.int64(median)
    u = np.where(r >= 0, 2 * r, -2 * r - 1).astype(np.uint64)
    bits = max(1, int(u.max()).bit_length()) if u.size else 1
    require(bits <= 33, "Centered int32 range exceeded")
    return u, median, bits


def pack_planes(u: np.ndarray, bits: int, bitwise: bool) -> bytes:
    if not bitwise:
        width = next(w for w in (1, 2, 4, 8) if bits <= 8 * w)
        return (
            u.astype("<u" + str(width))
            .view(np.uint8)
            .reshape(-1, width)
            .T.copy()
            .tobytes()
        )
    chunks = []
    shifts = np.arange(bits - 1, -1, -1, dtype=np.uint64)
    for start in range(0, len(u), BLOCK):
        planes = (
            ((u[start : start + BLOCK, None] >> shifts) & np.uint64(1))
            .astype(np.uint8)
            .T
        )
        chunks.append(np.packbits(planes.reshape(-1), bitorder="big").tobytes())
    return b"".join(chunks)


def unpack_planes(raw: bytes, count: int, bits: int, bitwise: bool) -> np.ndarray:
    if not bitwise:
        width = next(w for w in (1, 2, 4, 8) if bits <= 8 * w)
        require(len(raw) == count * width, "Byte-plane length differs")
        packed = np.frombuffer(raw, np.uint8).reshape(width, count).T.copy()
        return packed.reshape(-1).view("<u" + str(width)).astype(np.uint64)
    values = []
    cursor = 0
    shifts = np.arange(bits - 1, -1, -1, dtype=np.uint64)
    weights = np.left_shift(np.uint64(1), shifts)
    for start in range(0, count, BLOCK):
        n = min(BLOCK, count - start)
        length = (n * bits + 7) // 8
        require(cursor + length <= len(raw), "Truncated bit block")
        bb = np.unpackbits(
            np.frombuffer(raw[cursor : cursor + length], np.uint8), bitorder="big"
        )
        require(not bb[n * bits :].any(), "Nonzero bit-block padding")
        planes = bb[: n * bits].reshape(bits, n).T.astype(np.uint64)
        values.append((planes * weights).sum(axis=1, dtype=np.uint64))
        cursor += length
    require(cursor == len(raw), "Trailing bit blocks")
    return np.concatenate(values) if values else np.empty(0, np.uint64)


def decode(meta: dict, body: bytes) -> np.ndarray:
    require(
        set(meta) == {"mode", "count", "median", "bits", "raw_bytes", "body_bytes"},
        "Descriptor fields differ",
    )
    mode, n, m, b = meta["mode"], meta["count"], meta["median"], meta["bits"]
    require(
        mode in MODES and type(n) is int and 0 <= n <= MAX_COUNT, "Mode/count bound"
    )
    require(
        type(m) is int
        and -(1 << 31) <= m < (1 << 31)
        and type(b) is int
        and 1 <= b <= 33,
        "Median/bit-width bound",
    )
    width = next(w for w in (1, 2, 4, 8) if b <= 8 * w)
    expected = n * width if mode == "ZZ_BYTES_ZLIB6" else (n * b + 7) // 8
    require(
        type(meta["body_bytes"]) is int
        and meta["body_bytes"] == len(body)
        and meta["raw_bytes"] == expected,
        "Frame length differs",
    )
    if mode == "ZZ_BITS_XZ6":
        require(lzma is not None, "XZ planes require Python lzma support")
        try:
            obj = lzma.LZMADecompressor(format=lzma.FORMAT_XZ, memlimit=64 * 1024**2)
            raw = obj.decompress(body, max_length=expected + 1)
        except lzma.LZMAError as error:
            raise PC96Error("Invalid XZ plane or decoder memory limit exceeded") from error
        require(
            obj.eof and not obj.unused_data and obj.check == lzma.CHECK_CRC32,
            "XZ boundary/check differs",
        )
        require(len(raw) == expected, "Expanded XZ plane length differs")
    else:
        raw = inflate(body, expected)
    u = unpack_planes(raw, n, b, mode != "ZZ_BYTES_ZLIB6")
    require(not u.size or int(u.max()) < (1 << b), "Unsigned range differs")
    j = u.astype(np.int64)
    r = np.where((j & 1) != 0, -(j // 2) - 1, j // 2)
    a = r + np.int64(m)
    require(
        not a.size or (a.min() >= -(1 << 31) and a.max() < (1 << 31)),
        "Restored int32 range differs",
    )
    return a.astype("<i4")
