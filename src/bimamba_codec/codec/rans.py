"""Normative scalar 32-bit byte-rANS encoder with separate fixed-u32 tails."""

from __future__ import annotations

import math
import struct
from collections.abc import Sequence
from dataclasses import dataclass

from .cdf import Tables
from .errors import need
from .limits import Budget, integer
from .policy import cap

LOWER = 1 << 23
TOTAL = 1 << 16


@dataclass(frozen=True)
class Encoded:
    payload: bytes
    tails: bytes
    symbols: int
    escapes: int
    cdf_bits: float
    renormalization_bytes: int


def encode(symbols: Sequence[int], indexes: Sequence[int], tables: Tables,
           budget: Budget | None = None) -> Encoded:
    budget = Budget() if budget is None else budget
    count = integer(len(symbols), cap("symbols_per_stream"), "symbols per stream")
    need(count == len(indexes), "RANS", "symbol/index count")
    budget.allocate(count * 128 + 4)
    bins: list[tuple[int, int]] = []
    tails = bytearray()
    bits: list[float] = []
    for symbol, index in zip(symbols, indexes, strict=True):
        integer(symbol, 2**31 - 1, "residual int32", -(2**31))
        row, offset, length = tables.row(index)
        shifted = symbol - offset
        sentinel = length - 2
        if shifted < 0 or shifted >= sentinel:
            raw = -2 * shifted - 1 if shifted < 0 else 2 * (shifted - sentinel)
            integer(raw, 2**32 - 1, "tail uint32")
            tails.extend(struct.pack("<I", raw))
            shifted = sentinel
        start, end = row[shifted], row[shifted + 1]
        bins.append((start, end - start))
        bits.append(math.log2(TOTAL / (end - start)))
    integer(len(tails) // 4, cap("bypass_values_per_stream"), "bypass values")
    state = LOWER
    emitted = bytearray()
    for start, frequency in reversed(bins):
        threshold = ((LOWER >> 16) << 8) * frequency
        shifts = 0
        while state >= threshold:
            emitted.append(state & 255)
            state >>= 8
            shifts += 1
            need(shifts <= cap("rans_renormalization_iterations_per_symbol"), "RANS", "renormalization bound")
        state = (state // frequency) * TOTAL + state % frequency + start
        need(LOWER <= state < (LOWER << 8), "RANS", "state range")
    budget.charge(count * 8 + len(emitted) * 2 + len(tails) * 2)
    payload = struct.pack("<I", state) + bytes(reversed(emitted))
    return Encoded(payload, bytes(tails), count, len(tails) // 4, math.fsum(bits), len(emitted))
