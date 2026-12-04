"""Separately written scalar inverse; deliberately imports no encoder/tail helper."""

from __future__ import annotations

import struct
from collections.abc import Sequence
from dataclasses import dataclass

from .cdf import Tables
from .errors import need
from .limits import Budget, integer
from .policy import cap


@dataclass(frozen=True)
class Decoded:
    symbols: tuple[int, ...]
    payload_consumed: int
    tails_consumed: int
    terminal_state: int


def decode(payload: bytes, tails: bytes, indexes: Sequence[int], tables: Tables,
           budget: Budget | None = None) -> Decoded:
    budget = Budget() if budget is None else budget
    count = integer(len(indexes), cap("symbols_per_stream"), "decode symbols")
    need(4 <= len(payload) <= 4 + 2 * count, "RANS", "payload size")
    need(len(tails) % 4 == 0 and len(tails) <= count * 4, "TAIL", "tail byte length")
    integer(len(tails) // 4, cap("bypass_values_per_stream"), "tail count")
    budget.allocate(count * 40)
    state = int.from_bytes(payload[:4], "little")
    need(8388608 <= state < 2147483648, "RANS", "initial decoded state")
    pos, tail_pos = 4, 0
    recovered: list[int] = []
    for index in indexes:
        row, offset, length = tables.row(index)
        slot = state & 65535
        low, high = 0, length - 1
        comparisons = 0
        while low + 1 < high:
            middle = (low + high) // 2
            if row[middle] <= slot:
                low = middle
            else:
                high = middle
            comparisons += 1
            need(comparisons <= cap("cdf_search_comparisons_per_symbol"), "WORK_LIMIT", "CDF search")
        frequency = row[low + 1] - row[low]
        state = frequency * (state >> 16) + slot - row[low]
        shifts = 0
        while state < 8388608:
            need(pos < len(payload), "RANS", "truncated renormalization")
            state = (state << 8) | payload[pos]
            pos += 1
            shifts += 1
            need(shifts <= cap("rans_renormalization_iterations_per_symbol"), "WORK_LIMIT", "refill bound")
        if low == length - 2:
            need(tail_pos + 4 <= len(tails), "TAIL", "missing escape value")
            raw = struct.unpack_from("<I", tails, tail_pos)[0]
            tail_pos += 4
            relative = -(raw // 2) - 1 if raw & 1 else raw // 2 + length - 2
        else:
            relative = low
        symbol = relative + offset
        integer(symbol, 2**31 - 1, "decoded int32", -(2**31))
        recovered.append(symbol)
        budget.charge(comparisons + shifts + 5)
    need(state == 8388608, "RANS", "terminal state")
    need(pos == len(payload), "RANS", "unconsumed payload bytes")
    need(tail_pos == len(tails), "TAIL", "unconsumed tail values")
    return Decoded(tuple(recovered), pos, tail_pos, state)
