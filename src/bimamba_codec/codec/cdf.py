"""Validated exact integer CDFs; no floating-state CDF regeneration."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

from .errors import need
from .limits import Budget, integer
from .policy import cap


@dataclass(frozen=True)
class Tables:
    cdf: tuple[tuple[int, ...], ...]
    offsets: tuple[int, ...]
    lengths: tuple[int, ...]

    @classmethod
    def checked(cls, cdf: Any, offsets: Any, lengths: Any, budget: Budget) -> Tables:
        need(type(cdf) is list and type(offsets) is list and type(lengths) is list,
             "CDF", "array types")
        integer(len(cdf), cap("cdf_rows_per_table"), "CDF rows", 1)
        need(len(cdf) == len(offsets) == len(lengths), "CDF", "row counts")
        total = 0
        for row, offset, length in zip(cdf, offsets, lengths, strict=True):
            need(type(row) is list, "CDF", "row type")
            integer(len(row), cap("cdf_stored_width"), "stored CDF width", 3)
            integer(length, min(len(row), 65537), "CDF active length", 3)
            integer(offset, 2**31 - 1, "CDF offset", -(2**31))
            need(row[0] == 0 and row[length - 1] == 65536, "CDF", "CDF endpoints")
            for index, value in enumerate(row):
                integer(value, 65536, "CDF integer")
                if 0 < index < length:
                    need(row[index - 1] < value, "CDF", "nonpositive frequency")
                if index >= length:
                    need(value == 0, "CDF", "inactive padding")
            total += len(row)
        integer(total, cap("total_cdf_entries"), "CDF total entries")
        budget.allocate(total * 40)
        budget.charge(total * 2)
        return cls(tuple(tuple(row) for row in cdf), tuple(offsets), tuple(lengths))

    def row(self, index: int) -> tuple[tuple[int, ...], int, int]:
        integer(index, len(self.cdf) - 1, "CDF index")
        return self.cdf[index], self.offsets[index], self.lengths[index]
