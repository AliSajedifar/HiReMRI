"""Bounded reads/JSON and explicit cumulative host/work accounting."""

from __future__ import annotations

import json
import math
import os
import stat
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from bimamba_codec.utils.hashing import EngineeringHashError, canonical_json_bytes

from .errors import CodecError, need
from .policy import cap


def integer(value: Any, maximum: int, label: str, minimum: int = 0) -> int:
    need(type(value) is int and minimum <= value <= maximum, "LIMIT", label)
    return int(value)


def product(values: list[int] | tuple[int, ...], maximum: int, label: str) -> int:
    result = 1
    for value in values:
        integer(value, maximum, label)
        need(value == 0 or result <= maximum // value, "LIMIT", label)
        result *= value
    return result


@dataclass
class Budget:
    work: int = 0
    allocated: int = 0

    def charge(self, count: int) -> None:
        integer(count, cap("work_units"), "work increment")
        need(self.work <= cap("work_units") - count, "WORK_LIMIT", "work budget")
        self.work += count

    def allocate(self, count: int) -> None:
        integer(count, cap("single_allocation_bytes"), "single allocation")
        need(self.allocated <= cap("memory_bytes") - count, "MEMORY_LIMIT", "host allocation budget")
        self.allocated += count


def read_file(path: Path, maximum: int, budget: Budget) -> bytes:
    need(not path.is_symlink(), "FILE", "symlink input forbidden")
    descriptor = os.open(path, os.O_RDONLY | getattr(os, "O_NOFOLLOW", 0))
    with os.fdopen(descriptor, "rb") as stream:
        info = os.fstat(stream.fileno())
        need(stat.S_ISREG(info.st_mode), "FILE", "regular input required")
        integer(info.st_size, maximum, "input bytes")
        budget.allocate(info.st_size)
        budget.charge(info.st_size)
        raw = stream.read(info.st_size)
        need(len(raw) == info.st_size and not stream.read(1), "FILE", "input length changed")
    return raw


def _prescan(raw: bytes, budget: Budget) -> None:
    """Bound structure and token sizes before json.loads allocates Python objects."""
    budget.charge(len(raw))
    stack: list[tuple[int, int]] = []
    nodes = 0
    pos = 0
    while pos < len(raw):
        char = raw[pos]
        if char == 34:
            nodes += 1
            start = pos
            pos += 1
            while pos < len(raw) and raw[pos] != 34:
                pos += 2 if raw[pos] == 92 else 1
                need(pos - start <= 6 * cap("json_string_utf8_bytes") + 2,
                     "JSON_LIMIT", "string token")
            need(pos < len(raw), "JSON", "unterminated string")
        elif char in (91, 123):
            nodes += 1
            stack.append((char, 0))
            need(len(stack) <= cap("json_nesting_depth"), "JSON_LIMIT", "nesting depth")
        elif char in (93, 125):
            need(bool(stack) and stack[-1][0] == (91 if char == 93 else 123),
                 "JSON", "unbalanced structure")
            stack.pop()
        elif char == 58:
            need(bool(stack) and stack[-1][0] == 123, "JSON", "object colon")
            count = stack[-1][1] + 1
            need(count <= cap("json_object_members"), "JSON_LIMIT", "object members")
            stack[-1] = (123, count)
        elif char in b"-0123456789":
            nodes += 1
            start = pos
            while pos + 1 < len(raw) and raw[pos + 1] in b"0123456789.eE+-":
                pos += 1
            need(pos - start + 1 <= cap("json_numeric_token_bytes"), "JSON_LIMIT", "number token")
        elif char in (116, 102, 110):
            nodes += 1
            while pos + 1 < len(raw) and 97 <= raw[pos + 1] <= 122:
                pos += 1
        need(nodes <= cap("json_nodes"), "JSON_LIMIT", "node count")
        pos += 1
    need(not stack, "JSON", "unclosed structure")
    # Conservative cumulative accounting for node containers, scalars and decoded strings.
    budget.allocate(nodes * 256 + len(raw) * 4)


def parse_json(raw: bytes, budget: Budget, *, canonical: bool = True) -> Any:
    _prescan(raw, budget)

    def pairs(items: list[tuple[str, Any]]) -> dict[str, Any]:
        result: dict[str, Any] = {}
        for key, value in items:
            need(key not in result, "JSON", "duplicate key")
            result[key] = value
        return result

    def constant(value: str) -> None:
        raise CodecError("JSON", "nonfinite constant")

    try:
        value: Any = json.loads(raw, object_pairs_hook=pairs, parse_constant=constant)
        pending = [value]
        while pending:
            item = pending.pop()
            if isinstance(item, dict):
                pending.extend(item.keys())
                pending.extend(item.values())
            elif isinstance(item, list):
                pending.extend(item)
            elif isinstance(item, str):
                need(len(item.encode("utf-8")) <= cap("json_string_utf8_bytes"),
                     "JSON_LIMIT", "decoded string bytes")
            elif isinstance(item, float):
                need(math.isfinite(item), "JSON", "nonfinite number")
        if canonical:
            budget.charge(len(raw))
            need(canonical_json_bytes(value) == raw, "JSON", "noncanonical encoding")
        return value
    except (UnicodeError, json.JSONDecodeError, RecursionError, OverflowError, EngineeringHashError) as error:
        raise CodecError("JSON", "invalid encoding") from error


def keys(value: Any, expected: set[str], label: str) -> dict[str, Any]:
    need(type(value) is dict and set(value) == expected, "SCHEMA", label)
    return dict(value)


def enforce_host_limit() -> dict[str, int | str]:
    """Linux hard data-allocation limit includes anonymous mmap, excludes file mappings."""
    need(os.name == "posix", "PLATFORM", "reference host requires Linux allocation enforcement")
    import resource

    limit = cap("memory_bytes")
    _, hard = resource.getrlimit(resource.RLIMIT_DATA)
    effective = min(limit, hard) if hard != resource.RLIM_INFINITY else limit
    need(effective == limit, "MEMORY_LIMIT", "host hard ceiling below approved allocation cap")
    resource.setrlimit(resource.RLIMIT_DATA, (limit, limit))
    need(resource.getrlimit(resource.RLIMIT_DATA) == (limit, limit), "MEMORY_LIMIT", "OS cap not active")
    return {"mechanism": "Linux RLIMIT_DATA (heap and anonymous mmap)", "bytes": limit}
