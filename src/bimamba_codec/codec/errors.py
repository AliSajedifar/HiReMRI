"""Stable fail-closed error boundary."""

from __future__ import annotations


class CodecError(ValueError):
    def __init__(self, code: str, detail: str) -> None:
        self.code = code
        self.detail = detail
        super().__init__(f"{code}: {detail}")


def need(condition: bool, code: str, detail: str) -> None:
    if not condition:
        raise CodecError(code, detail)
