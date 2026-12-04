"""Integer model-side symbols and escape values. No byte or coder operations."""

from __future__ import annotations

from dataclasses import dataclass

import torch
from torch import Tensor

SYMBOL_ABI = "bimamba-centered-fp32-round-even-int32-v1"
INDEX_ABI = "bimamba-scale-upper-bound-saturating-v1"
TAIL_ABI = "bimamba-last-bin-escape-zigzag-u32-v1"


def residual_symbols(inputs: Tensor, centers: Tensor) -> Tensor:
    """Subtract exact FP32 centers, round ties to even, reject int32 overflow."""
    for value in (inputs, centers):
        if value.dtype != torch.float32 or not bool(torch.isfinite(value).all()):
            raise ValueError("symbols require finite FP32 inputs and centers")
    if inputs.device != centers.device:
        raise ValueError("symbol centers must share the input device")
    rounded = torch.round(inputs - centers)
    wide = rounded.to(torch.float64)
    if not bool(((wide >= -(2**31)) & (wide <= 2**31 - 1)).all()):
        raise ValueError("residual symbol outside int32 range")
    return rounded.to(torch.int32)


def scale_indexes(scales: Tensor, table: Tensor) -> Tensor:
    """First table entry >= scale; saturate both ends, equality stays in its row."""
    if scales.dtype != torch.float32 or table.dtype != torch.float32:
        raise ValueError("scale indexing requires FP32")
    if table.ndim != 1 or table.numel() == 0 or table.device != scales.device:
        raise ValueError("scale table must be nonempty, rank one and on the same device")
    if not bool(torch.isfinite(scales).all() & (scales > 0).all()):
        raise ValueError("scales must be finite and positive")
    if not bool(torch.isfinite(table).all() & (table > 0).all()):
        raise ValueError("scale table must be finite and positive")
    if not bool((table[1:] > table[:-1]).all()):
        raise ValueError("scale table must be strictly increasing")
    return (
        torch.searchsorted(table, scales.contiguous(), right=False)
        .clamp_max(table.numel() - 1)
        .to(torch.int32)
    )


def channel_indexes(inputs: Tensor) -> Tensor:
    if inputs.ndim != 5 or any(n <= 0 for n in inputs.shape):
        raise ValueError("z indexing requires nonempty NCDHW")
    return (
        torch.arange(inputs.shape[1], dtype=torch.int32, device=inputs.device)
        .view(1, -1, 1, 1, 1)
        .expand_as(inputs)
        .contiguous()
    )


@dataclass(frozen=True)
class TailSymbol:
    """One active CDF bin and optional unsigned escape integer, never bytes."""

    bin: int
    bypass: int | None


def split_tail(symbol: int, *, offset: int, cdf_length: int) -> TailSymbol:
    for value in (symbol, offset, cdf_length):
        if type(value) is not int:
            raise ValueError("tail arguments must be integers")
    if not -(2**31) <= symbol < 2**31 or not -(2**31) <= offset < 2**31:
        raise ValueError("tail symbol/offset outside int32")
    if not 3 <= cdf_length <= 65537:
        raise ValueError("CDF length must include an ordinary bin and an escape bin")
    value = symbol - offset
    sentinel = cdf_length - 2
    if 0 <= value < sentinel:
        return TailSymbol(value, None)
    raw = -2 * value - 1 if value < 0 else 2 * (value - sentinel)
    if not 0 <= raw < 2**32:
        raise ValueError("escape value outside uint32; no wrapping or clipping")
    return TailSymbol(sentinel, raw)


def join_tail(value: TailSymbol, *, offset: int, cdf_length: int) -> int:
    if type(value.bin) is not int or type(offset) is not int or type(cdf_length) is not int:
        raise ValueError("tail arguments must be integers")
    sentinel = cdf_length - 2
    if not 3 <= cdf_length <= 65537 or not 0 <= value.bin <= sentinel:
        raise ValueError("invalid tail bin/length")
    if value.bin == sentinel:
        raw = value.bypass
        if type(raw) is not int or not 0 <= raw < 2**32:
            raise ValueError("escape bin requires uint32 bypass")
        shifted = -(raw // 2) - 1 if raw & 1 else raw // 2 + sentinel
    else:
        if value.bypass is not None:
            raise ValueError("ordinary bin forbids bypass")
        shifted = value.bin
    result = shifted + offset
    # Re-encoding also checks the output range and the unique canonical representation.
    if split_tail(result, offset=offset, cdf_length=cdf_length) != value:
        raise ValueError("noncanonical tail representation")
    return result
