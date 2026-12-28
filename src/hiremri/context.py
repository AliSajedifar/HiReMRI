"""Causal probability contexts on the half-resolution grid."""

import itertools
from collections import deque
from concurrent.futures import ThreadPoolExecutor

import numpy as np
import torch

from .common import GRID2, PAD, need
from .profiles import select


def context(mask, q4, required4, profile, q=None):
    support = np.pad(mask, PAD)
    reachable = expand_conv(expand_conv(reduce_phases(support)))
    active = expand_conv(expand_conv(support)[::2, ::2, ::2])
    zeros = (
        reachable & ~active if profile.omission_enabled() else np.zeros_like(reachable)
    )
    if q is not None:
        need(not np.any(q[:, zeros]), "Inconsistent implicit zeros")
    return Context(q4, required4, support, reachable, zeros)


def decisions(head, ctx, p):
    """Issue only target-bearing tiles. No symbols advance until the entire pass finishes."""
    target = ctx.targets(p)
    m = np.zeros((8, *GRID2), np.int32)
    j = np.zeros_like(m)
    b = np.zeros(m.shape, np.uint8)

    @torch.inference_mode()
    def tile(local, dst):
        origin = tuple(a - 2 for a in local)
        f = ctx.features(p, origin, (36, 36, 36))
        y = head(torch.from_numpy(f[None]))[0, :, 2:34, 2:34, 2:34].numpy()
        extent = tuple(min(32, n - a) for n, a in zip(GRID2, local))
        slices = tuple(slice(0, n) for n in extent)
        # Cores never overlap. Finish each copy here so futures retain no arrays.
        m[(..., *dst)], j[(..., *dst)], b[(..., *dst)] = select(
            y[0::2][(..., *slices)], y[1::2][(..., *slices)]
        )

    workers = 6
    with ThreadPoolExecutor(max_workers=workers) as pool:
        pending = deque()
        for local in itertools.product(*(range(0, n, 32) for n in GRID2)):
            dst = tuple(slice(a, a + 32) for a in local)
            if target[dst].any():
                if len(pending) == workers:
                    pending.popleft().result()
                pending.append(pool.submit(tile, local, dst))
        while pending:
            pending.popleft().result()
    return tuple(np.ascontiguousarray(a[:, target]) for a in (m, j, b))


def reduce_phases(mask):
    d, h, w = mask.shape
    need(all(n % 2 == 0 for n in mask.shape), "Even shuffle grid required")
    return mask.reshape(d // 2, 2, h // 2, 2, w // 2, 2).any(axis=(1, 3, 5))


def expand_conv(mask):
    padded = np.pad(mask, 1, constant_values=False)
    result = np.zeros_like(mask)
    d, h, w = mask.shape
    for z in range(3):
        for y in range(3):
            for x in range(3):
                result |= padded[z : z + d, y : y + h, x : x + w]
    return result


def required_latents(padded_support):
    m = np.asarray(padded_support)
    need(
        m.dtype == np.bool_
        and m.ndim == 3
        and all(0 < n <= 512 and n % 4 == 0 for n in m.shape),
        "Positive Boolean DHW grid divisible by four required",
    )
    return expand_conv(reduce_phases(expand_conv(reduce_phases(m))))


def grid(origin, shape, global_shape):
    axes = [np.arange(a, a + n) for a, n in zip(origin, shape)]
    d, h, w = np.meshgrid(*axes, indexing="ij")
    inside = (
        (d >= 0)
        & (d < global_shape[0])
        & (h >= 0)
        & (h < global_shape[1])
        & (w >= 0)
        & (w < global_shape[2])
    )
    return (d, h, w), inside


def extract(array, origin, shape, array_origin=(0, 0, 0)):
    """Zero-padded spatial read; channel dimensions are preserved."""
    out = np.zeros((*array.shape[:-3], *shape), array.dtype)
    start = [a - b for a, b in zip(origin, array_origin)]
    src = []
    dst = []
    for a, n, limit in zip(start, shape, array.shape[-3:]):
        lo = max(a, 0)
        hi = min(a + n, limit)
        if hi <= lo:
            return out
        src.append(slice(lo, hi))
        dst.append(slice(lo - a, hi - a))
    out[(..., *dst)] = array[(..., *src)]
    return out


class Context:
    def __init__(
        self,
        q4,
        q4_required,
        support,
        required,
        zeros,
        *,
        origin=(0, 0, 0),
        q4_origin=(0, 0, 0),
        support_origin=(0, 0, 0),
        global_shape=None,
    ):
        need(
            required.dtype == np.bool_
            and zeros.dtype == np.bool_
            and required.shape == zeros.shape
            and not np.any(zeros & ~required),
            "Context masks",
        )
        need(
            q4.dtype == np.int32
            and q4.shape[0] == 16
            and q4_required.dtype == np.bool_
            and q4.shape[1:] == q4_required.shape
            and support.dtype == np.bool_,
            "Base context types",
        )
        self.q4, self.q4_required, self.support = q4, q4_required, support
        self.required, self.zeros = required, zeros
        self.origin = tuple(origin)
        self.q4_origin = tuple(q4_origin)
        self.support_origin = tuple(support_origin)
        self.global_shape = tuple(global_shape or required.shape)
        self.q = np.zeros((16, *required.shape), np.int32)
        self.status = np.zeros_like(self.q, np.uint8)
        self.status[:, ~required] = 1
        self.status[:, zeros] = 2
        self.next_pass = 0

    def targets(self, p):
        if self.origin == (0, 0, 0) and self.global_shape == self.required.shape:
            d, h, w = (np.arange(n, dtype=np.int16) for n in self.global_shape)
            parity = (d[:, None, None] + h[None, :, None] + w[None, None, :]) & 1
            return self.required & ~self.zeros & (parity == p % 2)
        coords, inside = grid(self.origin, self.required.shape, self.global_shape)
        return self.required & ~self.zeros & inside & ((sum(coords) % 2) == p % 2)

    def features(self, p, origin, shape):
        need(p == self.next_pass and 0 <= p < 4, "Context pass order")
        coords, inside = grid(origin, shape, self.global_shape)
        q4coords = [x // 2 - o for x, o in zip(coords, self.q4_origin)]
        valid4 = np.ones(shape, bool)
        for x, n in zip(q4coords, self.q4_required.shape):
            valid4 &= (x >= 0) & (x < n)
        indexes = tuple(
            np.clip(x, 0, n - 1) for x, n in zip(q4coords, self.q4_required.shape)
        )
        q4 = self.q4[(slice(None), *indexes)].astype(np.float32) / np.float32(32)
        q4 *= valid4
        req4 = self.q4_required[indexes] & valid4
        q = extract(self.q, origin, shape, self.origin)
        status = extract(self.status, origin, shape, self.origin)
        available = (status == 2) | (status == 3)
        # The q buffer contains only completed passes. Explicit masking remains.
        values = np.where(available, q, 0).astype(np.float32) / np.float32(16)
        onehot = (status[:, None] == np.arange(4)[None, :, None, None, None]).reshape(
            64, *shape
        )
        phases = []
        for phase in itertools.product(range(2), repeat=3):
            mc = [2 * x + a - o for x, a, o in zip(coords, phase, self.support_origin)]
            valid = np.ones(shape, bool)
            for x, n in zip(mc, self.support.shape):
                valid &= (x >= 0) & (x < n)
            ix = tuple(np.clip(x, 0, n - 1) for x, n in zip(mc, self.support.shape))
            phases.append(self.support[ix] & valid)
        passes = np.zeros((4, *shape), np.float32)
        passes[p] = 1
        features = np.concatenate(
            (
                q4,
                req4[None],
                values,
                onehot,
                np.stack(phases),
                np.stack([x % 2 for x in coords]),
                inside[None],
                passes,
            ),
            dtype=np.float32,
        )
        features[:, ~inside] = 0
        need(features.shape == (113, *shape), "113-channel order")
        return features

    def commit(self, p, values):
        need(
            p == self.next_pass
            and values.dtype == np.int32
            and values.shape == self.q.shape,
            "Pass commit",
        )
        target = self.targets(p)
        for c in range(8 * (p // 2), 8 * (p // 2) + 8):
            self.q[c, target] = values[c, target]
            self.status[c, target] = 3
        self.next_pass += 1
