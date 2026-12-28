"""PC96 public v1. The two headers bind numerical assets, never study identities."""

import hashlib
import json
import re
import struct
import zlib
from types import SimpleNamespace

import numpy as np

from .assets import MANIFEST
from .common import (
    DHW,
    FACTORS,
    GEOMETRY,
    NATIVE,
    NATIVE_SHAPES,
    PADDED,
    PC96Error,
    ROLES,
    SCALARS,
    canonical,
    need,
    pin,
    sha,
)
from .profiles import allocation
from .side2 import layout, read_groups
from .volumes import headers

PREFIX = struct.Struct("<8sIQ32s32s")
WRAPPER = struct.Struct("<8sQQ32s")
PROFILE = b"PC96PF1\n"
MAX_BASE = 32 * 1024**2
MAX_FILE = 256 * 1024**2
GRAMMARS = {
    "R9": (b"GPP1RO1\n", b"GPP1B01\n", b"M5ZLIB1\n"),
    "R12": (b"GCX1RO1\n", b"GCX1B01\n", b"M5CXZL1\n"),
    "mixed": (b"HRM4RO1\n", b"HRM4B01\n", b"HRM4ZL1\n"),
}
SYMBOLS = ("z", "y_rows", "y", "q4", "decisions", "bins", "effective_rows", "q2")
IMAGES = ("B0", "B1", "normalized", "restored")


def commitments(trace):
    def combined(names):
        return sha(b"".join(bytes.fromhex(trace[k]) for k in names))

    return {"symbols": combined(SYMBOLS), "images": combined(IMAGES)}


def frame(magic, header, body):
    encoded = canonical(header)
    return (
        PREFIX.pack(
            magic,
            len(encoded),
            PREFIX.size + len(encoded) + len(body),
            hashlib.sha256(encoded).digest(),
            hashlib.sha256(body).digest(),
        )
        + encoded
        + body
    )


def parse(raw, magic, max_size, max_header):
    need(PREFIX.size < len(raw) <= max_size, "Invalid container size")
    tag, size, total, hh, bh = PREFIX.unpack_from(raw)
    need(
        tag == magic
        and len(raw) == total
        and 0 < size <= max_header
        and PREFIX.size + size < total,
        "Container length, version or truncation",
    )
    encoded = raw[PREFIX.size : PREFIX.size + size]
    body = raw[PREFIX.size + size :]
    need(
        hashlib.sha256(encoded).digest() == hh and hashlib.sha256(body).digest() == bh,
        "Container integrity",
    )
    try:
        obj = json.loads(encoded)
        valid = type(obj) is dict and encoded == canonical(obj)
    except (ValueError, RecursionError) as error:
        raise PC96Error("Invalid PC96 header JSON") from error
    need(valid, "Expected canonical metadata")
    return obj, body


def wrap(tag, inner):
    c = zlib.compressobj(9, zlib.DEFLATED, 15, 8, zlib.Z_DEFAULT_STRATEGY)
    payload = c.compress(inner) + c.flush(zlib.Z_FINISH)
    return (
        WRAPPER.pack(tag, len(inner), len(payload), hashlib.sha256(inner).digest())
        + payload
    )


def carrier(raw):
    need(8 <= len(raw) <= MAX_FILE, "Carrier size")
    for kind, (plain, _, compressed) in GRAMMARS.items():
        if raw[:8] == plain:
            return kind, False, raw
        if raw[:8] == compressed:
            need(len(raw) > WRAPPER.size, "Truncated envelope")
            _, n, size, h = WRAPPER.unpack_from(raw)
            need(
                8 <= n <= MAX_FILE and len(raw) == WRAPPER.size + size,
                "Envelope lengths",
            )
            try:
                d = zlib.decompressobj(15)
                inner = d.decompress(raw[WRAPPER.size :], n + 1)
            except zlib.error as error:
                raise PC96Error("Invalid DEFLATE payload in PC96 envelope") from error
            need(
                len(inner) == n
                and not d.unused_data
                and not d.unconsumed_tail
                and d.eof
                and inner[:8] == plain
                and hashlib.sha256(inner).digest() == h,
                "Invalid or incomplete envelope",
            )
            return kind, True, inner
    raise PC96Error("Unknown carrier version")


def signal(raw, parts, factor):
    if factor == 1.0:
        return raw
    profile = allocation(parts, factor)
    return PROFILE + profile + hashlib.sha256(profile + raw).digest() + raw


def split(raw, parts):
    if raw[:8] != PROFILE:
        return 1.0, raw
    need(len(raw) > 144, "Missing profile or carrier")
    profile, checksum, body = raw[8:112], raw[112:144], raw[144:]
    need(
        hashlib.sha256(profile + body).digest() == checksum,
        "Allocation or payload checksum",
    )
    for f in FACTORS:
        if f != 1.0 and profile == allocation(parts, f):
            return f, body
    raise PC96Error("Unsupported allocation profile")


def base_header(kind, mask, native, frames, scales, records):
    return {
        "schema": "HiReMRI.PC96.base.v1." + kind,
        "geometry": GEOMETRY,
        "axes": "C,D,H,W",
        "modalities": list(ROLES),
        "native_shapes": NATIVE_SHAPES,
        "scales_f32le_hex": scales.tobytes().hex(),
        "restoration": records,
        "factor": 5,
        "channels": list(map(len, frames)),
        "mask_bytes": len(mask),
        "native": [pin(native[k]) for k in NATIVE],
    }


def outer_header(kind, base, parts, factor, counts, required, omit, checks):
    return {
        "schema": "HiReMRI.PC96.outer.v1." + kind,
        "base": pin(base),
        "original_shape_cdhw": [4, *DHW],
        "padded_shape_cdhw": [4, *PADDED],
        "assets": MANIFEST["files"],
        "allocation": pin(allocation(parts, factor)),
        "zero_elision_enabled": omit,
        "required_symbols": required,
        "coded_symbols": sum(counts),
        "subset_counts": counts,
        "chunk_count": len(layout(counts)),
        "commitments": checks,
    }


def choose(
    mask,
    native,
    alternatives,
    scales,
    records,
    parts,
    factor,
    counts,
    required,
    omit,
    offsets,
    groups,
    trace,
    *,
    skip_oversize=False,
):
    """Choose a signaled file. Only a comparison can skip oversized carriers."""
    old, new = alternatives
    first = "R9" if all(f[0] in (4, 5) for f in old) else "mixed"
    variants = [(first, old)]
    if new is not None:
        need(all(f[0] == 5 for f in old), "R12 requires the complete mode-5 precursor")
        variants.append(("R12", new))
    best = None
    trace["candidates"] = {}
    shared = mask + b"".join(native[k] for k in NATIVE)
    for kind, frames in variants:
        plain, base_tag, compressed = GRAMMARS[kind]
        bh = base_header(kind, mask, native, frames, scales, records)
        base = frame(base_tag, bh, shared + b"".join(frames))
        h = outer_header(
            kind, base, parts, factor, counts, required, omit, commitments(trace)
        )
        inner = frame(plain, h, offsets + base + groups)
        if len(base) > MAX_BASE or len(inner) > MAX_FILE:
            if skip_oversize:
                continue
            raise PC96Error("Examination exceeds the PC96 size bounds")
        wrapped = wrap(compressed, inner)
        selected = min((inner, wrapped), key=len)
        trace["candidates"][kind] = {
            "raw": pin(inner),
            "zlib": pin(wrapped),
            "frames": [pin(f) for f in frames],
        }
        if best is None or len(selected) < len(best):
            best = selected
    return None if best is None else signal(best, parts, factor)


def _uint(n, minval, maxval):
    need(type(n) is int and minval <= n <= maxval, "Invalid integer field or size")
    return n


def _sections(bh, body, kind):
    need(
        {"mask_bytes", "native", "channels", "scales_f32le_hex", "restoration"}
        <= bh.keys(),
        "Incomplete PC96 base header",
    )
    pos = _uint(bh["mask_bytes"], 1, len(body))
    mask = body[:pos]
    native = {}
    need(
        type(bh["native"]) is list and len(bh["native"]) == 4,
        "Expected four native segments",
    )
    for name, item in zip(NATIVE, bh["native"], strict=True):
        need(type(item) is dict and "bytes" in item, "Invalid native segment record")
        n = _uint(item["bytes"], 0, len(body) - pos)
        need(
            (n >= 4 if name.endswith(".rans") else n % 4 == 0),
            "Native state or escape size",
        )
        native[name] = body[pos : pos + n]
        pos += n
    frames = []
    sizes = bh["channels"]
    need(type(sizes) is list and len(sizes) == 16, "Expected sixteen SIDE4 channels")
    allowed = {"R9": (4, 5), "R12": (5, 6), "mixed": range(6)}[kind]
    for channel, n in enumerate(sizes):
        need(
            type(n) is int and 1 <= n <= min(len(body) - pos, 2 * 1024**2),
            f"SIDE4 channel {channel}: invalid frame length",
        )
        need(
            body[pos] in allowed and (kind != "R12" or channel != 0 or body[pos] == 5),
            f"SIDE4 channel {channel}: mode incompatible with the carrier",
        )
        frames.append(body[pos : pos + n])
        pos += n
    modes = [f[0] for f in frames]
    need(
        pos == len(body)
        and (kind != "R12" or 6 in modes)
        and (kind != "mixed" or min(modes) < 4),
        "Invalid SIDE4 frame coverage or mode family",
    )
    encoded = bh["scales_f32le_hex"]
    need(
        type(encoded) is str and re.fullmatch("[0-9a-f]{32}", encoded),
        "Invalid FP32 scale encoding",
    )
    scales = np.frombuffer(bytes.fromhex(encoded), "<f4")
    need(
        scales.shape == (4,) and np.isfinite(scales).all() and (scales > 1e-8).all(),
        "Invalid intensity scales",
    )
    records = bh["restoration"]
    headers(records)
    expected = base_header(kind, mask, native, frames, scales, records)
    need(
        canonical(expected) == canonical(bh),
        "Base metadata or native identity mismatch",
    )
    return mask, native, frames, scales, records


def unpack(raw, parts):
    """Check all framing, checksums and byte bounds before scheduling inference."""
    need(type(raw) is bytes and 0 < len(raw) <= MAX_FILE + 144, "Invalid stream size")
    factor, body = split(raw, parts)
    kind, wrapped, inner = carrier(body)
    outer, base_tag, _ = GRAMMARS[kind]
    h, content = parse(inner, outer, MAX_FILE, 32768)
    need(
        {"subset_counts", "required_symbols", "zero_elision_enabled", "commitments"}
        <= h.keys()
        and type(h.get("base")) is dict
        and "bytes" in h["base"],
        "Incomplete PC96 outer header",
    )
    n = _uint(h["base"]["bytes"], PREFIX.size + 1, min(MAX_BASE, len(content) - 32))
    base = content[32 : 32 + n]
    counts = h["subset_counts"]
    need(type(counts) is list and len(counts) == 32, "SIDE2 subset count")
    for count in counts:
        _uint(count, 0, 655360)
    required = _uint(h["required_symbols"], sum(counts), 20971520)
    omit = h["zero_elision_enabled"]
    need(
        type(omit) is bool and (omit or required == sum(counts)),
        "Omission flag or required count",
    )
    checks = h["commitments"]
    need(
        type(checks) is dict
        and set(checks) == {"symbols", "images"}
        and all(
            type(x) is str and re.fullmatch("[0-9a-f]{64}", x) for x in checks.values()
        ),
        "Missing commitments",
    )
    expected = outer_header(kind, base, parts, factor, counts, required, omit, checks)
    need(
        canonical(expected) == canonical(h),
        "Unsupported assets, allocation, geometry or stream version",
    )
    bh, segments = parse(base, base_tag, MAX_BASE, 512 * 1024)
    mask, native, frames, scales, records = _sections(bh, segments, kind)
    offsets = np.frombuffer(content[:32], np.int8)
    need(
        all(
            -112 <= int(x) <= 112 and (n or x == 0)
            for x, n in zip(offsets, counts, strict=True)
        ),
        "Invalid row offset",
    )
    side2 = content[32 + n :]
    groups = read_groups(side2, counts)
    ledger = {
        "base_header": len(base) - len(segments),
        "outer_header": len(inner) - len(content),
        "mask": len(mask),
        "native": sum(map(len, native.values())),
        "side4": sum(map(len, frames)),
        "offsets": 32,
        "side2": len(side2),
        "wrapper": WRAPPER.size if wrapped else 0,
        "deflate_delta": len(body) - len(inner) - WRAPPER.size if wrapped else 0,
        "profile": len(raw) - len(body),
    }
    need(sum(ledger.values()) == len(raw), "Byte ledger mismatch")
    report = {
        "factor": factor,
        "carrier": kind,
        "wrapped": wrapped,
        "modes": [x[0] for x in frames],
        "complete_bytes": len(raw),
        "sha256": sha(raw),
        "bits_per_scalar": 8 * len(raw) / SCALARS,
        "ledger": ledger,
        "side2_sha256": sha(side2),
        "frames_sha256": sha(b"".join(frames)),
        "offsets": offsets.tolist(),
        "mask_sha256": sha(mask),
        "native": bh["native"],
    }
    return SimpleNamespace(
        factor=factor,
        checks=checks,
        counts=counts,
        required=required,
        omit=omit,
        mask=mask,
        native=native,
        frames=frames,
        scales=scales,
        records=records,
        offsets=offsets,
        groups=groups,
        report=report,
    )


def read(path):
    need(
        path.is_file() and 0 < path.stat().st_size <= MAX_FILE + 144,
        "Expected a bounded nonempty file",
    )
    with path.open("rb") as f:
        return f.read(MAX_FILE + 145)
