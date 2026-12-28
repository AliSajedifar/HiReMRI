"""Full PC96 source-to-stream path. No serialized latent arrays or encoder caches."""

import os
import tempfile
import time

import numpy as np
import torch

from . import models, transport
from .common import FACTORS, NATIVE_SHAPES, OFFSET_POLICIES, PAD, digest, need, pad, sha
from .context import context, required_latents
from .native import mask_encode
from .profiles import quantizers
from .receipts import receipt, voxel_hashes
from .side2 import populations
from .side2_encode import encode_symbols
from .side4_encode import encode_frames
from .volumes import prepare


def _symbols(tensor, center):
    residual = torch.round(tensor.detach().cpu().float() - center)
    wide = residual.double()
    need(
        bool(((wide >= -(2**31)) & (wide < 2**31)).all()),
        "Invalid native symbol or int32 overflow",
    )
    return residual.int().numpy()


def _parent(graph, padded, trace, device):
    y = graph.parent.g_a(torch.from_numpy(padded)[None].to(device))
    z = graph.parent.h_a(y)
    need(
        list(y.shape) == NATIVE_SHAPES["y"] and list(z.shape) == NATIVE_SHAPES["z"],
        "Parent analysis shape",
    )
    qz = _symbols(z, graph.medians)
    zi = models.z_indexes()
    zp, zt = graph.z_tables.encode(qz, zi)
    consumed = graph.z_tables.decode(zp, zt, zi)
    need(np.array_equal(qz, consumed), "Native z round trip")
    mean, rows = models.parameters(graph, consumed)
    qy = _symbols(y, mean)
    yp, yt = graph.y_tables.encode(qy, rows)
    streams = {"z.rans": zp, "z.tail": zt, "y.rans": yp, "y.tail": yt}
    del y, z
    b0 = models.synthesize_base(graph, streams, trace, device)
    need(
        trace["y"] == digest(qy) and trace["y_rows"] == digest(rows),
        "Native y round trip",
    )
    return streams, b0


def _write(output, raw):
    output.parent.mkdir(exist_ok=True, parents=True)
    with tempfile.TemporaryDirectory(dir=output.parent) as temp:
        dest = os.path.join(temp, "exam")
        with open(dest, "xb") as f:
            f.write(raw)
            f.flush()
            os.fsync(f.fileno())
        os.link(dest, output)


def _choose_file(bundles, trace, images, *, parts, factor, records, **shared):
    """Compare signaled lengths in preference order, with the historical bundle first."""
    best = None
    comparing = len(bundles) > 1
    for bundle in bundles:
        candidate = {
            **trace,
            "effective_rows": bundle.effective_rows,
            "offsets": list(bundle.offsets),
            **images,
        }
        groups = b"".join(bundle.groups)
        raw = transport.choose(
            **shared,
            parts=parts,
            factor=factor,
            records=records,
            offsets=np.asarray(bundle.offsets, np.int8).tobytes(),
            groups=groups,
            trace=candidate,
            skip_oversize=comparing,
        )
        if raw is None:
            del groups
            continue
        checked = transport.unpack(raw, parts)
        need(
            checked.checks == transport.commitments(candidate)
            and checked.factor == factor
            and checked.records == records
            and checked.report["offsets"] == candidate["offsets"]
            and checked.report["ledger"]["side2"] == len(groups),
            "Serialized commitments, allocation, geometry or SIDE2 data differ",
        )
        if comparing:
            need(
                checked.report["side2_sha256"] == sha(groups),
                "Serialized SIDE2 groups differ from the offset candidate",
            )
        if best is None or len(raw) < len(best[0]):
            best = raw, candidate, checked.report
        del checked, groups
    need(best is not None, "Examination exceeds the PC96 size bounds")
    return best


@torch.inference_mode()
def encode_exam(paths, folder, output, factor, *, offset_policy="historical"):
    start = time.perf_counter()
    need(type(factor) in (float, int) and factor in FACTORS, "Unsupported PC96 factor")
    need(
        type(offset_policy) is str and offset_policy in OFFSET_POLICIES,
        "Use historical or complete-size for the offset policy",
    )
    need(not output.exists() and not output.is_symlink(), "Choose a new bitstream path")
    source, mask, scales, records, source_voxels = prepare(paths)
    device = models.configure()
    torch.cuda.reset_peak_memory_stats(device)
    graph = models.load_models(folder, analysis=True, device=device)
    profile4, profile = quantizers(graph.parts, factor)
    trace = {
        "support": digest(mask),
        "support_voxels": int(mask.sum()),
        "scales": scales.tolist(),
    }
    padded = pad(source)
    native, b0 = _parent(graph, padded, trace, device)
    del graph.parent
    torch.cuda.empty_cache()
    residual = (
        torch.from_numpy(padded)[None].to(device)
        - torch.from_numpy(b0)[None].to(device)
    )
    y4 = graph.side4.encode_residual(residual).cpu().numpy()
    del residual
    q4 = profile4.hard(y4)[0]
    del y4
    req = required_latents(np.pad(mask, PAD))
    q4[:, ~req] = 0
    trace.update(q4=digest(q4), required4=digest(req))
    frames = encode_frames(q4, req, graph.book)
    mask_frame = mask_encode(mask)
    first = models.first_correction(b0, q4, profile4, graph.side4.decoder, mask, device)
    trace["B1"] = digest(first)
    del b0, graph.side4
    torch.cuda.empty_cache()

    residual = np.subtract(padded, pad(first), dtype=np.float32)
    del padded
    y2 = (
        graph.side2.encode_residual(torch.from_numpy(residual)[None].to(device))
        .cpu()
        .numpy()
    )
    del residual
    q = profile.hard(y2)[0]
    del y2
    ctx = context(mask, q4, req, profile, q)
    q[:, ~ctx.required] = 0
    trace.update(required2=digest(ctx.required), implicit_zeros=digest(ctx.zeros))
    counts = populations(ctx)
    torch.cuda.empty_cache()
    image, bundles = encode_symbols(
        ctx,
        q,
        graph.head,
        graph.book,
        profile,
        graph.side2.decoder,
        source,
        first,
        mask,
        trace,
        device=device,
        compare_offsets=offset_policy == "complete-size",
    )
    restored = models.restore(image, scales)
    images = {"normalized": digest(image), "restored": digest(restored)}
    raw, trace, report = _choose_file(
        bundles,
        trace,
        images,
        mask=mask_frame,
        native=native,
        alternatives=frames,
        scales=scales,
        records=records,
        parts=graph.parts,
        factor=factor,
        counts=counts,
        required=16 * int(ctx.required.sum()),
        omit=profile.omission_enabled(),
    )
    del bundles
    hashes = voxel_hashes(a.transpose(2, 1, 0) for a in restored)
    _write(output, raw)
    return {
        **receipt(report, records, hashes, source_voxels=source_voxels),
        "offset_policy": offset_policy,
        "offset_choice": "adjusted" if any(report["offsets"]) else "zero",
        "trace": trace,
        "seconds": time.perf_counter() - start,
        "peak_cuda_bytes": torch.cuda.max_memory_allocated(device),
    }
