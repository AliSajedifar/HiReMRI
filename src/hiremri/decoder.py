"""Receive one complete PC96 file with only static assets and installed software."""

import time

import numpy as np
import torch

from . import models, transport
from .common import DHW, PAD, digest, need
from .context import context, required_latents
from .native import mask_decode
from .profiles import quantizers
from .receipts import receipt
from .side2 import decode_symbols, populations
from .side4_decode import decode_frames
from .volumes import export, writable


@torch.inference_mode()
def decode_exam(stream, folder, output):
    start = time.perf_counter()
    writable(output)
    raw = transport.read(stream)
    # Loading the receiver on CPU first permits structural rejection before CUDA.
    graph = models.load_models(folder, analysis=False, device="cpu")
    parsed = transport.unpack(raw, graph.parts)
    del raw
    profile4, profile = quantizers(graph.parts, parsed.factor)
    mask = mask_decode(parsed.mask, DHW)
    need(mask.any(), "Empty union support")
    req = required_latents(np.pad(mask, PAD))
    q4 = decode_frames(parsed.frames, req, graph.book)
    ctx = context(mask, q4, req, profile)
    need(
        parsed.omit == profile.omission_enabled()
        and parsed.required == 16 * int(ctx.required.sum())
        and parsed.counts == populations(ctx),
        "SIDE2 populations disagree with source union and allocation",
    )
    trace = {
        "support": digest(mask),
        "support_voxels": int(mask.sum()),
        "scales": parsed.scales.tolist(),
        "q4": digest(q4),
        "required4": digest(req),
        "required2": digest(ctx.required),
        "implicit_zeros": digest(ctx.zeros),
    }

    device = models.configure()
    torch.cuda.reset_peak_memory_stats(device)
    graph.parent.g_s.to(device)
    graph.side4.to(device)
    graph.side2.to(device)
    b0 = models.synthesize_base(graph, parsed.native, trace, device)
    del graph.parent
    torch.cuda.empty_cache()
    first = models.first_correction(b0, q4, profile4, graph.side4, mask, device)
    trace["B1"] = digest(first)
    del b0, graph.side4
    torch.cuda.empty_cache()
    q = decode_symbols(
        ctx, parsed.groups, parsed.offsets, graph.head, graph.book, trace
    )
    image = models.final_correction(first, q, profile, graph.side2, mask, device)
    restored = models.restore(image, parsed.scales)
    trace.update(normalized=digest(image), restored=digest(restored))
    checks = transport.commitments(trace)
    need(
        checks["symbols"] == parsed.checks["symbols"],
        "Incompatible entropy symbols or probability decisions",
    )
    need(
        checks["images"] == parsed.checks["images"],
        "Incompatible FP32 synthesis or restoration",
    )
    hashes = export(output, restored, parsed.records)
    return {
        **receipt(parsed.report, parsed.records, hashes),
        "trace": trace,
        "seconds": time.perf_counter() - start,
        "peak_cuda_bytes": torch.cuda.max_memory_allocated(device),
    }
