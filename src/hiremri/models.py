"""Frozen transforms and canonical CPU probability calculations."""

from __future__ import annotations

import os
from types import SimpleNamespace

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from safetensors.torch import load

from side2_detail200.core import Side2Core, Side2Decoder
from side4_pilot.core import Side4Core, Side4Decoder

from .assets import MODEL, TABLES, tables, verified
from .common import NATIVE_SHAPES, PADDED, crop, digest, need, pad, supported
from .native import Tables
from .profiles import Codebook


def configure():
    """Qualify and return the indexed, process-visible device for this call."""
    os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
    need(
        torch.__version__ == "2.11.0+cu130" and torch.cuda.is_available(),
        "Use the locked PyTorch 2.11.0+cu130 environment on an NVIDIA L4",
    )
    device = torch.device("cuda", torch.cuda.current_device())
    need(
        torch.cuda.get_device_name(device) == "NVIDIA L4",
        "Select an NVIDIA L4 as the active CUDA device",
    )
    need(
        torch.backends.cpu.get_cpu_capability() == "AVX512",
        "PC96 requires an AVX-512 host for the CPU probability calculations. "
        "Use an NVIDIA L4 session with the tested CPU and wheel lock.",
    )
    need(
        torch.get_default_dtype() == torch.float32
        and not torch.is_autocast_enabled("cuda")
        and not torch.is_autocast_enabled("cpu"),
        "Use FP32 without autocast",
    )
    torch.set_num_threads(1)
    if torch.get_num_interop_threads() != 1:
        torch.set_num_interop_threads(1)
    torch.use_deterministic_algorithms(True)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.allow_tf32 = False
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.mkldnn.enabled = False
    return device


def _cpu_conv(x, conv):
    # The ten-plane hyper-synthesis grid is evaluated as 8 + 2. ATen's direct
    # kernel and the exact slab shape affect the final scale-table decisions.
    k = conv.kernel_size[0]
    radius = k // 2
    _, channels, depth, h, w = x.shape
    step = max(1, min(8, (512 * 1024**2) // (channels * h * w * k**3 * 4)))
    out = x.new_empty((1, conv.out_channels, depth, h, w))
    for start in range(0, depth, step):
        end = min(start + step, depth)
        slab = x[:, :, max(0, start - radius) : min(depth, end + radius)].contiguous()
        before, after = max(0, radius - start), max(0, end + radius - depth)
        if before or after:
            slab = F.pad(slab, (0, 0, 0, 0, before, after))
        part = torch.ops.aten.slow_conv3d_forward.default(
            slab, conv.weight, [k] * 3, conv.bias, [1] * 3, [0, radius, radius]
        )
        out[:, :, start:end].copy_(part)
    return out


class Block(nn.Module):
    def __init__(self, cin, cout, stride=1, up=False, activation=True):
        super().__init__()
        if up:
            self.up = nn.Upsample(scale_factor=2, mode="trilinear", align_corners=False)
        self.conv = nn.Conv3d(cin, cout, 3, stride=stride, padding=1)
        if activation:
            self.act = nn.GELU()

    def forward(self, x):
        if hasattr(self, "up"):
            if self.conv.out_channels == 4:
                # Bound only the final interpolation. The original convolution
                # still sees all 64 channels and the whole padded volume.
                need(
                    x.is_contiguous() and x.shape == (1, 64, 80, 128, 128),
                    "Final upsample input",
                )
                out = x.new_empty((1, 64, *PADDED))
                for start in range(0, 64, 4):
                    out[:, start : start + 4].copy_(self.up(x[:, start : start + 4]))
                x = out
            else:
                x = self.up(x)
        x = (
            _cpu_conv(x, self.conv)
            if x.device.type == "cpu" and self.conv.stride == (1, 1, 1)
            else self.conv(x)
        )
        return self.act(x) if hasattr(self, "act") else x


class Parent(nn.Module):
    def __init__(self, analysis):
        super().__init__()
        if analysis:
            self.g_a = nn.Sequential(
                Block(4, 64, 2),
                Block(64, 64),
                Block(64, 192, 2),
                Block(192, 192),
                Block(192, 192, 2),
                Block(192, 192, 2),
            )
            self.h_a = nn.Sequential(
                Block(192, 128, 2), Block(128, 128), Block(128, 128)
            )
        self.h_s = nn.Sequential(
            Block(128, 128, up=True),
            Block(128, 128),
            Block(128, 128),
            Block(128, 128),
            nn.Conv3d(128, 384, 1),
        )
        self.g_s = nn.Sequential(
            Block(192, 192, up=True),
            Block(192, 192),
            Block(192, 192, up=True),
            Block(192, 192),
            Block(192, 64, up=True),
            Block(64, 64),
            Block(64, 4, up=True, activation=False),
        )


class Head(nn.Module):
    def __init__(self):
        super().__init__()
        self.hidden1 = nn.Conv3d(113, 32, 3, padding=1)
        self.hidden2 = nn.Conv3d(32, 32, 3, padding=1)
        self.output = nn.Conv3d(32, 16, 1)

    def forward(self, x):
        mask = x[:, 108:109]
        x = torch.relu(self.hidden1(x)) * mask
        x = torch.relu(self.hidden2(x)) * mask
        return self.output(x) * mask


def _subset(state, prefix):
    return {k[len(prefix) :]: v for k, v in state.items() if k.startswith(prefix)}


def _load(module, state):
    module.load_state_dict(state, strict=True, assign=True)
    return module.eval().requires_grad_(False)


def load_models(folder, *, device, analysis=False):
    raw = verified(folder)
    state = load(raw[MODEL])
    need(
        len(state) == 87 and sum(t.numel() for t in state.values()) == 11649083,
        "Wrong PC96 tensor inventory",
    )
    parts = tables(raw[TABLES])
    p = _subset(state, "parent.")
    graph = ("g_s.", "h_s.", "g_a.", "h_a.") if analysis else ("g_s.", "h_s.")
    with torch.device("meta"):
        parent = Parent(analysis)
        side4 = Side4Core() if analysis else Side4Decoder()
        side2 = Side2Core() if analysis else Side2Decoder()
        head = Head()
    _load(parent, {k: v for k, v in p.items() if k.startswith(graph)})
    parent.g_s.to(device)
    if analysis:
        parent.g_a.to(device)
        parent.h_a.to(device)
    _load(head, _subset(state, "head."))
    for name, branch in (("side4", side4), ("side2", side2)):
        scope = name + ("." if analysis else ".decoder.")
        _load(branch, _subset(state, scope)).to(device)

    # Stored integer CDFs, scales and medians suffice for inference. No
    # probability fitting, entropy-model update or table regeneration.
    def entropy(family):
        data = _subset(p, family + "_entropy._backend.")
        return Tables(
            data["_quantized_cdf"].numpy(),
            data["_offset"].numpy(),
            data["_cdf_length"].numpy(),
        )

    return SimpleNamespace(
        parent=parent,
        head=head,
        side4=side4,
        side2=side2,
        parts=parts,
        book=Codebook(parts),
        z_tables=entropy("z"),
        y_tables=entropy("y"),
        scales=p["y_entropy._backend.scale_table"].contiguous(),
        medians=p["z_entropy._backend.quantiles"][:, 0, 1]
        .contiguous()
        .view(1, 128, 1, 1, 1),
    )


def parameters(models, z_symbols):
    zh = torch.from_numpy(z_symbols).float() + models.medians
    mean, raw_scale = models.parent.h_s(zh).chunk(2, dim=1)
    scale = F.softplus(raw_scale.float()) + 1e-6
    need(
        bool(torch.isfinite(mean).all() and torch.isfinite(scale).all()),
        "Nonfinite hyperprior",
    )
    rows = (
        torch.searchsorted(models.scales, scale.contiguous(), right=False)
        .clamp_max(63)
        .int()
    )
    return mean, rows.numpy()


def z_indexes():
    return np.broadcast_to(
        np.arange(128, dtype="<i4").reshape(1, -1, 1, 1, 1), NATIVE_SHAPES["z"]
    ).copy()


def synthesize_base(models, streams, trace, device):
    """The producer also consumes both coded streams before constructing residuals."""
    z = models.z_tables.decode(streams["z.rans"], streams["z.tail"], z_indexes())
    mean, rows = parameters(models, z)
    need(list(rows.shape) == NATIVE_SHAPES["y"], "Hyperprior shape")
    y = models.y_tables.decode(streams["y.rans"], streams["y.tail"], rows)
    trace.update(z=digest(z), y=digest(y), y_rows=digest(rows))
    yh = mean + torch.from_numpy(y).float()
    b0 = models.parent.g_s(yh.to(device))[0].cpu().numpy()
    need(b0.shape == (4, *PADDED) and np.isfinite(b0).all(), "Base reconstruction")
    trace["B0"] = digest(b0)
    return b0


def first_correction(b0, q4, profile, decoder, mask, device):
    correction = decoder.decode_correction(
        torch.from_numpy(profile.decode(q4[None])).to(device)
    )
    base = torch.from_numpy(b0).unsqueeze(0).to(device)
    value = (base + correction)[0].cpu().numpy()
    return supported(crop(value), mask)


def final_correction(b1, q, profile, decoder, mask, device):
    latent = torch.from_numpy(profile.decode(q[None])).to(device)
    value = decoder(latent)[0].cpu().numpy()
    return supported(crop(np.add(pad(b1), value, dtype=np.float32)), mask)


def restore(image, scales):
    out = np.multiply(image, scales[:, None, None, None], dtype=np.float32)
    need(np.isfinite(out).all(), "Invalid source-unit reconstruction")
    return out
