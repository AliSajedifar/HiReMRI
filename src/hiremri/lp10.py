"""Encoder-only last-pass refinement at every supported factor using fixed contexts."""

import math

import numpy as np
import torch
from torch.nn import functional as F

from clarity1.model import shuffle3d

from .common import digest, need
from .models import final_correction
from .profiles import QMIN, QMAX, RMIN, RMAX

ETA = 0.0013496411453698275


def _information(q, means, rows, bins, frequencies):
    r = np.asarray(q, dtype=np.int64) - np.asarray(means, dtype=np.int64)
    escaped = (r < -127) | (r > 127)
    slots = np.where(escaped, 255, r + 127)
    freq = frequencies[bins, rows, slots]
    bits = np.log2(65536.0 / freq.astype(np.float64)) + 32.0 * escaped
    return np.where((r >= RMIN) & (r <= RMAX), bits, np.inf)


class _Local:
    """Gather 9-cubes and reconstruct each affected 10-cube in the original order."""

    def __init__(self, model, z, source, first, mask, device):
        self.model = model
        self.z = torch.as_tensor(z, device=device).contiguous()
        self.source = torch.as_tensor(source, device=device)
        self.first = torch.as_tensor(first, device=device)
        self.mask = torch.as_tensor(mask, device=device)
        self.shape = torch.tensor(self.z.shape[-3:], device=device)
        self.extent = torch.tensor(source.shape[-3:], device=device)
        self.crop = torch.tensor([2, 8, 8], device=device)
        self.offsets = {
            n: torch.cartesian_prod(
                *[torch.arange(-4 if n == 10 else -(n // 2), n // 2 + 1, device=device)]
                * 3
            )
            for n in (7, 9, 10)
        }

    def score(self, coords, channel, values):
        xyz = coords[:, None, :] + self.offsets[9][None, :, :]
        valid = ((xyz >= 0) & (xyz < self.shape)).all(dim=-1)
        ix = torch.maximum(torch.minimum(xyz, self.shape - 1), torch.zeros_like(xyz))
        patch = (
            self.z[0, :, ix[:, :, 0], ix[:, :, 1], ix[:, :, 2]]
            .permute(1, 0, 2)
            .reshape(-1, 16, 9, 9, 9)
        )
        patch = patch * valid.reshape(-1, 1, 9, 9, 9)
        hidden_xyz = coords[:, None, :] + self.offsets[7][None, :, :]
        hidden_ok = ((hidden_xyz >= 0) & (hidden_xyz < self.shape)).all(dim=-1)
        xyz = 2 * coords[:, None, :] + self.offsets[10][None, :, :] - self.crop
        inside = ((xyz >= 0) & (xyz < self.extent)).all(dim=-1)
        ix = torch.maximum(torch.minimum(xyz, self.extent - 1), torch.zeros_like(xyz))
        keep = self.mask[ix[:, :, 0], ix[:, :, 1], ix[:, :, 2]] & inside
        base = self.first[:, ix[:, :, 0], ix[:, :, 1], ix[:, :, 2]].permute(1, 0, 2)
        source = (
            self.source[:, ix[:, :, 0], ix[:, :, 1], ix[:, :, 2]]
            .permute(1, 0, 2)
            .double()
        )
        scores = []
        for k in range(3):
            patch[:, channel, 4, 4, 4] = values[:, k]
            hidden = self.model.activation(F.conv3d(patch, self.model.hidden.weight))
            hidden = hidden * hidden_ok.reshape(-1, 1, 7, 7, 7)
            phase = F.conv3d(hidden, self.model.output_phase.weight)
            correction = shuffle3d(phase).reshape(-1, 4, 1000)
            out = torch.where(
                keep[:, None, :], base + correction, torch.zeros_like(correction)
            )
            error = (out.double() - source).square() * inside[:, None, :]
            scores.append(error.sum(dim=(1, 2)))
        return torch.stack(scores, dim=1)

    def choose(self, coords, channel, q, m, j, b, freq, profile):
        candidates = q.astype(np.int64)[:, None] + np.array([0, -1, 1], np.int64)
        values = np.add(
            np.multiply(
                candidates.astype(np.float32),
                profile.effective[channel],
                dtype=np.float32,
            ),
            profile.center[channel],
            dtype=np.float32,
        )
        bits = _information(candidates, m[:, None], j[:, None], b[:, None], freq)
        valid = (
            (candidates >= QMIN)
            & (candidates <= QMAX)
            & np.isfinite(values)
            & np.isfinite(bits)
        )
        gpu = torch.as_tensor(coords, dtype=torch.long, device=self.z.device)
        vals = torch.as_tensor(values, device=self.z.device)
        # A color has disjoint output footprints. Keep the 64-site batch shape
        # and the true tail, and commit all winners before the next color.
        scores = (
            torch.cat(
                [
                    self.score(gpu[i : i + 64], channel, vals[i : i + 64])
                    for i in range(0, len(q), 64)
                ]
            )
            .cpu()
            .numpy()
        )
        need(np.isfinite(scores[valid]).all(), "Nonfinite LP10 local objective")
        change = scores - scores[:, 0, None] + ETA * (bits - bits[:, 0, None])
        change[~valid] = np.inf
        index = np.arange(len(q))
        winner = change.argmin(axis=1)
        winner = np.where(change[index, winner] < 0, winner, 0)
        self.z[0, channel, gpu[:, 0], gpu[:, 1], gpu[:, 2]] = torch.as_tensor(
            values[index, winner], device=self.z.device
        )
        return candidates[index, winner].astype(np.int32)


@torch.inference_mode()
def refine(q, target, decisions, freq, profile, decoder, source, first, mask, *, device):
    """Perform exactly one lexicographic channel/color sweep and global re-evaluation."""
    m, j, b = decisions
    coords = np.stack(np.nonzero(target), axis=1).astype(np.int64)
    residue = coords % 5
    code = residue[:, 0] * 25 + residue[:, 1] * 5 + residue[:, 2]
    colors = [np.flatnonzero(code == k) for k in range(125)]
    initial = q[8:, target].copy()

    def evaluate():
        image = final_correction(first, q, profile, decoder, mask, device)
        sse = float(
            np.square(image.astype(np.float64) - source.astype(np.float64)).sum(
                dtype=np.float64
            )
        )
        # One reduction over the same C-order FP64 costs, before and after the sweep.
        bits = math.fsum(_information(q[8:, target], m, j, b, freq).flat)
        need(math.isfinite(sse + ETA * bits), "Nonfinite LP10 objective")
        return sse + ETA * bits, image, sse, bits

    before, base, sse0, bits0 = evaluate()
    local = _Local(decoder, profile.decode(q[None]), source, first, mask, device)
    for rel in range(8):
        for selected in colors:
            if not len(selected):
                continue
            xyz = coords[selected]
            q[(rel + 8, *xyz.T)] = local.choose(
                xyz,
                rel + 8,
                initial[rel, selected],
                m[rel, selected],
                j[rel, selected],
                b[rel, selected],
                freq,
                profile,
            )
    del local
    after, proposed, sse, bits = evaluate()
    changed = int((q[8:, target] != initial).sum())
    accepted = after < before
    if not accepted:
        q[8:, target] = initial
    return proposed if accepted else base, {
        "eta": ETA,
        "colors": 1000,
        "visited": 8 * len(coords),
        "proposed_changes": changed,
        "accepted": accepted,
        "initial_sse": sse0,
        "initial_bits": bits0,
        "proposal_sse": sse,
        "proposal_bits": bits,
        "initial_image": digest(base),
    }
