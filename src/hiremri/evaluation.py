"""Reopen native files for independent distortion and complete-byte rate measurement."""

import hashlib
import json
import math
from collections import defaultdict

import numpy as np
from scipy.ndimage import convolve1d

from bimamba_codec.data.normalization import normalize_modalities_xyz

from .common import ROLES, SCALARS, XYZ, digest, need
from .volumes import read_quartet


def _mean(values):
    return math.fsum(values) / len(values)


def _summary(mse, ssim):
    need(
        math.isfinite(mse) and mse >= 0 and math.isfinite(ssim),
        "Invalid reconstruction metrics",
    )
    return {
        "mse": mse,
        "psnr_db": -10 * math.log10(mse) if mse else None,
        "zero_mse": mse == 0,
        "ssim": ssim,
    }


def _ssim(x, y):
    # One map on the native unpadded grid. Support selects centers after filtering.
    coordinate = np.arange(-5, 6, dtype=np.float64)
    kernel = np.exp(-0.5 * (coordinate / 1.5) ** 2)
    kernel /= kernel.sum()

    def blur(a):
        for axis in range(3):
            a = convolve1d(a, kernel, axis=axis, mode="mirror", output=np.float64)
        return a

    mx, my = blur(x), blur(y)
    vx = blur(x * x) - mx * mx
    vy = blur(y * y) - my * my
    cov = blur(x * y) - mx * my
    return (
        (2 * mx * my + 0.0001)
        * (2 * cov + 0.0009)
        / ((mx * mx + my * my + 0.0001) * (vx + vy + 0.0009))
    )


def _channel(a, b, scale, mask):
    x, y = [
        np.ascontiguousarray(
            np.divide(v, scale, dtype=np.float32).transpose(2, 1, 0), dtype=np.float64
        )
        for v in (a, b)
    ]
    mse = np.square(x - y)
    ssim = _ssim(x, y)
    return {
        "scale": float(scale),
        "source_f32le_xyz_c_sha256": digest(a),
        "restored_f32le_xyz_c_sha256": digest(b),
        "full": _summary(float(mse.mean()), float(ssim.mean())),
        "support": _summary(float(mse[mask].mean()), float(ssim[mask].mean())),
    }


def score(paths, restored, stream):
    need(
        stream.is_file() and stream.stat().st_size > 0,
        "A complete file is required for rate",
    )
    size = stream.stat().st_size
    with stream.open("rb") as f:
        checksum = hashlib.file_digest(f, "sha256").hexdigest()
    original, source_geometry = read_quartet(paths)
    recon, output_geometry = read_quartet([restored / (r + ".nii.gz") for r in ROLES])
    need(
        source_geometry == output_geometry,
        "File geometry differs from the original quartet",
    )
    scales = np.asarray(normalize_modalities_xyz(original).metadata.scales, dtype="<f4")
    union = np.logical_or.reduce([v != 0 for v in original])
    mask = np.ascontiguousarray(union.transpose(2, 1, 0))
    channels = {
        role: _channel(a, b, scale, mask)
        for role, a, b, scale in zip(ROLES, original, recon, scales, strict=True)
    }
    result = {
        "shape_xyz": list(XYZ),
        "support_voxels": int(mask.sum()),
        "complete_bytes": size,
        "stream_sha256": checksum,
        "original_scalars": SCALARS,
        "bits_per_scalar": 8 * size / SCALARS,
        "channels": channels,
    }
    for domain in ("full", "support"):
        result[domain] = _summary(
            *[_mean([x[domain][k] for x in channels.values()]) for k in ("mse", "ssim")]
        )
    return result


def aggregate(rows):
    """First reduce visits within each person, then give patients equal weight."""
    need(len(rows) > 0, "Empty evaluation")
    grouped = defaultdict(list)
    for person, metrics in rows:
        grouped[person].append(metrics)
    size = sum(x["complete_bytes"] for _, x in rows)
    result = {
        "examinations": len(rows),
        "patients": len(grouped),
        "complete_bytes": size,
        "original_scalars": len(rows) * SCALARS,
        "bits_per_scalar": 8 * size / (len(rows) * SCALARS),
    }
    for domain in ("full", "support"):
        patients = []
        for visits in grouped.values():
            mse = _mean(
                [
                    _mean([v["channels"][r][domain]["mse"] for v in visits])
                    for r in ROLES
                ]
            )
            ssim = _mean([v[domain]["ssim"] for v in visits])
            patients.append(_summary(mse, ssim))
        zeros = sum(p["zero_mse"] for p in patients)
        result[domain] = {
            "mean_patient_mse": _mean([p["mse"] for p in patients]),
            "mean_patient_psnr_db": None
            if zeros
            else _mean([p["psnr_db"] for p in patients]),
            "patients_with_zero_mse": zeros,
            "mean_patient_ssim": _mean([p["ssim"] for p in patients]),
        }
    return result


def evaluate(manifest):
    obj = json.loads(manifest.read_bytes())
    need(
        type(obj) is dict
        and set(obj) == {"examinations"}
        and type(obj["examinations"]) is list,
        "Expected a JSON examinations array",
    )
    rows = []
    used = set()
    for entry in obj["examinations"]:
        fields = {"patient", "stream", "restored", *ROLES}
        need(
            type(entry) is dict
            and set(entry) == fields
            and all(type(v) is str and v.strip() for v in entry.values()),
            "Invalid visit entry",
        )
        root = manifest.parent
        stream = root / entry["stream"]
        need(stream.resolve() not in used, "Duplicate stream path")
        used.add(stream.resolve())
        rows.append(
            (
                entry["patient"],
                score(
                    [root / entry[r] for r in ROLES], root / entry["restored"], stream
                ),
            )
        )
    return aggregate(rows)
