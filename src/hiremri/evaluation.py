"""Reopen native files for independent distortion and complete-byte rate measurement."""

import math
import re
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
from scipy.ndimage import convolve1d

from bimamba_codec.data.normalization import modality_scales_xyz
from bimamba_codec.data.types import DataFoundationError

from .common import FACTORS, OFFSET_POLICIES, ROLES, SCALARS, XYZ, PC96Error, need
from .receipts import match, read_json, stream_identity, voxel_hashes
from .volumes import identify_quartet, read_identified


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


def _channel(a, b, scale, mask, source_hash, restored_hash):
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
        "source_f32le_xyz_c_sha256": source_hash,
        "restored_f32le_xyz_c_sha256": restored_hash,
        "full": _summary(float(mse.mean()), float(ssim.mean())),
        "support": _summary(float(mse[mask].mean()), float(ssim[mask].mean())),
    }


class _FileUses:
    """Keep only physical identities and diagnostic locations across examinations."""

    def __init__(self):
        self.files = {}
        self.outputs = {}

    def claim(self, key, kind, index, role=None):
        name = f"{kind} {role}" if role else kind
        previous, label, row = self.files.setdefault(key, (kind, name, index))
        if previous != kind or (kind == "stream" and row != index):
            where = f" in examination {row}" if row != index else ""
            raise PC96Error(f"{name} shares a file with {label}{where}")

    def images(self, paths, restored, index):
        inputs = identify_quartet(paths, "source")
        for key, (role, _) in inputs.items():
            self.claim(key, "source", index, role)
        outputs = identify_quartet([restored / (r + ".nii.gz") for r in ROLES], "restored")
        for key, (role, _) in outputs.items():
            self.claim(key, "restored", index, role)
        first = self.outputs.setdefault(frozenset(outputs), index)
        need(first == index, f"Repeated physical output quartet from examination {first}")
        return inputs, outputs


def score(paths, restored, stream, *, encoder_record=None, receiver_record=None):
    """Measure files alone or supply both results as dictionaries or JSON paths."""
    return _measure(paths, restored, stream, encoder_record, receiver_record, _FileUses(), 1)


def _measure(paths, restored, stream, encoder_record, receiver_record, files, index):
    need(
        (encoder_record is None) == (receiver_record is None),
        "Supply both encoder_record and receiver_record, or neither",
    )
    size, checksum, key = stream_identity(Path(stream))
    files.claim(key, "stream", index)
    inputs, outputs = files.images(paths, Path(restored), index)
    original, spatial = read_identified(inputs, "source")
    recon, _ = read_identified(outputs, "restored", expected=spatial)
    sources, reopened = voxel_hashes(original), voxel_hashes(recon)
    factor = policy = choice = None
    if encoder_record is not None:
        factor, policy, choice = match(
            encoder_record,
            receiver_record,
            size=size,
            checksum=checksum,
            spatial=spatial,
            source=sources,
            restored=reopened,
        )
    scales = modality_scales_xyz(original)
    union = np.logical_or.reduce([v != 0 for v in original])
    mask = np.ascontiguousarray(union.transpose(2, 1, 0))
    channels = {
        role: _channel(a, b, scale, mask, sources[role], reopened[role])
        for role, a, b, scale in zip(ROLES, original, recon, scales, strict=True)
    }
    result = {
        "pairing": "standalone" if factor is None else "matched",
        "factor": factor,
        "offset_policy": policy,
        "offset_choice": choice,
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


def _patient(value):
    return type(value) is str and bool(value) and value == value.strip()


def _group_visits(rows):
    """Keep provenance checks separate from the patient-level estimator."""
    need(len(rows) > 0, "Empty evaluation")
    grouped = defaultdict(list)
    streams, sources = set(), {}
    policies = Counter()
    pairing = rows[0][1].get("pairing", "standalone")
    factor = rows[0][1].get("factor")
    for index, (person, metrics) in enumerate(rows, 1):
        label = f"Examination {index}"
        need(_patient(person), f"{label}: expected a nonempty, unpadded patient key")
        state = metrics.get("pairing", "standalone")
        current = metrics.get("factor")
        need(
            (state == "standalone" and current is None)
            or (
                state == "matched"
                and type(current) in (float, int)
                and current in FACTORS
            ),
            f"{label}: incomplete pairing or invalid factor",
        )
        need(state == pairing, f"{label}: separate standalone and matched visits")
        need(current == factor, f"{label}: use one factor per matched aggregate")
        policy = metrics.get("offset_policy")
        need(
            policy is None or (state == "matched" and policy in OFFSET_POLICIES),
            f"{label}: invalid offset policy for this pairing mode",
        )
        policies[policy if policy is not None else "unknown"] += 1
        channels = metrics["channels"]
        need(set(channels) == set(ROLES), f"{label}: expected four contrasts")
        checksum = metrics.get("stream_sha256")
        field = "source_f32le_xyz_c_sha256"
        hashes = [channels[r].get(field) for r in ROLES]
        if state == "matched":
            evidence = [checksum, *hashes]
            evidence.extend(
                channels[r].get("restored_f32le_xyz_c_sha256") for r in ROLES
            )
            need(
                all(
                    type(h) is str and re.fullmatch("[0-9a-f]{64}", h)
                    for h in evidence
                ),
                f"{label}: incomplete matched measurement",
            )
        # Older callers may supply just the numeric metrics for aggregation.
        if checksum is not None:
            need(checksum not in streams, f"{label}: repeated stream content")
            streams.add(checksum)
        if any(h is not None for h in hashes):
            need(all(type(h) is str for h in hashes), f"{label}: partial source")
            # Relabelling the same four inputs cannot create another visit.
            quartet = tuple(sorted(hashes))
            if quartet in sources:
                need(
                    sources[quartet] == person,
                    f"{label}: conflicting patient keys for one source",
                )
                raise PC96Error(
                    f"{label}: repeated source quartet, score other rates separately"
                )
            sources[quartet] = person
        grouped[person].append(metrics)
    return grouped, pairing, factor, policies


def _policy_state(counts):
    if len(set(counts) - {"unknown"}) > 1:
        return "mixed"
    return "unknown" if "unknown" in counts else "single"


def aggregate(rows):
    """First reduce visits within each person, then give patients equal weight."""
    grouped, pairing, factor, policies = _group_visits(rows)
    size = sum(x["complete_bytes"] for _, x in rows)
    result = {
        "pairing": pairing,
        "factor": factor,
        "offset_policy_state": _policy_state(policies),
        "offset_policy_counts": dict(policies),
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


def _visit(root, entry, files, index):
    paths = (*ROLES, "stream", "restored")
    records = ("encoder_record", "receiver_record")
    need(
        type(entry) is dict and entry.keys() <= {"patient", *paths, *records},
        "Expected patient, stream, restored and all four contrast paths",
    )
    need(
        _patient(entry.get("patient")),
        "Use a nonempty patient key without outer whitespace",
    )
    for field in (*paths, *records):
        if field in paths or field in entry:
            need(
                type(entry.get(field)) is str and entry[field].strip(),
                f"Missing or invalid {field} path",
            )
    return _measure(
        [root / entry[r] for r in ROLES],
        root / entry["restored"],
        root / entry["stream"],
        root / entry["encoder_record"] if "encoder_record" in entry else None,
        root / entry["receiver_record"] if "receiver_record" in entry else None,
        files,
        index,
    )


def evaluate(manifest):
    """Score one private, manifest-relative cohort with a consistent pairing mode."""
    manifest = Path(manifest)
    obj = read_json(manifest, "manifest")
    need(
        type(obj) is dict
        and set(obj) == {"examinations"}
        and type(obj["examinations"]) is list,
        "Expected a JSON examinations array",
    )
    rows = []
    files = _FileUses()
    for index, entry in enumerate(obj["examinations"], 1):
        try:
            metrics = _visit(manifest.parent, entry, files, index)
        except (PC96Error, DataFoundationError) as error:
            raise PC96Error(f"Examination {index}: {error}") from error
        rows.append((entry["patient"], metrics))
    return aggregate(rows)
