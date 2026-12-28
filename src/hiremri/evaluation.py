"""Reopen native files for independent distortion and complete-byte rate measurement."""

import math
from collections import Counter, defaultdict
from contextlib import contextmanager
from numbers import Integral, Real
from pathlib import Path

import numpy as np
from scipy.ndimage import convolve1d

from bimamba_codec.data.normalization import modality_scales_xyz
from bimamba_codec.data.types import DataFoundationError

from .common import FACTORS, OFFSET_POLICIES, ROLES, SCALARS, XYZ, PC96Error, need
from .receipts import is_digest, read_json, read_pair, stream_identity, voxel_hashes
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
        outputs = identify_quartet(
            [restored / (r + ".nii.gz") for r in ROLES], "restored"
        )
        for key, (role, _) in outputs.items():
            self.claim(key, "restored", index, role)
        first = self.outputs.setdefault(frozenset(outputs), index)
        need(first == index, f"Repeated physical output quartet from examination {first}")
        return inputs, outputs


class _Cohort:
    """Admit metadata, stream bytes and source content as each becomes available."""

    def __init__(self):
        self.pairing = self.factor = None
        self.files = _FileUses()
        self.streams = {}
        self.sources = {}

    def profile(self, pairing, factor):
        need(
            (pairing == "standalone" and factor is None)
            or (
                pairing == "matched"
                and type(factor) in (int, float)
                and factor in FACTORS
            ),
            "Incomplete pairing or invalid factor",
        )
        if self.pairing is None:
            self.pairing, self.factor = pairing, factor
        need(pairing == self.pairing, "Separate standalone and matched visits")
        need(factor == self.factor, "Use one factor per matched aggregate")

    def stream(self, checksum, index):
        first = self.streams.setdefault(checksum, index)
        need(first == index, f"Repeated stream content from examination {first}")

    def source(self, identities, person, index):
        # Compare physical (device, inode) pairs and content hashes separately.
        # Sorting ignores role permutations and preserves repeated hash values.
        quartet = tuple(sorted(identities))
        previous, first = self.sources.setdefault(quartet, (person, index))
        need(
            previous == person,
            f"Conflicting patient keys for source from examination {first}",
        )
        need(
            first == index,
            f"Repeated source quartet from examination {first}. Score rates separately",
        )


def score(paths, restored, stream, *, encoder_record=None, receiver_record=None):
    """Measure files alone or supply both results as dictionaries or JSON paths."""
    pair = read_pair(encoder_record, receiver_record)
    return _measure(paths, restored, stream, pair, _Cohort())


def _measure(paths, restored, stream, pair, cohort, *, index=1, person=None):
    inputs, outputs = cohort.files.images(paths, Path(restored), index)
    cohort.source(inputs, person, index)
    size, checksum = stream_identity(
        Path(stream), on_open=lambda key: cohort.files.claim(key, "stream", index)
    )
    if pair is not None:
        pair.check_stream(size, checksum)
    else:
        cohort.stream(checksum, index)

    original, spatial = read_identified(inputs, "source")
    sources = voxel_hashes(original)
    if pair is not None:
        pair.check_source(spatial, sources)
    else:
        cohort.source(sources.values(), person, index)

    recon, _ = read_identified(outputs, "restored", expected=spatial)
    reopened = voxel_hashes(recon)
    if pair is not None:
        pair.check_restored(reopened)

    scales = modality_scales_xyz(original)
    union = np.logical_or.reduce([v != 0 for v in original])
    mask = np.ascontiguousarray(union.transpose(2, 1, 0))
    channels = {
        role: _channel(a, b, scale, mask, sources[role], reopened[role])
        for role, a, b, scale in zip(ROLES, original, recon, scales, strict=True)
    }
    result = {
        "pairing": "standalone" if pair is None else "matched",
        "factor": pair.factor if pair else None,
        "offset_policy": pair.offset_policy if pair else None,
        "offset_choice": pair.offset_choice if pair else None,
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


@contextmanager
def _examination(index):
    try:
        yield
    except (PC96Error, DataFoundationError) as error:
        raise PC96Error(f"Examination {index}: {error}") from error


def _finite(value):
    return isinstance(value, Real) and not isinstance(value, bool) and math.isfinite(value)


def _admit_metrics(cohort, person, metrics, index):
    """Support numeric rows without file evidence and full scores with provenance."""
    need(_patient(person), "Expected a nonempty, unpadded patient key")
    state = metrics.get("pairing", "standalone")
    cohort.profile(state, metrics.get("factor"))
    policy = metrics.get("offset_policy")
    choice = metrics.get("offset_choice")
    need(
        policy is None or (state == "matched" and policy in OFFSET_POLICIES),
        "Invalid offset policy for this pairing mode",
    )
    need(
        choice is None or (state == "matched" and choice in ("zero", "adjusted")),
        "Invalid offset choice for this pairing mode",
    )
    size = metrics.get("complete_bytes")
    need(
        isinstance(size, Integral) and not isinstance(size, bool) and size > 0,
        "Expected a positive complete byte count",
    )
    channels = metrics["channels"]
    need(set(channels) == set(ROLES), "Expected four contrasts")
    for domain in ("full", "support"):
        need(_finite(metrics[domain]["ssim"]), f"Invalid {domain} SSIM")
        for role in ROLES:
            mse = channels[role][domain]["mse"]
            need(_finite(mse) and mse >= 0, f"Invalid {domain} MSE for {role}")

    checksum = metrics.get("stream_sha256")
    hashes = [channels[r].get("source_f32le_xyz_c_sha256") for r in ROLES]
    if state == "matched":
        evidence = [checksum, *hashes]
        evidence.extend(channels[r].get("restored_f32le_xyz_c_sha256") for r in ROLES)
        need(all(map(is_digest, evidence)), "Incomplete matched measurement")
    if checksum is not None:
        need(type(checksum) is str, "Invalid stream checksum")
        cohort.stream(checksum, index)
    if any(h is not None for h in hashes):
        need(all(type(h) is str for h in hashes), "Partial source quartet")
        cohort.source(hashes, person, index)


def aggregate(rows):
    """Aggregate already measured rows, including legacy numeric-only results."""
    cohort = _Cohort()
    for index, (person, metrics) in enumerate(rows, 1):
        with _examination(index):
            try:
                _admit_metrics(cohort, person, metrics, index)
            except (KeyError, TypeError, AttributeError, OverflowError) as error:
                raise PC96Error("Missing or invalid measurement fields") from error
    return _summarize(rows, cohort)


def _policy_state(counts):
    if len(set(counts) - {"unknown"}) > 1:
        return "mixed"
    return "unknown" if "unknown" in counts else "single"


def _summarize(rows, cohort):
    """First reduce visits within each person, then give patients equal weight."""
    need(len(rows) > 0, "Empty evaluation")
    grouped = defaultdict(list)
    policies = Counter()
    for person, metrics in rows:
        grouped[person].append(metrics)
        policies[metrics.get("offset_policy") or "unknown"] += 1
    size = sum(int(x["complete_bytes"]) for _, x in rows)
    result = {
        "pairing": cohort.pairing,
        "factor": cohort.factor,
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


def _validate_entry(entry):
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
    need(
        ("encoder_record" in entry) == ("receiver_record" in entry),
        "Supply both encoder_record and receiver_record, or neither",
    )
    for field in (*paths, *records):
        if field in paths or field in entry:
            need(
                type(entry.get(field)) is str and entry[field].strip(),
                f"Missing or invalid {field} path",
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
    root = manifest.parent
    entries = obj["examinations"]
    for index, entry in enumerate(entries, 1):
        with _examination(index):
            _validate_entry(entry)
            need(
                ("encoder_record" in entry) == ("encoder_record" in entries[0]),
                "Separate standalone and matched visits",
            )

    # Check small local declarations first. Retain no traces or image arrays.
    cohort = _Cohort()
    pairs = []
    for index, entry in enumerate(entries, 1):
        with _examination(index):
            if "encoder_record" in entry:
                pair = read_pair(
                    root / entry["encoder_record"], root / entry["receiver_record"]
                )
                cohort.profile("matched", pair.factor)
                # The actual stream and source must still match each declaration.
                cohort.stream(pair.sha256, index)
                cohort.source(pair.source_voxels.values(), entry["patient"], index)
            else:
                pair = None
                cohort.profile("standalone", None)
            pairs.append(pair)

    rows = []
    for index, (entry, pair) in enumerate(zip(entries, pairs, strict=True), 1):
        with _examination(index):
            metrics = _measure(
                [root / entry[r] for r in ROLES],
                root / entry["restored"],
                root / entry["stream"],
                pair,
                cohort,
                index=index,
                person=entry["patient"],
            )
            rows.append((entry["patient"], metrics))
    return _summarize(rows, cohort)
