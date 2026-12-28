"""Restricted, explicit NIfTI-1 adapter. No identifiers or text fields in streams."""

import gzip
import re
import stat
import tempfile
from pathlib import Path

import nibabel as nib
import numpy as np

from bimamba_codec.data.normalization import normalize_modalities_xyz

from .common import DHW, ROLES, XYZ, PC96Error, canonical, file_identity, need
from .receipts import voxel_hashes

# Save the actual FP32 header fields instead of refitting quaternions on export.
_FIELDS = (
    "quatern_b",
    "quatern_c",
    "quatern_d",
    "qoffset_x",
    "qoffset_y",
    "qoffset_z",
    "srow_x",
    "srow_y",
    "srow_z",
)


def geometry(header):
    values = np.concatenate(
        [header["pixdim"][:4], *[header[k].reshape(-1) for k in _FIELDS]]
    )
    return {
        "xyzt_units": int(header["xyzt_units"]),
        "qform_code": int(header["qform_code"]),
        "sform_code": int(header["sform_code"]),
        "spatial_f32le_hex": values.astype("<f4").tobytes().hex(),
    }


def _header(record):
    need(
        type(record) is dict
        and {"qform_code", "sform_code", "xyzt_units", "spatial_f32le_hex"}
        <= record.keys()
        and all(
            type(record[k]) is int and record[k] in range(6)
            for k in ("qform_code", "sform_code")
        )
        and (record["qform_code"] or record["sform_code"]),
        "At least one valid coded spatial transform is required",
    )
    units = record["xyzt_units"]
    need(
        type(units) is int and units in (2, 10, 18, 26, 34, 42, 50),
        "Expected NIfTI millimetres and valid units",
    )
    encoded = record["spatial_f32le_hex"]
    need(
        type(encoded) is str and re.fullmatch("[0-9a-f]{176}", encoded),
        "Invalid NIfTI spatial field encoding",
    )
    values = np.frombuffer(bytes.fromhex(encoded), "<f4")
    need(
        len(values) == 22
        and np.isfinite(values).all()
        and values[0] in (-1, 1)
        and (values[1:4] > 0).all(),
        "Invalid NIfTI spacing or transform values",
    )
    h = nib.Nifti1Header(endianness="<")
    h.set_data_shape(XYZ)
    h.set_data_dtype("<f4")
    h.set_slope_inter(1.0, 0.0)
    for k in ("qform_code", "sform_code", "xyzt_units"):
        h[k] = record[k]
    h["pixdim"][:4] = values[:4]
    i = 4
    for name in _FIELDS:
        n = h[name].size
        h[name] = values[i : i + n].reshape(h[name].shape)
        i += n
    need(canonical(geometry(h)) == canonical(record), "Unexpected spatial fields")
    for name, get in (("qform", h.get_qform), ("sform", h.get_sform)):
        try:
            affine, code = get(coded=True)
        except ValueError as error:
            # A finite quaternion can still be outside the unit sphere.
            raise PC96Error(f"Invalid coded NIfTI {name}") from error
        if code:
            need(
                np.isfinite(affine).all()
                and np.linalg.matrix_rank(affine[:3, :3]) == 3,
                "Nonfinite or singular NIfTI transform",
            )
    return h


def headers(records):
    need(
        type(records) is list and len(records) == 4,
        "Expected four NIfTI spatial records",
    )
    result = []
    for role, record in zip(ROLES, records, strict=True):
        try:
            result.append(_header(record))
        except PC96Error as error:
            raise PC96Error(f"Spatial record for {role}: {error}") from error
    first = result[0]
    for role, h in zip(ROLES[1:], result[1:], strict=True):
        need(
            np.allclose(first.get_best_affine(), h.get_best_affine(), rtol=0, atol=1e-5)
            and np.allclose(first.get_zooms(), h.get_zooms(), rtol=0, atol=1e-6),
            f"Expected {role} on the same co-registered millimetre grid as t1n",
        )
    return result


def _read_volume(path):
    opener = gzip.open if path.suffix == ".gz" else open
    with opener(path, "rb") as f:
        raw = nib.Nifti1Header.from_fileobj(f, check=False)
    need(
        raw["magic"] == b"n+1"
        and int(raw["sizeof_hdr"]) == 348
        and raw.get_data_shape() == XYZ
        and raw.get_data_dtype().kind in "iuf",
        "Expected a real, three-dimensional 240 x 240 x 155 NIfTI-1 image",
    )
    slope, intercept = float(raw["scl_slope"]), float(raw["scl_inter"])
    need(
        slope == 0
        or np.isnan(slope)
        or (np.isfinite(slope) and np.isfinite(intercept)),
        "Invalid NIfTI intensity scaling",
    )
    record = geometry(raw)
    h = _header(record)
    obj = nib.load(str(path))
    need(
        type(obj) is nib.Nifti1Image
        and obj.shape == XYZ
        and geometry(obj.header) == record
        and np.array_equal(obj.affine, h.get_best_affine()),
        "Ambiguous or repaired NIfTI geometry",
    )
    volume = np.asarray(obj.dataobj, dtype="<f4", order="C")
    need(np.isfinite(volume).all(), "Nonfinite effective FP32 input")
    return volume, record


def identify_quartet(paths, label):
    """Map physical identities to files in the codec's contrast order."""
    paths = tuple(Path(p) for p in paths)
    need(len(paths) == len(ROLES), f"Expected four {label} NIfTI files")
    identities = {}
    for role, path in zip(ROLES, paths, strict=True):
        try:
            info = path.stat()  # Follow symlinks, including directory aliases.
        except (OSError, ValueError) as error:
            raise PC96Error(f"Cannot access {label} {role}") from error
        need(
            stat.S_ISREG(info.st_mode) and path.name.endswith((".nii", ".nii.gz")),
            f"Expected a single .nii or .nii.gz file for {label} {role}",
        )
        key = file_identity(info)
        need(key not in identities, f"Use a distinct file for {label} {role}")
        identities[key] = (role, path)
    return identities


def read_identified(files, label, *, expected=None):
    """Read an identified quartet, optionally requiring exact per-role geometry."""
    records, arrays = [], []
    for index, (role, path) in enumerate(files.values()):
        try:
            volume, record = _read_volume(path)
        except PC96Error as error:
            raise PC96Error(f"{label} {role}: {error}") from error
        except Exception as error:
            raise PC96Error(f"Cannot read {label} {role} as NIfTI-1") from error
        if expected is not None:
            need(
                record == expected[index],
                f"Restored geometry differs from the source for {role}",
            )
        records.append(record)
        arrays.append(volume)
    headers(records)
    return tuple(arrays), records


def read_quartet(paths, *, label="source"):
    return read_identified(identify_quartet(paths, label), label)


def prepare(paths):
    volumes, records = read_quartet(paths)
    source_voxels = voxel_hashes(volumes)
    norm = normalize_modalities_xyz(volumes)
    mask = np.logical_or.reduce([v != 0 for v in volumes])
    source = np.stack([v.transpose(2, 1, 0) for v in norm.modalities_xyz])
    need(np.isfinite(source).all(), "Nonfinite normalized input")
    scales = np.asarray(norm.metadata.scales, dtype="<f4")
    return (
        np.ascontiguousarray(source),
        np.ascontiguousarray(mask.transpose(2, 1, 0)),
        scales,
        records,
        source_voxels,
    )


def writable(folder):
    need(
        not folder.is_symlink()
        and (not folder.exists() or (folder.is_dir() and not any(folder.iterdir()))),
        "The output directory must be new or empty",
    )


def export(folder, restored, records):
    """Write all four files in a sibling directory and verify effective readback before rename."""
    writable(folder)
    need(
        restored.dtype == np.float32
        and restored.shape == (4, *DHW)
        and np.isfinite(restored).all(),
        "Invalid reconstructed volume",
    )
    folder.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=folder.parent) as temp:
        dest = Path(temp) / "quartet"
        dest.mkdir()
        paths = []
        for role, volume, h in zip(ROLES, restored, headers(records), strict=True):
            path = dest / (role + ".nii.gz")
            xyz = np.ascontiguousarray(volume.transpose(2, 1, 0))
            image = nib.Nifti1Image(xyz, None, header=h)
            image.header.set_slope_inter(1.0, 0.0)
            nib.save(image, str(path))
            paths.append(path)
        arrays, actual = read_quartet(paths, label="restored")
        need(
            actual == records
            and all(
                np.array_equal(a.view("<u4"), v.transpose(2, 1, 0).view("<u4"))
                for a, v in zip(arrays, restored, strict=True)
            ),
            "NIfTI readback differs",
        )
        writable(folder)
        dest.rename(folder)
    return voxel_hashes(arrays)
