"""Generate and score a synthetic PC96 input. No patient data or model code.

    python pc96_reference_case.py make ex/source
    # Run the real encoder and an independent decoder before scoring.
    python pc96_reference_case.py score ex/restored ex/stream.bin

Use Python 3.11+, NumPy and nibabel. Scoring also uses SciPy.
A decoded quartet should be named t1n.nii.gz, t1c.nii.gz, t2w.nii.gz,
t2f.nii.gz, optionally with one common prefix ending in a hyphen.
This offline scorer regenerates the source, without passing it to a decoder.
It measures outputs. It does not validate the contents of a compressed stream.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
from pathlib import Path

import nibabel as nib
import numpy as np

ROLES = ("t1n", "t1c", "t2w", "t2f")
SHAPE = (240, 240, 155)
AFFINE = np.array([[-1, 0, 0, 119], [0, -1, 0, 129],
                   [0, 0, 1, -72], [0, 0, 0, 1]], dtype=np.float64)
CASE = "phantom-v1"


def voxels(c: int) -> np.ndarray:
    """Construct a deterministic, asymmetric ellipsoid phantom in XYZ order.

    Integer arithmetic keeps the voxel pattern independent of a random number
    generator, BLAS implementation or platform trigonometric library.
    """
    x = np.arange(-117, 123, dtype=np.int32)[:, None]
    y = np.arange(-122, 118, dtype=np.int32)[None, :]
    out = np.zeros(SHAPE, dtype="<f4")
    # Four responses to common structures, with different intensity scales.
    shell, core, cavity, insert = ((385, 540, 102, 424), (559, 707, 145, 1040),
                                  (840, 622, 1272, 1104), (505, 414, 69, 825))[c]
    for k in range(SHAPE[2]):
        z = k - 75
        u = x + (z + y) // 13
        v = y - z // 15
        radius = 15*u*u + 10*v*v + 21*z*z
        body = radius < 76500 + (x*7 - y*3 + z*11) % 529
        level = np.where(radius < 43750, core, shell)
        pools = (4*(np.abs(u + 3)-13)**2 + (v+4)**2 + 3*(z-2)**2 < 345)
        level = np.where(pools, cavity, level)
        focus = 2*(u-31)**2 + (v-17)**2 + 3*(z+6)**2
        level = np.where(focus < 372, insert, level)
        level = np.where(focus < 52, 2*insert, level)
        texture = (x*13 + y*17 + z*23 + c*19 + x*y + y*z) % 19 - 9
        response = level + (x + 2*y + 3*z)//6 + texture
        # The union differs from each individual nonzero mask.
        gap = (x + 23 - 13*c)**2 + (y - 30)**2 + (z - 9)**2 < 31
        out[:, :, k] = np.where(body & ~gap, response, 0)
    return out


def digest(a):
    return hashlib.sha256(np.ascontiguousarray(a, dtype="<f4").tobytes()).hexdigest()


def source_image(c):
    obj = nib.Nifti1Image(voxels(c), AFFINE)
    obj.set_qform(AFFINE, code=1)
    obj.set_sform(AFFINE, code=1)
    obj.header.set_xyzt_units("mm")
    obj.header.set_slope_inter(1.0, 0.0)
    return obj


def read_volume(path):
    img = nib.load(str(path))
    if img.shape != SHAPE or img.get_data_dtype().newbyteorder("<") != np.dtype("<f4"):
        raise ValueError(f"{path.name} requires native XYZ shape {SHAPE} and float32")
    if (not np.array_equal(img.affine, AFFINE) or int(img.header["xyzt_units"]) != 2 or
            tuple(img.header.get_zooms()) != (1.0, 1.0, 1.0)):
        raise ValueError(f"{path.name} has different physical geometry or units")
    for get in (img.get_qform, img.get_sform):
        matrix, code = get(coded=True)
        if int(code) != 1 or not np.array_equal(matrix, AFFINE):
            raise ValueError(f"{path.name} has a different spatial transform")
    a = np.asarray(img.dataobj, dtype="<f4", order="C")
    if not np.isfinite(a).all():
        raise ValueError(f"{path.name} has nonfinite effective values")
    return a


def make(folder):
    folder.mkdir(parents=True, exist_ok=True)
    names = [folder / f"{CASE}-{role}.nii.gz" for role in ROLES]
    if any(p.exists() or p.is_symlink() for p in names):
        raise FileExistsError("Use a new folder for the synthetic quartet.")
    ref = {}
    for c, path in enumerate(names):
        image = source_image(c)
        nib.save(image, str(path))
        a = read_volume(path)
        if digest(a) != digest(image.dataobj):
            raise ValueError("Synthetic NIfTI round trip changed its voxel array.")
        ref[ROLES[c]] = digest(a)
    return {"case": CASE, "shape_xyz": SHAPE, "order": ROLES,
            "source_f32le_xyz_c_sha256": ref}


def ssim_map(x, y):
    from scipy.ndimage import convolve1d
    positions = np.arange(-5, 6, dtype=np.float64)
    kernel = np.exp(-0.5 * (positions / 1.5)**2)
    kernel /= kernel.sum()

    def blur(a):
        for axis in range(3):
            a = convolve1d(a, kernel, axis=axis, mode="mirror", output=np.float64)
        return a

    mx, my = blur(x), blur(y)
    varx = blur(x*x) - mx*mx
    vary = blur(y*y) - my*my
    cov = blur(x*y) - mx*my
    return ((2*mx*my + 0.0001) * (2*cov + 0.0009)
            / ((mx*mx + my*my + 0.0001) * (varx + vary + 0.0009)))


def summary(mse, ssim):
    return {"mse": mse, "psnr_db": -10*math.log10(mse) if mse else None,
            "zero_mse": mse == 0, "ssim": ssim}


def measure(xyz, recon, support):
    s = np.float32(np.quantile(np.abs(xyz[xyz != 0].astype(np.float64)), 0.995,
                               method="linear"))
    x, y = [np.ascontiguousarray((a/s).transpose(2, 1, 0), dtype=np.float64)
            for a in (xyz, recon)]
    err = np.square(x-y)
    smap = ssim_map(x, y)
    return {"scale": float(s), "source_f32le_xyz_c_sha256": digest(xyz),
            "restored_f32le_xyz_c_sha256": digest(recon),
            "full": summary(float(err.mean()), float(smap.mean())),
            "support": summary(float(err[support].mean()), float(smap[support].mean()))}


def score(folder, stream):
    file_bytes = stream.stat().st_size
    if not stream.is_file() or file_bytes == 0:
        raise ValueError("The complete stream must be a nonempty regular file.")
    support = np.zeros(SHAPE, dtype=bool)
    for c in range(4):
        support |= voxels(c) != 0
    mask = np.ascontiguousarray(support.transpose(2, 1, 0))
    parts = {}
    prefix = None
    for c, role in enumerate(ROLES):
        suffix = role + ".nii.gz"
        names = [p for p in folder.iterdir()
                 if p.is_file() and (p.name == suffix or p.name.endswith("-" + suffix))]
        if len(names) != 1:
            raise ValueError(f"Expected one decoded {role} volume in the output directory.")
        path = names[0]
        if prefix is None:
            prefix = path.name[:-len(suffix)]
        if path.name != prefix + suffix:
            raise ValueError("Decoded quartet has inconsistent file prefixes.")
        restored = read_volume(path)
        if np.any(restored[~support] != 0.0):
            raise ValueError(f"{role} has nonzero values outside the source union.")
        parts[role] = measure(voxels(c), restored, mask)
    with stream.open("rb") as f:
        checksum = hashlib.file_digest(f, "sha256").hexdigest()
    n = math.prod(SHAPE)*len(ROLES)
    answer = {"case": CASE, "shape_xyz": SHAPE, "support_voxels": int(mask.sum()),
              "complete_bytes": file_bytes, "stream_sha256": checksum,
              "original_scalars": n, "bits_per_scalar": 8*file_bytes/n, "channels": parts}
    for area in ("full", "support"):
        answer[area] = summary(*(math.fsum(item[area][key] for item in parts.values())/4
                                 for key in ("mse","ssim")))
    return answer


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    sub = cli.add_subparsers(dest="action", required=True)
    sub.add_parser("make").add_argument("folder", type=Path)
    read = sub.add_parser("score")
    read.add_argument("folder", type=Path)
    read.add_argument("stream", type=Path)
    args = cli.parse_args()
    result = make(args.folder) if args.action == "make" else score(args.folder, args.stream)
    print(json.dumps(result, indent=2, allow_nan=False))
