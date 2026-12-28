"""Verify the synthetic unity stream and reopened quartet in the locked runtime."""

import argparse
import hashlib
import json
import math
from pathlib import Path

from pc96_reference_case import AFFINE, score


def compare(actual, expected, path="score"):
    if isinstance(expected, dict):
        if not isinstance(actual, dict) or actual.keys() != expected.keys():
            raise ValueError(f"{path} has different fields")
        for key in expected:
            compare(actual[key], expected[key], f"{path}.{key}")
    elif isinstance(expected, float):
        if not isinstance(actual, float) or not math.isclose(
            actual, expected, rel_tol=0, abs_tol=1e-12
        ):
            raise ValueError(f"{path} differs")
    elif actual != expected or type(actual) is not type(expected):
        raise ValueError(f"{path} differs")


def verify(restored, stream):
    reference = json.loads(Path(__file__).with_name("phantom-v1.json").read_bytes())
    geometry = {
        "affine": AFFINE.tolist(),
        "spacing_mm": [1, 1, 1],
        "xyzt_units": 2,
        "qform": AFFINE.tolist(),
        "qform_code": 1,
        "sform": AFFINE.tolist(),
        "sform_code": 1,
    }
    compare(geometry, reference["geometry"], "geometry")
    expected = reference["score"]
    if stream.stat().st_size != expected["complete_bytes"]:
        raise ValueError("Unexpected unity file length")
    with stream.open("rb") as f:
        if hashlib.file_digest(f, "sha256").hexdigest() != expected["stream_sha256"]:
            raise ValueError("Unexpected unity stream SHA-256")
    # The independent scorer reopens all files, checks geometry and regenerates
    # the deterministic source. The receiver has already exited at this point.
    result = json.loads(json.dumps(score(restored, stream), allow_nan=False))
    compare(result, expected)
    return {"verified": True, **result}


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("restored", type=Path)
    cli.add_argument("stream", type=Path)
    args = cli.parse_args()
    print(json.dumps(verify(args.restored, args.stream), indent=2, allow_nan=False))
