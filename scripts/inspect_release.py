"""Inspect the component paths and codec records in this release."""

import argparse
import json
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
COMPONENTS = {
    "input normalization": "src/bimamba_codec/data/normalization.py",
    "axis mapping and padding": "src/bimamba_codec/data/spatial.py",
    "CNN hyperprior": "src/bimamba_codec/models/cnn_hyperprior.py",
    "SIDE4 residual transform": "src/side4_pilot/core.py",
    "SIDE2 residual transform": "src/side2_detail200/core.py",
    "phase mapping": "src/clarity1/model.py",
    "scalar encoder": "src/bimamba_codec/codec/rans.py",
    "scalar decoder": "src/bimamba_codec/codec/rans_decoder.py",
}
RECORDS = {
    "policy": "bimamba-phase3b-adopted-policy-v1",
    "reference": "bimamba-phase3b-exact-reference-v1",
}


def inspect():
    for path in COMPONENTS.values():
        if not (ROOT / path).is_file():
            raise ValueError(f"Missing component: {path}")
    identifiers = {}
    for name, expected in RECORDS.items():
        path = ROOT / "src" / "bimamba_codec" / "codec" / f"{name}.json"
        identifier = json.loads(path.read_text(encoding="utf-8"))["abi"]
        if identifier != expected:
            raise ValueError(f"Unexpected {name} record identifier")
        identifiers[name] = identifier
    return {"components": COMPONENTS, "records": identifiers}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    modes = parser.add_mutually_exclusive_group()
    modes.add_argument("--check", action="store_true", help="check the packaged files")
    modes.add_argument("--json", action="store_true", help="print the component map as JSON")
    args = parser.parse_args()
    record = inspect()
    if args.check:
        print("PASS: component files and codec records are present.")
    elif args.json:
        print(json.dumps(record, indent=2))
    else:
        for name, path in record["components"].items():
            print(f"{name}: {path}")


if __name__ == "__main__":
    main()
