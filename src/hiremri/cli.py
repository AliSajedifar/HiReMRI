"""Command-line entry points. The receiver never imports the encoder or scorer."""

import argparse
import json
import sys
from pathlib import Path

from . import __version__
from .common import FACTORS, ROLES


def parser():
    cli = argparse.ArgumentParser(
        prog="hiremri", description="HiReMRI PC96 research codec"
    )
    cli.add_argument("--version", action="version", version=__version__)
    actions = cli.add_subparsers(dest="action", required=True)
    fetch = actions.add_parser(
        "fetch", help="Provision and verify the two pinned public files"
    )
    enc = actions.add_parser(
        "encode", help="Encode one co-registered NIfTI quartet on NVIDIA L4"
    )
    dec = actions.add_parser(
        "decode", help="Decode a complete file offline on NVIDIA L4"
    )
    score = actions.add_parser(
        "score", help="Compare original and reopened output, charge all file bytes"
    )
    batch = actions.add_parser(
        "evaluate", help="Aggregate local examinations by patient"
    )
    batch.add_argument("--manifest", type=Path, required=True)
    for command in (enc, dec):
        command.add_argument("--assets", type=Path, required=True)
    for command in (enc, score):
        for role in ROLES:
            command.add_argument("--" + role, type=Path, required=True)
    for command in (fetch, enc, dec):
        command.add_argument("--output", type=Path, required=True)
    for command in (dec, score):
        command.add_argument(
            "--input", type=Path, required=True, help="Complete PC96 stream"
        )
    enc.add_argument("--factor", type=float, choices=FACTORS, default=1.0)
    score.add_argument("--restored", type=Path, required=True)
    return cli


def run(action, **args):
    if action == "decode":
        from . import decode

        return decode(**args)
    if action == "encode":
        from . import encode

        return encode(**args)
    if action == "fetch":
        from .assets import fetch

        return fetch(**args)
    if action == "evaluate":
        from .evaluation import evaluate

        return evaluate(**args)
    from .evaluation import score

    return score([args[r] for r in ROLES], args["restored"], args["input"])


def main():
    args = parser().parse_args()
    try:
        result = run(**vars(args))
        print(json.dumps(result, indent=2, allow_nan=False))
    except Exception as error:
        print(
            f"hiremri {args.action} failed ({type(error).__name__}): {error}",
            file=sys.stderr,
        )
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
