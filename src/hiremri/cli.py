"""Command-line entry points. The receiver never imports the encoder or scorer."""

import argparse
import json
import sys
from pathlib import Path

from bimamba_codec.data.types import DataFoundationError

from . import __version__, decode, encode, evaluate, score
from .common import FACTORS, OFFSET_POLICIES, ROLES, PC96Error


class _Once(argparse.Action):
    def __call__(self, parser, namespace, values, option_string=None):
        if hasattr(namespace, self.dest):
            parser.exit(2, f"{parser.prog}: supply {option_string} only once\n")
        setattr(namespace, self.dest, values)


class _Parser(argparse.ArgumentParser):
    def __init__(self, *args, **kwargs):
        super().__init__(*args, allow_abbrev=False, **kwargs)

    def option(self, name, **kwargs):
        # Omitted values take their defaults from the corresponding Python API.
        self.add_argument(name, action=_Once, default=argparse.SUPPRESS, **kwargs)

    def error(self, message):
        # argparse can include arbitrary input, including a private path, in errors.
        if not message.startswith("the following arguments are required:"):
            message = "Check the command, option names and allowed values above"
        super().error(message)


def parser():
    cli = _Parser(prog="hiremri", description="HiReMRI PC96 research codec")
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
    scoring = actions.add_parser(
        "score",
        help="Compare original and reopened output, charge all file bytes",
        description="Score standalone or match both local JSON results to the files.",
    )
    batch = actions.add_parser(
        "evaluate", help="Aggregate local examinations by patient"
    )
    batch.option(
        "--manifest",
        type=Path,
        required=True,
        help="Local examinations JSON. Include both record paths per row for matching",
    )
    for command in (enc, dec):
        command.option("--assets", type=Path, required=True)
    for command in (enc, scoring):
        for role in ROLES:
            command.option("--" + role, type=Path, required=True)
    for command in (fetch, enc, dec):
        command.option("--output", type=Path, required=True)
    for command in (dec, scoring):
        command.option(
            "--input", type=Path, required=True, help="Complete PC96 stream"
        )
    enc.option("--factor", type=float, choices=FACTORS, help="Step factor (default 1.0)")
    enc.option(
        "--offset-policy",
        choices=OFFSET_POLICIES,
        help="Keep the historical threshold (default) or compare complete file sizes",
    )
    scoring.option(
        "--restored", type=Path, required=True, help="Separate decoded directory"
    )
    scoring.option(
        "--encoder-record", type=Path, help="Encode JSON, requires --receiver-record"
    )
    scoring.option(
        "--receiver-record", type=Path, help="Decode JSON, requires --encoder-record"
    )
    return cli


def run(action, **args):
    if action == "decode":
        return decode(**args)
    if action == "encode":
        return encode(**args)
    if action == "fetch":
        from .assets import fetch

        return fetch(**args)
    if action == "evaluate":
        return evaluate(**args)
    return score(**args)


def _diagnostic(error, action):
    if isinstance(error, (PC96Error, DataFoundationError)):
        return str(error)
    if isinstance(error, ImportError):
        return "Check the installed package and locked dependencies"
    if isinstance(error, OSError):
        if action == "fetch":
            return "Check network access and the asset directory permissions"
        return "Check file access, output permissions and the installed native kernels"
    if action == "decode":
        return "Check the complete stream, assets and qualified runtime"
    if action == "encode":
        return "Check the input quartet, assets and qualified runtime"
    return "Check the input files and installed dependencies"


def main():
    args = parser().parse_args()
    try:
        result = run(**vars(args))
        print(json.dumps(result, indent=2, allow_nan=False))
    except Exception as error:
        reason = _diagnostic(error, args.action)
        print(f"hiremri {args.action} failed: {reason}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
