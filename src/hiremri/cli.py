"""Command-line entry points. The receiver never imports the encoder or scorer."""

import argparse
import json
import sys
from pathlib import Path

from bimamba_codec.data.types import DataFoundationError

from . import __version__, decode, encode, evaluate, score
from .common import FACTORS, OFFSET_POLICIES, ROLES, PC96Error


def _path(value):
    if not value.strip():
        raise argparse.ArgumentTypeError("Expected a nonempty path")
    return Path(value)


class _Once(argparse.Action):
    def __call__(self, parser, namespace, values, option_string=None):
        if hasattr(namespace, self.dest):
            parser.exit(2, f"{parser.prog}: supply {self.option_strings[0]} only once\n")
        setattr(namespace, self.dest, values)


class _Parser(argparse.ArgumentParser):
    def __init__(self, *args, **kwargs):
        super().__init__(*args, allow_abbrev=False, exit_on_error=False, **kwargs)
        self.hints = {}

    def option(self, name, **kwargs):
        # Omitted values take their defaults from the corresponding Python API.
        option = self.add_argument(name, action=_Once, default=argparse.SUPPRESS, **kwargs)
        if option.choices:
            choices = ", ".join(map(str, option.choices))
            self.hints[name] = f"{name} requires one of {choices}"
        elif option.type is _path:
            self.hints[name] = f"{name} requires a nonempty path"

    def parse_known_args(self, args=None, namespace=None):
        try:
            return super().parse_known_args(args, namespace)
        except argparse.ArgumentError as error:
            # Use only the registered name and static choices, never the supplied value.
            hint = self.hints.get(
                error.argument_name, "Check the command and options above"
            )
            super().error(hint)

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
        description=(
            "Use a rate file separate from all eight images. Match both local "
            "results to include the encoder's declared offset policy and choice."
        ),
    )
    batch = actions.add_parser(
        "evaluate",
        help="Aggregate local examinations by patient",
        description=(
            "Aggregate standalone visits or matched visits at one factor. "
            "Report policy counts by examination."
        ),
    )
    batch.option(
        "--manifest",
        type=_path,
        required=True,
        help="Local examinations JSON. Include both record paths per row for matching",
    )
    for command in (enc, dec):
        command.option("--assets", type=_path, required=True)
    for command in (enc, scoring):
        for role in ROLES:
            command.option("--" + role, type=_path, required=True)
    for command in (fetch, enc, dec):
        command.option("--output", type=_path, required=True)
    dec.option("--input", type=_path, required=True, help="Complete PC96 stream")
    scoring.option(
        "--input", type=_path, required=True, help="Complete compressed file for rate"
    )
    enc.option("--factor", type=float, choices=FACTORS, help="Step factor (default 1.0)")
    enc.option(
        "--offset-policy",
        choices=OFFSET_POLICIES,
        help="Keep the historical threshold (default) or compare complete file sizes",
    )
    scoring.option(
        "--restored", type=_path, required=True, help="Separate decoded directory"
    )
    scoring.option(
        "--encoder-record", type=_path, help="Encode JSON, requires --receiver-record"
    )
    scoring.option(
        "--receiver-record", type=_path, help="Decode JSON, requires --encoder-record"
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
    if ("encoder_record" in args) != ("receiver_record" in args):
        raise PC96Error("Supply both --encoder-record and --receiver-record, or neither")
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
    cli = parser()
    try:
        args = cli.parse_args()
    except argparse.ArgumentError:
        cli.error("Unexpected arguments")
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
