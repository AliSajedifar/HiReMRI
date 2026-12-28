"""HiReMRI PC96. The codec API loads the numerical runtime on first use."""

from pathlib import Path

__version__ = "0.2.0"


def encode(
    *,
    t1n: Path,
    t1c: Path,
    t2w: Path,
    t2f: Path,
    assets: Path,
    output: Path,
    factor: float = 1.0,
    offset_policy: str = "historical",
) -> dict:
    """Write PC96 and return a local record. Use complete-size to compare packaging."""
    from .encoder import encode_exam

    return encode_exam(
        (t1n, t1c, t2w, t2f),
        Path(assets),
        Path(output),
        factor,
        offset_policy=offset_policy,
    )


def decode(*, input: Path, assets: Path, output: Path) -> dict:
    """Restore into a new or empty directory and return the offline receiver record."""
    from .decoder import decode_exam

    return decode_exam(Path(input), Path(assets), Path(output))


def score(
    *,
    t1n: Path,
    t1c: Path,
    t2w: Path,
    t2f: Path,
    input: Path,
    restored: Path,
    encoder_record: Path | dict | None = None,
    receiver_record: Path | dict | None = None,
) -> dict:
    """Score reopened files, optionally matching both result dictionaries or paths."""
    from .evaluation import score as measure

    return measure(
        (t1n, t1c, t2w, t2f),
        restored,
        input,
        encoder_record=encoder_record,
        receiver_record=receiver_record,
    )


def evaluate(*, manifest: Path) -> dict:
    """Aggregate a local JSON manifest, with paths relative to that file."""
    from .evaluation import evaluate as measure_cohort

    return measure_cohort(manifest)
