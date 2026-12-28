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
) -> dict:
    """Write one PC96 examination. Return only technical checks and byte counts."""
    from .encoder import encode_exam

    return encode_exam((t1n, t1c, t2w, t2f), Path(assets), Path(output), factor)


def decode(*, input: Path, assets: Path, output: Path) -> dict:
    """Restore a complete stream into a new or empty directory, offline."""
    from .decoder import decode_exam

    return decode_exam(Path(input), Path(assets), Path(output))
