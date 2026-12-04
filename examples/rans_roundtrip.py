"""Round-trip command-line integers through the shipped scalar rANS codec."""

import argparse
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from bimamba_codec.codec.cdf import Tables
from bimamba_codec.codec.errors import CodecError
from bimamba_codec.codec.limits import Budget
from bimamba_codec.codec.rans import encode
from bimamba_codec.codec.rans_decoder import decode


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("symbols", nargs="+", type=int, help="signed 32-bit integers")
    symbols = parser.parse_args().symbols

    # Row zero codes 0 and 1 directly. The last bin carries escape symbols.
    tables = Tables.checked([[0, 32768, 49152, 65536]], [0], [4], Budget())
    indexes = [0] * len(symbols)
    try:
        encoded = encode(symbols, indexes, tables)
        decoded = decode(encoded.payload, encoded.tails, indexes, tables)
    except CodecError as error:
        parser.error(str(error))

    if decoded.symbols != tuple(symbols):
        raise RuntimeError("Recovered symbols differ from input")

    print("Recovered:", *decoded.symbols)
    print(
        f"Payload: {len(encoded.payload)} bytes; tails: {len(encoded.tails)} bytes; "
        f"escapes: {encoded.escapes}"
    )


if __name__ == "__main__":
    main()
