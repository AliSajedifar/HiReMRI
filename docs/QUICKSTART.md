# Run the integer example

Download the versioned source-components ZIP from the release, extract it, and open a terminal in the folder containing `README.md`. Python 3.11 or later is sufficient. The following commands run on CPU and keep the encoded and decoded buffers in memory.

```console
python -I -S -B examples/rans_roundtrip.py 0 1 1 0 2 -1
```

Expected output:

```text
Recovered: 0 1 1 0 2 -1
Payload: 5 bytes; tails: 8 bytes; escapes: 2
```

The example uses a fixed synthetic cumulative frequency table. Its first two bins code 0 and 1 directly. Each other symbol uses an escape and a four-byte tail. The program compares the decoded sequence with its input before printing the output. Try your own sequence of one or more signed 32-bit integers:

```console
python -I -S -B examples/rans_roundtrip.py 7 -3 0
```

This input recovers `7 -3 0` with two escapes. The example takes integer arguments. Give a whole number for each symbol.

## Inspect the release

```console
python -I -S -B scripts/inspect_release.py --check
python -I -S -B scripts/inspect_release.py
python -I -S -B scripts/inspect_release.py --json
```

The check reports that component files and codec records are present. The default display lists source paths, and the JSON option returns the same component map with the packaged record identifiers. [Inspector](../scripts/inspect_release.py) · [Optional CPU checks](DEVELOPER_GUIDE.md)
