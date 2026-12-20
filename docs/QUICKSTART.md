# Run the HiReMRI examples

## Load the pretrained PC96 weights

Follow the [CPU setup instructions](https://huggingface.co/MaxiWb/HiReMRI-PC96#load-the-weights) in a fresh directory on Linux x86-64 with Python 3.12. The commands check out the tested source revision, install the dependencies and verify the [downloaded weights, configuration and example](https://huggingface.co/MaxiWb/HiReMRI-PC96/tree/05db64b16fa8fbd027ca8316c71d8eafcdc2b8c3) against their SHA-256 checksums.

A successful run prints `Strictly loaded head, parent, side2, side4` followed by the shapes and mean absolute values of eight outputs. The example uses synthetic inputs and produces no compressed file. See [full codec requirements](METHOD.md#full-codec-requirements) for the additional software and assets needed to encode MRI examinations.

## Run the integer example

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
