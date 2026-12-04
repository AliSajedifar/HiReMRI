# Test the components

From the release root, run:

```console
python -I -S -B tests/test_release_components.py
```

The scalar round trip and reference-record test run with the standard library. The suite reports skips for the NumPy and PyTorch checks when site packages are disabled. To exercise all four tests, use a Python environment containing NumPy and CPU PyTorch and enable its installed packages:

```console
python -I -B tests/test_release_components.py
```

The optional checks were exercised on CPython 3.11.9 with NumPy 1.26.4 and PyTorch 2.9.1+cpu. The NumPy test constructs four synthetic arrays and recovers the original values after normalization, axis conversion, padding and inversion. The PyTorch test checks phase-to-voxel order on CPU integers and propagates residual tensor shapes using meta tensors. [Tests](../tests/test_release_components.py) · [Dependency notes](../requirements-observed.txt)

## Trace a change to the scalar example

The example parses integer arguments, builds a fixed CDF, calls the scalar encoder and passes its payload and tails to the decoder. If you change how the example displays a sequence, keep its equality check before printing success. Exercise both a direct symbol and an escape in the same call. For example, `python -I -S -B examples/rans_roundtrip.py 7 -3 0` should recover the three integers in that order. The scalar unit test independently checks the decoder’s consumption of payload and tail bytes. [Example](../examples/rans_roundtrip.py) · [CDF interface](../src/bimamba_codec/codec/cdf.py)
