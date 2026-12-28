# Test the codec and components

## Installed PC96 package

Follow the [Linux installation](QUICKSTART.md) first. With the environment activated, these CPU checks cover native rANS escape distances and consumption, support framing, hard grouping, fractional bins, wrapper bounds and patient weighting.

~~~bash
python -m unittest discover -s tests -p test_pc96.py -v
~~~

Use the [standalone synthetic receiver](QUICKSTART.md#check-the-receiver-alone) to test the L4 numerics and the complete round trip to check the encoder. Small CPU tests alone do not exercise whole-volume analysis or LP10. The [format notes](METHOD.md#pc96-public-v1-stream) describe the checks at the transport boundary. The older requirements-observed.txt is a historical record. The full installation uses [requirements-l4.txt](../requirements-l4.txt).

## Original CPU components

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
