# HiReMRI

**Hierarchical Residual MRI Compression** is a lossy codec for four aligned brain MRI contrasts. One shared 3D base represents the examination. Two residual branches correct the reconstruction on successively finer grids. The manuscript *HiReMRI: A Hierarchical Residual Codec for Four-Contrast Brain MRI* is in preparation.

This software release contains the encoder’s array preprocessing, the SIDE4 and SIDE2 residual-transform definitions and their phase mapping, selected CNN/hyperprior and entropy components, and a scalar rANS encoder and decoder. The evaluated paper configuration uses **PC96_ANALYSIS_C at optimizer update 96, original C0 synthesis and LP10 at unity**. [Method and component map](docs/METHOD.md)

## Run the scalar codec

From the directory containing this README, run the following commands with Python 3.11 or later. They use the standard library and take no MRI input.

```console
python -I -S -B examples/rans_roundtrip.py 0 1 1 0 2 -1
python -I -S -B scripts/inspect_release.py --check
```

The first command encodes the six integers and checks that the decoder recovers them in order. The second checks the component paths and packaged codec records. [Quickstart and expected output](docs/QUICKSTART.md)

## Work with the components

- The component tests exercise scalar coding and the packaged reference record. Optional NumPy and CPU PyTorch tests exercise reversible array preprocessing, phase order and residual tensor shapes. [Developer guide](docs/DEVELOPER_GUIDE.md) · [Test source](tests/test_release_components.py)
- Full MRI encoding and decoding in a separate receiver process require privately provisioned workers, verified weights, receiver assets, admission records and a pinned runtime. The asset example describes the prerequisites. [Asset categories](configs/assets.example.json) · [Observed dependencies](requirements-observed.txt)

## License and software citation

The project’s contributions are licensed under the Apache License, Version 2.0. Readers obtain numerical libraries under their respective licenses. [License](LICENSE)

*HiReMRI (Hierarchical Residual MRI Compression): Source Components*. Version 0.1.0 [software]. [Versioned GitHub Release](https://github.com/AliSajedifar/HiReMRI/releases/tag/v0.1.0)
