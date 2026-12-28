# Test the codec and components

## Installed PC96 package

Follow [Install this checkout](QUICKSTART.md#install-this-checkout) to work on the current sources. The pinned release commands and notebook run the release implementation. With the environment activated, these CPU checks cover native rANS escape distances and consumption, support framing, hard grouping, fractional bins, wrapper bounds and patient weighting.

~~~bash
python -m unittest discover -s tests -p test_pc96.py -v
~~~

Use the [standalone synthetic receiver](QUICKSTART.md#check-the-receiver-alone) to test the L4 numerics and the complete round trip to check the encoder. Small CPU tests alone do not exercise whole-volume analysis or LP10. The [format notes](METHOD.md#pc96-public-v1-stream) describe the checks at the transport boundary. The older requirements-observed.txt is a historical record. The full installation uses [requirements-l4.txt](../requirements-l4.txt).

## Retry or rebuild

Run the [installer](../scripts/install.sh) from the checkout root in a fresh host shell with `python3 -m pip` available. Relative targets start at the checkout root. The default is `.venv`. Use a new directory without a final symlink. Both the target and `TMPDIR` must resolve outside `src/`. If provisioning fails or a rebuild reports a missing, old or incompatible marker, leave the environment in place and choose an unused path.

```bash
bash scripts/install.sh local/pc96-next &&
. local/pc96-next/bin/activate &&
hiremri fetch --output weights
```

After installing the locked dependencies, the script records the physical checkout and target paths, CPython version, uv pin and SHA-256 of the installed wheel lock in `.hiremri-pc96`. A rebuild requires this record to match and checks for CPython 3.11.14 in that environment. The marker records provisioning inputs only. It cannot detect later changes to individual packages.

After editing Python or C++ sources, or correcting a build or qualification failure, use `--rebuild` from a fresh host shell. For the default target, omit `local/pc96-next` in the installer command and activate `.venv/bin/activate` instead.

```bash
bash scripts/install.sh --rebuild local/pc96-next &&
. local/pc96-next/bin/activate &&
hiremri encode --help
```

The script stages package sources, data and build files from the working tree, including uncommitted edits. It rebuilds the wheel and native extension without cached objects, checks dependencies, loads the kernels and qualifies the active L4. It prints the installed package directory on success. Restart any processes using the old install. Fetch or verify the pinned assets before inference.

## Local measurements and encoding

The [quickstart](QUICKSTART.md#use-your-own-volumes-locally) shows how to save both results. The [record reader](../src/hiremri/receipts.py) matches these fields in the existing result JSON.

| Field | Meaning |
| --- | --- |
| `schema`, `producer` | `hiremri.pc96.result.v1` and either `encoder` or `receiver` |
| `factor`, `complete_bytes`, `sha256` | Supported step factor, integer file length and SHA-256 of the entire stream |
| `spatial_sha256` | SHA-256 of the canonical JSON array of four [spatial records](../src/hiremri/volumes.py) in `t1n, t1c, t2w, t2f` order |
| `source_voxels` | Encoder only, one hash per contrast before normalization |
| `voxels` | Encoder prediction or receiver readback, one hash per contrast |
| `offset_policy`, `offset_choice` | Optional encoder declarations of the requested policy and winning representation |
| `offsets` | When present, 32 signed integers from −112 to 112. Lists in the results and encoder trace must agree with each other and with the declared choice. |

Voxel maps use exactly the four contrast names and SHA-256 over contiguous little-endian FP32 XYZ arrays in C order. Internal CDHW trace hashes have a different layout. Keep the records local. The [scorer](../src/hiremri/evaluation.py) checks the reopened files without weights or inference. A local match checks consistency and provides no authentication. Supply each option and JSON key once.

The scorer takes the rate file identity from the same open handle used to hash and count its bytes. It rejects aliases with any source or restored image across the manifest. Equal voxel values in independent files are valid. The evaluator checks row structure, pairing mode and record declarations before image I/O, then checks each visit's file identities and content before computing its 3D maps. Row diagnostics identify the one-based examination without printing patient keys or paths.

Matched visits must share a factor. The [cohort summary](QUICKSTART.md#measure-repeated-visits) counts requested policies by examination even when both policies chose zero offsets. Standalone scores and absent encoder declarations contribute to `unknown`. The receiver cannot establish the requested policy.

The [normalizer](../src/bimamba_codec/data/normalization.py) computes the 0.995 quantile by linear interpolation over all nonzero absolute FP64 values per contrast and rounds each scale to FP32. The base header preserves those four little-endian bit patterns in `scales_f32le_hex`. Division and restoration multiplication round in FP32.

The [encoder](../src/hiremri/encoder.py) runs [LP10](../src/hiremri/lp10.py) at each supported factor and accepts the sweep only on strict global improvement. The `historical` encoder uses the [per-pair adjustments](../src/hiremri/side2_encode.py) only when their total group saving exceeds 35 bytes. The public receiver reads the transmitted offsets without imposing this cutoff. `complete-size` compares the final file lengths of distinct zero-offset and adjusted representations after [carrier selection](../src/hiremri/transport.py) and factor signaling. A tie keeps the historical choice. The encoder reports `offset_policy` and the winning `offset_choice` (`zero` or `adjusted`).

The [receiver](../src/hiremri/decoder.py) checks framing and populations on CPU before using the active L4. Wrapper and SIDE4 diagnostics identify the failed stage and channel where available. For a SIDE2 consumption error, use the reported zero-based pass, absolute channel, chunk or start and bin where available. Native return codes come from the [rANS inverse](../src/hiremri/cpp/rans.cpp). Symbol and image commitments are checked separately before export.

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
