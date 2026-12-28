# Run HiReMRI PC96

[**Open the synthetic round trip in Colab**](https://colab.research.google.com/github/AliSajedifar/HiReMRI/blob/v0.2.0/examples/HiReMRI_PC96.ipynb) · [Release files](https://github.com/AliSajedifar/HiReMRI/releases/tag/v0.2.0) · [Shared assets](https://huggingface.co/MaxiWb/HiReMRI-PC96) · [CPU examples](#cpu-examples)

Use an **NVIDIA L4** in Colab. Select **Runtime → Change runtime type → L4 GPU**, then **Run all** in a fresh session. The notebook installs a separate environment, downloads two reusable files without credentials, generates four volumes, runs the actual encoder and receiver as separate processes, verifies the output and displays a slice. Keep the notebook open while it runs. The installer checks for an AVX-512 host because the probability model runs on the CPU. If the assigned machine lacks it, disconnect and request another L4 session. Select **Runtime → Disconnect and delete runtime** when finished.

## Install on a Linux L4 host

Use Linux x86-64 on a host with **AVX-512**, an NVIDIA L4, a CUDA 13-compatible NVIDIA driver, Python 3 with pip, Git, curl and g++ with C++17 support. The [tested stack](RUNTIME_AND_SCOPE.md#software-and-assets) includes the observed hardware and software versions. The installer uses a hash-checked uv wheel to provision CPython 3.11.14, verifies 36 pinned wheels, and compiles the four native C++ kernels from this checkout. CUDA libraries come from the wheel lock. No CUDA compiler is needed. Use a fresh checkout with no existing `.venv`.

```bash
git clone --branch v0.2.0 --depth 1 https://github.com/AliSajedifar/HiReMRI.git
cd HiReMRI
bash scripts/install.sh
. .venv/bin/activate
hiremri fetch --output weights
```

The [asset manifest](../src/hiremri/assets.json) fixes the Hub revision, file sizes and SHA-256 values. Fetch verifies existing files and refuses mismatches. Keep both files together. When provisioned, inference and scoring work offline. The following sections start in this directory with the environment activated. Use new output paths to avoid overwriting prior work.

## Encode, receive and verify

```bash
python examples/pc96_reference_case.py make demo/source
hiremri encode --assets weights --factor 1.0 \
  --t1n demo/source/phantom-v1-t1n.nii.gz --t1c demo/source/phantom-v1-t1c.nii.gz \
  --t2w demo/source/phantom-v1-t2w.nii.gz --t2f demo/source/phantom-v1-t2f.nii.gz \
  --output demo/exam.hrm
hiremri decode --assets weights --input demo/exam.hrm --output demo/restored
python examples/verify_reference.py demo/restored demo/exam.hrm
```

The receiver needs only the stream, installed codec and two assets. It writes `t1n.nii.gz`, `t1c.nii.gz`, `t2w.nii.gz` and `t2f.nii.gz`. The last command independently regenerates the source, reopens all four outputs and checks the [unity reference](../examples/phantom-v1.json). Expect `"verified": true`. For metrics alone run `python examples/pc96_reference_case.py score demo/restored demo/exam.hrm`.

**Synthetic reference only.** One phantom with 1,587,570 supported spatial voxels gave these measurements on the locked L4 stack. Each row used a separate offline receiver. Different examinations will have different sizes and distortion.

| Factor | File bytes | Bits/scalar | Full PSNR (dB) | Full SSIM | Support PSNR (dB) | Support SSIM |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 1.25 | 666,608 | 0.149330 | 39.6743 | 0.9824609 | 32.1741 | 0.9025063 |
| 1.125 | 695,341 | 0.155766 | 39.7825 | 0.9829478 | 32.2823 | 0.9052502 |
| **1.0** | 730,387 | 0.163617 | 39.8837 | 0.9834408 | 32.3835 | 0.9080370 |
| 0.8 | 805,939 | 0.180542 | 40.0145 | 0.9842880 | 32.5143 | 0.9128350 |

## Check the receiver alone

The [synthetic unity file](https://github.com/AliSajedifar/HiReMRI/releases/download/v0.2.0/phantom-v1.hrm) exercises the real receiver without generating inputs or running LP10. Download it once, verify the checksum and then run the two offline commands.

```bash
mkdir -p fixture
curl -fL --retry 3 https://github.com/AliSajedifar/HiReMRI/releases/download/v0.2.0/phantom-v1.hrm -o fixture/phantom-v1.hrm
echo '756fa6daf44edbe68849423a507f6b9da8deed3e4926f6378887bbec429d5aa6  fixture/phantom-v1.hrm' | sha256sum -c -
hiremri decode --assets weights --input fixture/phantom-v1.hrm --output fixture/restored
python examples/verify_reference.py fixture/restored fixture/phantom-v1.hrm
```

Exact checks cover the stream, four reopened FP32 arrays in XYZ order, dimensions, affine, spacing, units, qform, sform and codes. The metric comparison allows 10⁻¹² absolute error for floating-point reductions. A matching PSNR cannot override a symbol or voxel mismatch. These expectations apply to the pinned runtime and this synthetic input only.

## Use your own volumes locally

Use four distinct single-file NIfTI-1 paths (`.nii` or `.nii.gz`). Each input must be real and three-dimensional, with shape **240 × 240 × 155 in XYZ order**. Register the contrasts before encoding. The adapter checks effective affines (absolute tolerance 10⁻⁵), spacing (10⁻⁶), millimetre units, at least one valid coded spatial transform per file and finite effective FP32 values. Each contrast must have a nonempty nonzero population and a finite absolute 99.5th percentile scale above 10⁻⁸. No resampling, registration or intensity clipping is performed. Anatomical alignment and correct contrast labels remain the operator’s responsibility. The codec expects the background to be represented by zeros. Use authorized research data and keep files and logs in an appropriate local environment.

```bash
hiremri encode --assets weights --factor 1.0 \
  --t1n local/t1n.nii.gz --t1c local/t1c.nii.gz \
  --t2w local/t2w.nii.gz --t2f local/t2f.nii.gz --output local/exam.hrm
hiremri decode --assets weights --input local/exam.hrm --output local/restored
hiremri score --input local/exam.hrm --restored local/restored \
  --t1n local/t1n.nii.gz --t1c local/t1c.nii.gz \
  --t2w local/t2w.nii.gz --t2f local/t2f.nii.gz
```

The factors are **1.25, 1.125, 1.0 and 0.8**. Choose one at encoding. Each selects an exact finite step profile with the same weights. The decoder recovers the choice from the file. Achieved rate varies with input. Compressed files contain spatial geometry, support and image information. Protect them as carefully as the original volumes.

The same implementation is importable. Use dedicated inference processes, as the codec sets deterministic PyTorch flags and thread counts. Run the calls below separately to keep the receiver independent.

```python
from pathlib import Path
from hiremri import encode

data = Path("local")
paths = {role: data / f"{role}.nii.gz" for role in ("t1n", "t1c", "t2w", "t2f")}
receipt = encode(**paths, assets=Path("weights"), output=data / "api.hrm", factor=1.0)
```

```python
from pathlib import Path
from hiremri import decode

receipt = decode(input=Path("local/api.hrm"), assets=Path("weights"), output=Path("local/api-restored"))
```

## Measure repeated visits

```bash
hiremri evaluate --manifest examples/visits.json
```

[The sample manifest](../examples/visits.json) uses the synthetic round trip above. Use one entry per examination, with all four original paths, a stream path, a restored directory and a local grouping key in `patient`. Paths are relative to the manifest. Use the same key for each visit from one person. Keep manifests private. The evaluator reports aggregates without listing identifiers. Use matching files from the same encoding. The scorer measures distortion and file sizes independently of stream decoding.

Rate is 8 × complete file bytes / 35,712,000 original scalars per examination. Batch rate uses total bytes divided by the combined scalar count after converting bytes to bits. The evaluator divides original and restored intensities in FP32 by the corresponding original scale. MSE and SSIM use FP64. Full covers the unpadded native volume. Support selects centers where any original contrast is nonzero. The 3D SSIM map uses a separable 11³ Gaussian window (σ = 1.5), mirror boundaries and constants 0.0001 and 0.0009. Within each patient, average contrast and visit MSE before converting to PSNR with peak one. Average patient dB and SSIM values with equal weight. Zero MSE gives infinite PSNR, reported as JSON null with a flag or count.

## CPU examples

The [original CPU example](https://huggingface.co/MaxiWb/HiReMRI-PC96#load-the-weights) uses pinned model and source revisions. It checks all four weight prefixes and uses continuous residual latents on small synthetic tensors. It produces no bitstream. The standard-library scalar entropy check is also available.

```bash
python -I -S -B examples/rans_roundtrip.py 0 1 1 0 2 -1
python -I -S -B scripts/inspect_release.py --check
```

See the [developer guide](DEVELOPER_GUIDE.md) for additional tests and the [method](METHOD.md) for the numerical path, format and training history.
