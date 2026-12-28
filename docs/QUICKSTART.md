# Run HiReMRI PC96

[**Open the synthetic round trip in Colab**](https://colab.research.google.com/github/AliSajedifar/HiReMRI/blob/v0.2.0/examples/HiReMRI_PC96.ipynb) · [Release files](https://github.com/AliSajedifar/HiReMRI/releases/tag/v0.2.0) · [Shared assets](https://huggingface.co/MaxiWb/HiReMRI-PC96) · [CPU examples](#cpu-examples)

Use an **NVIDIA L4** in Colab. Select **Runtime → Change runtime type → L4 GPU**, then **Run all** in a fresh session. The notebook installs a separate environment, downloads two reusable files without credentials, generates four volumes, runs the actual encoder and receiver as separate processes, verifies the output and displays a slice. Keep the notebook open while it runs. The installer checks for an AVX-512 host because the probability model runs on the CPU. If the assigned machine lacks it, disconnect and request another L4 session. Select **Runtime → Disconnect and delete runtime** when finished.

The Colab link opens the original `v0.2.0` notebook. To use the updated launcher, choose **File → Upload notebook** in Colab and select [`examples/HiReMRI_PC96.ipynb`](../examples/HiReMRI_PC96.ipynb) from this checkout. It applies environment changes only to child processes. Both notebooks fetch the codec at `c7a167a9`. The first shell session below also uses the release. For the new scoring and encoder options, [install this checkout](#install-this-checkout).

## Install on a Linux L4 host

Use Linux x86-64 on a host with **AVX-512**, an NVIDIA L4, a CUDA 13-compatible NVIDIA driver, Python 3 with pip, Git, curl and g++ with C++17 support. The [tested stack](RUNTIME_AND_SCOPE.md#software-and-assets) includes the observed hardware and software versions. The installer uses a hash-checked uv wheel to provision CPython 3.11.14, verifies 36 pinned wheels, and compiles the four native C++ kernels from this checkout. CUDA libraries come from the wheel lock. No CUDA compiler is needed. Use a fresh checkout with no existing `.venv`.

```bash
git clone --branch v0.2.0 --depth 1 https://github.com/AliSajedifar/HiReMRI.git &&
cd HiReMRI &&
bash scripts/install.sh &&
. .venv/bin/activate &&
hiremri fetch --output weights
```

The [asset manifest](../src/hiremri/assets.json) fixes the Hub revision, file sizes and SHA-256 values. Fetch verifies existing files and refuses mismatches. Keep both files together. When provisioned, inference and scoring work offline. The following sections start in this directory with the environment activated. Use new output paths to avoid overwriting prior work.

## Encode, receive and verify

```bash
python examples/pc96_reference_case.py make demo/source &&
hiremri encode --assets weights --factor 1.0 \
  --t1n demo/source/phantom-v1-t1n.nii.gz --t1c demo/source/phantom-v1-t1c.nii.gz \
  --t2w demo/source/phantom-v1-t2w.nii.gz --t2f demo/source/phantom-v1-t2f.nii.gz \
  --output demo/exam.hrm &&
hiremri decode --assets weights --input demo/exam.hrm --output demo/restored &&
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
mkdir -p fixture &&
curl -fL --retry 3 https://github.com/AliSajedifar/HiReMRI/releases/download/v0.2.0/phantom-v1.hrm -o fixture/phantom-v1.hrm &&
echo '756fa6daf44edbe68849423a507f6b9da8deed3e4926f6378887bbec429d5aa6  fixture/phantom-v1.hrm' | sha256sum -c - &&
hiremri decode --assets weights --input fixture/phantom-v1.hrm --output fixture/restored &&
python examples/verify_reference.py fixture/restored fixture/phantom-v1.hrm
```

Exact checks cover the stream, four reopened FP32 arrays in XYZ order, dimensions, affine, spacing, units, qform, sform and codes. The metric comparison allows 10⁻¹² absolute error for floating-point reductions. A matching PSNR cannot override a symbol or voxel mismatch. These expectations apply to the pinned runtime and this synthetic input only.

## Install this checkout

Open a fresh Bash session at the root of a separate checkout with the [current CLI](../src/hiremri/cli.py). Use the [same Linux L4 stack](#install-on-a-linux-l4-host) with GNU `realpath`, `sha256sum` and `cmp`. Select the intended L4 before starting the process. Keep the environment and `TMPDIR` outside `src/`.

```bash
bash scripts/install.sh &&
. .venv/bin/activate &&
hiremri fetch --output weights &&
hiremri encode --help
```

Check that the help lists `--offset-policy`. If `.venv` already exists or its provisioning record no longer matches, see [Retry or rebuild](DEVELOPER_GUIDE.md#retry-or-rebuild) for a fresh target. Continue only after a successful install and asset check.

## Use your own volumes locally

Use four distinct single-file NIfTI-1 paths (`.nii` or `.nii.gz`). Each input must be real and three-dimensional, with shape **240 × 240 × 155 in XYZ order**. Register the contrasts before encoding. The adapter checks effective affines (absolute tolerance 10⁻⁵), spacing (10⁻⁶), millimetre units, at least one valid coded spatial transform per file and finite effective FP32 values. Each contrast must have a nonempty nonzero population and a finite absolute 99.5th percentile scale above 10⁻⁸. No resampling, registration or intensity clipping is performed. Anatomical alignment and correct contrast labels remain the operator’s responsibility. The codec expects the background to be represented by zeros. Use authorized research data and keep files and logs in an appropriate local environment.

This example uses the synthetic quartet. For local inputs, skip the generator and substitute your four source paths. Keep the stream, both JSON results, manifest and outputs private. Git ignores `local/` at the checkout root. Use a separate output directory and fresh file names for each run.

```bash
(
  set -eC
  umask 077
  mkdir -p local
  python examples/pc96_reference_case.py make local/source
  originals=(
    --t1n local/source/phantom-v1-t1n.nii.gz --t1c local/source/phantom-v1-t1c.nii.gz
    --t2w local/source/phantom-v1-t2w.nii.gz --t2f local/source/phantom-v1-t2f.nii.gz
  )
  hiremri encode --assets weights --factor 1.0 "${originals[@]}" \
    --output local/exam.hrm > local/encoder.json
  hiremri decode --assets weights --input local/exam.hrm \
    --output local/restored > local/receiver.json
  files=(--input local/exam.hrm --restored local/restored "${originals[@]}")
  hiremri score "${files[@]}"
  hiremri score "${files[@]}" \
    --encoder-record local/encoder.json --receiver-record local/receiver.json
)
```

Supply the complete compressed file to `--input`. Scoring counts and hashes a nonempty regular file of any extension without decoding it. Keep the rate file, four sources and four restored images physically distinct. Hard links and symbolic links to the same file count as one file.

The first score reports `"pairing": "standalone"` with `factor`, `offset_policy` and `offset_choice` set to `null`. The second reports `"pairing": "matched"` and the common factor after checking both records against the stream, spatial records and four source and reconstructed voxel arrays. It reports the requested `offset_policy` and winning `offset_choice` separately as declared by the encoder. Missing optional declarations remain `null`. A match establishes local consistency only.

For the optional comparison, add `--offset-policy complete-size` to the encode command before starting a fresh run. The [encoder](../src/hiremri/encoder.py) compares distinct SIDE2 representations after framing, raw or wrapped selection and factor signaling. A tie keeps the `historical` default choice. The complete file can change. Decoding uses the same public v1 interface. Use the default for the released unity reference.

The factors are **1.25, 1.125, 1.0 and 0.8**. Choose one at encoding. Each selects an exact finite step profile with the same weights. The decoder recovers the choice from the file. Achieved rate varies with input. Compressed files contain spatial geometry, support and image information. Protect them as carefully as the original volumes.

### Python interface

Use the [Python API](../src/hiremri/__init__.py) as an alternative to the CLI after creating `local/source`. Start with unused outputs. Run encoding and decoding in separate dedicated processes because the codec sets deterministic PyTorch flags and thread counts. Set `offset_policy="complete-size"` in `encode` to request the same optional comparison.

```python
import json
from pathlib import Path
from hiremri import encode

data = Path("local")
paths = {r: data / "source" / f"phantom-v1-{r}.nii.gz" for r in ("t1n", "t1c", "t2w", "t2f")}
encoded = encode(**paths, assets=Path("weights"), output=data / "exam.hrm", factor=1.0)
with (data / "encoder.json").open("x") as f:
    json.dump(encoded, f, allow_nan=False)
```

```python
import json
from pathlib import Path
from hiremri import decode

data = Path("local")
decoded = decode(input=data / "exam.hrm", assets=Path("weights"), output=data / "restored")
with (data / "receiver.json").open("x") as f:
    json.dump(decoded, f, allow_nan=False)
```

Pass both result dictionaries or their JSON paths to `score`. Omit both for standalone measurement.

```python
from pathlib import Path
from hiremri import score

data = Path("local")
paths = {r: data / "source" / f"phantom-v1-{r}.nii.gz" for r in ("t1n", "t1c", "t2w", "t2f")}
files = dict(**paths, input=data / "exam.hrm", restored=data / "restored")
standalone = score(**files)
matched = score(**files, encoder_record=data / "encoder.json", receiver_record=data / "receiver.json")
print(matched["offset_policy"], matched["offset_choice"])
```

## Measure repeated visits

Save this synthetic example as `local/visits.json`. All relative paths start at the manifest directory.

```json
{
  "examinations": [
    {
      "patient": "synthetic",
      "t1n": "source/phantom-v1-t1n.nii.gz",
      "t1c": "source/phantom-v1-t1c.nii.gz",
      "t2w": "source/phantom-v1-t2w.nii.gz",
      "t2f": "source/phantom-v1-t2f.nii.gz",
      "stream": "exam.hrm",
      "restored": "restored",
      "encoder_record": "encoder.json",
      "receiver_record": "receiver.json"
    }
  ]
}
```

```bash
hiremri evaluate --manifest local/visits.json
```

```python
from pathlib import Path
from hiremri import evaluate

summary = evaluate(manifest=Path("local/visits.json"))
print(summary["offset_policy_state"], summary["offset_policy_counts"])
```

For a standalone cohort, omit both record fields in every row. The [standalone sample](../examples/visits.json) also works with `hiremri evaluate --manifest examples/visits.json` after the `demo/` round trip.

Use one row per distinct examination. Repeat the same case-sensitive `patient` key for visits from one person, without leading or trailing whitespace. Keep manifests private. The evaluator checks the manifest and record pairs before loading volumes. It rejects repeated source quartets, reused physical output quartets, duplicate stream content and any rate file shared with an image, even across rows.

Use a separate manifest per rate and one factor per matched cohort. Policies can differ at that factor. `offset_policy_counts` counts examinations by declared policy, including `unknown` for missing declarations. `offset_policy_state` is `single` when all declare one policy, `mixed` when both policies occur, and `unknown` otherwise. The aggregate omits patient keys and fingerprints.

Rate is 8 × complete file bytes / 35,712,000 original scalars per examination. Batch rate uses total bytes divided by the combined scalar count after converting bytes to bits. The evaluator divides original and restored intensities in FP32 by the corresponding original scale. MSE and SSIM use FP64. Full covers the unpadded native volume. Support selects centers where any original contrast is nonzero. The 3D SSIM map uses a separable 11³ Gaussian window (σ = 1.5), mirror boundaries and constants 0.0001 and 0.0009. Within each patient, average contrast and visit MSE before converting to PSNR with peak one. Average patient dB and SSIM values with equal weight. Zero MSE gives infinite PSNR, reported as JSON null with a flag or count.

## CPU examples

The [original CPU example](https://huggingface.co/MaxiWb/HiReMRI-PC96#load-the-weights) uses pinned model and source revisions. It checks all four weight prefixes and uses continuous residual latents on small synthetic tensors. It produces no bitstream. The standard-library scalar entropy check is also available.

```bash
python -I -S -B examples/rans_roundtrip.py 0 1 1 0 2 -1 &&
python -I -S -B scripts/inspect_release.py --check
```

See the [developer guide](DEVELOPER_GUIDE.md) for additional tests and the [method](METHOD.md) for the numerical path, format and training history.
