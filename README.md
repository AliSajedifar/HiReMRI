# HiReMRI | Joint 3D compression for four-contrast brain MRI

HiReMRI is a lossy 3D codec for four aligned MRI contrasts (precontrast T1, contrast-enhanced T1, T2 and T2-FLAIR). The encoder compresses them together, decodes its own base representation and codes the difference from the original volumes. It adds that first correction, measures the remaining error and codes a second correction. A separate receiver reads one examination file and uses shared models to reconstruct all four volumes in their original geometry.

![Four contrasts enter a joint base codec. The encoder subtracts the decoded base, then the first corrected image, from the input. One file carries all three streams to the receiver.](docs/figures/codec.svg)

*The quarter- and half-resolution grids hold coded coefficients. Both residual decoders produce corrections at full resolution.*

## How did the complete codec compare?

Five codecs encoded the same 189 examinations from 170 patients at one development-selected setting each. The table gives achieved bits per original intensity, full-volume peak signal-to-noise ratio (PSNR), and whole-tumor (WT) Dice for one fixed segmenter scored against the annotations. Rates pool complete files. Quality means weight patients equally.

| Codec | Bits per scalar | PSNR (dB) | WT Dice |
| --- | ---: | ---: | ---: |
| HiReMRI | 0.2083 | 40.03 | 0.9393 |
| 12-bit HEVC | 0.2108 | 43.24 | 0.9392 |
| JPEG2000 | 0.2036 | 36.01 | 0.4000 |
| TCM | 0.1546 | 36.54 | 0.3886 |
| ZFP | 0.1612 | 33.90 | 0.9169 |

HEVC gained **3.21 dB** over HiReMRI for **1.22% more bytes**. Their whole-tumor Dice means were close to the original-input mean of 0.9399. HEVC also encoded and decoded faster in the separate runtime study.

**What did the last encoder change buy?** With weights and coding tables fixed, refining the final integer symbols improved PSNR and reduced file size in all 12 paired development examinations. Mean PSNR rose 0.426 dB and total bytes fell 1.27%. Refinement cost an extra 34.5 seconds per encode across three timed pairs. [Experiments, measurements and data credits](docs/RESULTS.md)

## Run a component

From the repository root, run this command with Python 3.11 or later.

```console
python -I -S -B examples/rans_roundtrip.py 0 1 1 0 2 -1
```

The standard-library example encodes and recovers all six integers exactly. Full MRI encoding and independent decoding require private workers, verified weights, shared tables and a pinned runtime. Some inherited training exposure is unknown. The study measured image fidelity and automated segmentation. Diagnostic safety remains unevaluated.

[Method and source map](docs/METHOD.md) · [Quickstart and expected output](docs/QUICKSTART.md) · [Component tests](docs/DEVELOPER_GUIDE.md) · [Versioned software v0.1.0](https://github.com/AliSajedifar/HiReMRI/releases/tag/v0.1.0) · [Software license](LICENSE)
