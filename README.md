# HiReMRI

<a name="hierarchical-residual-mri-compression"></a>

## Joint 3D Compression of Four-Contrast Brain MRI with Hierarchical Residual Coding

*Research code, figures and benchmark results (manuscript in preparation).*

[![Open in Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/AliSajedifar/HiReMRI/blob/v0.2.0/examples/HiReMRI_PC96.ipynb) **Run a complete PC96 round trip on an NVIDIA L4 with an AVX-512 host**

Generate a synthetic examination, compress four 3D volumes into one file and decode it in a fresh process. The notebook verifies every reconstructed FP32 voxel against the released reference and shows an original slice, its reconstruction and absolute error. It uses public downloads and temporary storage. The codec is lossy.

[Install and use local NIfTI files](docs/QUICKSTART.md) · [Test the receiver alone](docs/QUICKSTART.md#check-the-receiver-alone) · [Weights and tables](https://huggingface.co/MaxiWb/HiReMRI-PC96) · [v0.2.0 release](https://github.com/AliSajedifar/HiReMRI/releases/tag/v0.2.0) · [Small CPU example](https://huggingface.co/MaxiWb/HiReMRI-PC96#load-the-weights)

The public v1 format carries the original PC96 numerical streams under [new headers for local files](docs/METHOD.md#pc96-public-v1-stream). The synthetic check tests inference. The results below come from the original study.

A four-contrast brain MRI exam produces four 3D views of the same anatomy (T1, T1ce, T2, and T2-FLAIR). Those scans take space to archive and time to send between clinics or load for model training. A codec that works one contrast or one slice at a time misses patterns shared across scans or between neighboring slices. Even when the average error across an image is small, lossy compression can change where a segmentation model draws the tumor boundary.

**HiReMRI** encodes the four aligned volumes in one independently decodable file. A shared 3D base reconstructs all four views. Two learned residual stages correct the remaining errors on finer grids using 72,704 parameters between them. A deterministic encoder-side search refines the final symbols. One set of weights served four rates on a 27-examination subset.

**Main findings across 189 BraTS 2023 glioma examinations from 170 patients**

- **11.3× storage reduction.** HiReMRI compressed **1.98 GB** of source NIfTI files (`.nii.gz`) to **175.73 MB**, or **0.2083 bits/scalar**.
- **4.02 dB above JPEG2000 at a similar file size.** HiReMRI reached **40.03 dB** full-volume PSNR and **0.9896** full-volume structural similarity (SSIM). At its measured rate, 12-bit HEVC scored 3.21 dB above HiReMRI.
- **Whole-tumor Dice close to the original.** The same nnU-Net scored **0.9393** on HiReMRI, **0.9399** on the originals, **0.9392** on HEVC, **0.4000** on JPEG2000 and **0.3886** on TCM. TCM operated at a lower rate.
- **Image quality and tumor overlap ranked the codecs differently.** ZFP scored lowest on PSNR yet surpassed JPEG2000 and TCM on tumor overlap. Inspection of selected cases showed how far nnU-Net’s foreground mask expanded and how its intensity normalization shifted.

<a name="research-and-engineering-contributions"></a><a name="how-hiremri-reconstructs-an-examination"></a><a name="a-compact-hierarchy-of-3d-corrections"></a>

## How HiReMRI works

The encoder starts with precontrast T1, contrast-enhanced T1, T2 and T2-FLAIR. After reconstructing all four from the shared base, it measures the difference from the input images. That difference is the *residual*. The encoder codes a first correction, measures the remaining error and codes a second correction on a finer grid. An independent decoder reconstructs all four volumes in their original geometry.

[![HiReMRI architecture: a shared 3D base, two residual coding stages, the examination file, an independent receiver and encoder-side symbol refinement.](docs/figures/figure_1_architecture.png)](docs/figures/figure_1_architecture.png)

*The base and both corrections use progressively finer grids. The decoder combines the three streams from one examination file to recover four full-resolution volumes.*

<a name="hierarchical-reconstruction-and-symbol-refinement"></a>

### What the two corrections recover

Across **12 development examinations**, the two corrections raised mean full-volume PSNR from **27.82 to 39.77 dB**, a gain of **11.95 dB**. Their encoders and decoders together use **72,704 parameters**, or **0.64%** of the 11.43 million learned coefficients in the image transforms and probability networks.

[![The complete hierarchy study: stage fidelity, paired file-size and fidelity changes, encoder and decoder timing, and progressive MRI reconstruction.](docs/figures/figure_2_hierarchical_reconstruction.png)](docs/figures/figure_2_hierarchical_reconstruction.png)

*The bottom panel shows how the two corrections recover detail around the same tumor margin. The panels above quantify stage gains, changes in file size and quality after refinement, and time spent encoding and decoding.*

A final search at the encoder selected integer values that gave **higher PSNR and smaller files in all 12 examinations**. Mean PSNR rose another 0.43 dB and total bytes fell 1.27%. Across three timed pairs, refinement added 34.5 s to mean encoding time. Mean decoding took 49.4 s before refinement and 49.5 s after it. [Stage results and measured timing](docs/DIAGNOSTICS.md#reconstruction-hierarchy)

<a name="how-did-the-complete-codec-compare"></a><a name="complete-codec-evaluation"></a><a name="five-codecs-on-the-same-examinations"></a>

## Reconstruction quality and file size

We compared five codecs at their achieved file sizes and scored independently decoded images, giving each patient equal weight. The main cohort contained **756 original volumes**. Its **945 codec–examination results** cover **3,780 reconstructed volumes** and, including the original inputs, **1,134 sets of tumor predictions**.

| Codec | Complete size (MB) | Bits/scalar | Full PSNR (dB) | Support PSNR (dB) | WT Dice |
| --- | ---: | ---: | ---: | ---: | ---: |
| Original input | 1,982.07 | — | — | — | 0.9399 |
| **HiReMRI** | **175.73** | 0.2083 | **40.03** | 32.23 | **0.9393** |
| 12-bit HEVC | 177.86 | 0.2108 | **43.24** | 35.43 | 0.9392 |
| JPEG2000 | 171.81 | 0.2036 | 36.01 | 29.10 | 0.4000 |
| TCM | 130.41 | 0.1546 | 36.54 | 28.88 | 0.3886 |
| ZFP | 136.00 | 0.1612 | 33.90 | 27.03 | 0.9169 |

*Size is in decimal MB, with shared decoder assets counted separately. Bits/scalar counts transmitted bits per original scalar intensity. Full PSNR covers the image grid and support PSNR covers voxels where any original contrast was nonzero. Higher PSNR means lower squared error. WT denotes whole tumor.*

HiReMRI exceeded JPEG2000 by **4.02 dB** with **2.28% more bytes**. The 12-bit HEVC pipeline, including its foreground mask, exceeded HiReMRI by **3.21 dB** with **1.22% more bytes**. TCM and ZFP ran at lower central rates.

[Full fidelity and segmentation tables](docs/BENCHMARKS.md#central-setting-results) · [Separate four-examination runtime and memory benchmark](docs/RUNTIME_AND_SCOPE.md#fresh-process-timings)

### One model across four rates

All five codecs were evaluated at four settings on **27 examinations from 24 patients**, giving **20 measured operating points**. HiReMRI varies the quantization step of its final correction. The same learned weights and **77.5 MB of shared decoder assets** serve all four rates. TCM codes the four contrasts together within each axial slice and uses four separately trained checkpoints. Its central receiver model file occupies **182.0 MB**.

[![Full-volume and support rate-distortion curves for all five codecs, followed by annotated tumor-region and spatial-gradient errors at the central settings.](docs/figures/figure_3_rate_distortion.png)](docs/figures/figure_3_rate_distortion.png)

*The curves show full-volume and foreground fidelity as file size changes. The bars compare errors within annotated tumors and between neighboring voxels at each codec’s central setting.*

At its lowest measured rate, HiReMRI reached **39.60 dB** against **37.68 dB** at JPEG2000’s highest measured rate, a **1.92 dB gain with 23.4% fewer bytes**. At the two central settings on this subset, HiReMRI had **61.2% lower patient-mean normalized squared error inside the annotated whole tumor**, with **2.86% more bytes** than JPEG2000.

[All 20 points and segmentation curves](docs/BENCHMARKS.md#four-rates-per-codec) · [Tumor-region and spatial-gradient errors](docs/BENCHMARKS.md#regional-and-gradient-errors)

<a name="tumor-segmentation-from-recovered-volumes"></a><a name="following-reconstruction-into-tumor-segmentation"></a>

## Tumor segmentation on reconstructed MRI

Dice measures the overlap between a predicted tumor and its annotation, with 1 indicating a perfect match. To see where the outlines differed, we also measured the 95th-percentile distance between their boundaries (HD95). Patient means were **7.29 mm** on the originals, **7.34 mm** on HiReMRI and **7.36 mm** on HEVC. JPEG2000 and TCM reached **74.27 mm** and **74.20 mm**. Lower values mean closer boundaries under the study’s scoring policy. [Boundary metric and empty-mask scoring](docs/BENCHMARKS.md#measurement-and-uncertainty)

[![Three complete MRI examples comparing original inputs and five codecs: representative whole-tumor size, a small enhancing tumor, and a selected adverse HiReMRI case.](docs/figures/figure_5_visual_comparison.png)](docs/figures/figure_5_visual_comparison.png)

*Solid cyan marks the annotation and dashed orange the prediction. All methods use a common window within each intensity row. The scores below each example cover its full volume.* [Case-selection rules](docs/DIAGNOSTICS.md#segmentation-preprocessing)

- **Representative whole-tumor size.** JPEG2000 and TCM predicted 3.53 and 3.56 times the annotated tumor volume.
- **Small enhancing tumor.** The annotation contained 708 voxels. Dice was **0.5665** on the original images and **0.5569** on HiReMRI. JPEG2000 and TCM predicted no enhancing tumor anywhere in the volume, giving both a Dice of zero.
- **Largest HiReMRI decline among the remaining visits.** After selecting the first two examples, the largest remaining drop in whole-tumor Dice was **0.0039** (0.39 percentage points), from **0.7936** on the original to **0.7897** on HiReMRI.

<a name="investigating-the-segmenters-preprocessing"></a><a name="tracing-the-segmenters-input-processing"></a>

### Why look at preprocessing?

ZFP had the lowest full-volume PSNR in the main comparison, yet its whole-tumor Dice was **0.9169**, compared with **0.4000** for JPEG2000 and **0.3886** for TCM. We traced what the segmenter did before making a prediction. It uses nonzero intensities to define its foreground, crop the image and normalize intensity. Reconstructed background values can change which voxels enter those steps.

[![The complete preprocessing investigation: filled-mask sizes, intensity normalization, false-positive locations, standardized T1 images and five segmentation overlays.](docs/figures/figure_6_preprocessing_analysis.png)](docs/figures/figure_6_preprocessing_analysis.png)

*The inspection covered three JPEG2000 reconstructions and two TCM reconstructions across four distinct examinations. In the shared example, the filled foreground mask expanded to 5.41 times its original size with JPEG2000 and 6.75 times with TCM.*

Inside that examination’s original mask, the mean standardized precontrast T1 intensity shifted from approximately zero to **+2.34** with TCM. In all five inspected reconstructions, **over 98% of whole-tumor false positives fell inside the original filled mask**. Cropping and normalization changed together. [Preprocessing measurements and proposed follow-up](docs/DIAGNOSTICS.md#segmentation-preprocessing)

<a name="diagnosing-the-final-coding-stage"></a>

## What limits the final coding stage?

Four experiments used the same 12 development examinations to evaluate changes in reconstruction or estimated coding cost.

- **How much detail is lost to rounding?** Feeding continuous values to the final decoder gained **1.24 dB** over the refined output in an uncoded reconstruction.
- **Could the decoder make better use of the same integers?** Refitting its output layer on 24 training patients gained **0.015 dB** on the same refined symbols.
- **What changed when both transforms learned together?** Fine-tuning on 128 training patients gained **0.36 dB** in independently decoded files, with **4.35% more bytes**.
- **Did the training and coding tables favor the same changes?** The coding tables assigned **20.8% fewer modeled bits** to identical initial symbols and contexts. On legal one-step changes in the final pass, the two tables agreed on the direction of the cost change **99.97%** of the time.

[Complete intervention controls and outcomes](docs/DIAGNOSTICS.md#final-stage-experiments)

<a name="scope-of-the-experiments"></a><a name="explore-the-research"></a>

## Research guide

| Guide | What it covers |
| --- | --- |
| [Method](docs/METHOD.md) | 3D transforms, four causal passes, symbol refinement and independent decoding |
| [Benchmarks](docs/BENCHMARKS.md) | Complete reconstruction and segmentation tables, regional errors and patient-level uncertainty |
| [Diagnostics](docs/DIAGNOSTICS.md) | Development experiments, their controls and the segmentation inspections |
| [Runtime and scope](docs/RUNTIME_AND_SCOPE.md) | 60 fresh encode/decode pairs on four examinations, hardware and memory. The [study scope](docs/RUNTIME_AND_SCOPE.md#study-scope) describes the single fixed segmenter and incomplete historical training records that limit claims about cohort independence. |

<a name="run-the-public-components"></a>

## Inspect and run the released components

[Joint 3D model](src/bimamba_codec/models/cnn_hyperprior.py) · [First residual transform](src/side4_pilot/core.py) · [Second residual transform](src/side2_detail200/core.py) · [Array preprocessing](src/bimamba_codec/data/normalization.py) · [Phase-to-voxel mapping](src/clarity1/model.py) · [Scalar rANS encoder](src/bimamba_codec/codec/rans.py) and [decoder](src/bimamba_codec/codec/rans_decoder.py)

Run the component checks from the repository root with Python 3.11 or later.

```console
python -I -B tests/test_release_components.py
```

The suite checks rANS coding and reference records. With NumPy and CPU PyTorch it also checks preprocessing, phase-to-voxel placement and residual tensor shapes. [Quickstart](docs/QUICKSTART.md) · [Developer guide and dependencies](docs/DEVELOPER_GUIDE.md)

The [CPU example](https://huggingface.co/MaxiWb/HiReMRI-PC96/blob/05db64b16fa8fbd027ca8316c71d8eafcdc2b8c3/example.py) loads the published weights and runs the joint 3D base, both residual transforms and the probability head on synthetic inputs. It uses continuous residual latents on small tensors. For the hard quantizers, entropy coder, LP10 and full independent receiver follow the [PC96 quickstart](docs/QUICKSTART.md).

## Software citation and data credits

*HiReMRI (Hierarchical Residual MRI Compression), PC96 research codec*. Version 0.2.0 [software]. [Versioned software release](https://github.com/AliSajedifar/HiReMRI/releases/tag/v0.2.0)

*HiReMRI (Hierarchical Residual MRI Compression): Source Components*. Version 0.1.0 [software]. [Earlier release](https://github.com/AliSajedifar/HiReMRI/releases/tag/v0.1.0)

Apache 2.0 covers the [source software](LICENSE). The [model card](https://huggingface.co/MaxiWb/HiReMRI-PC96#use-and-attribution) covers the shared numerical assets for noncommercial research. No separate reuse license is granted for weights or derived tables.

The MRI panels show derived views from BraTS 2023 adult glioma under the dataset's noncommercial terms. [BraTS attribution, citations and figure terms](docs/RESULTS.md#data-and-credits)
