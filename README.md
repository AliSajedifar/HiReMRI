# HiReMRI

<a name="joint-3d-compression-of-four-contrast-brain-mri-with-hierarchical-residual-coding"></a>

## Hierarchical Residual MRI Compression

Four aligned 3D images can show the same brain anatomy with different tissue contrast. HiReMRI stores these views together in one lossy file. A shared 3D representation captures structure across all four images. Two learned corrections then encode details that the initial reconstruction missed.

The main comparison evaluated HiReMRI and four other codecs on **189 BraTS 2023 glioma examinations from 170 patients**.

- **11.3× storage reduction.** The compressed source NIfTI files occupied 1,982.07 MB. The complete HiReMRI files occupied 175.73 MB.
- **40.03 dB peak signal-to-noise ratio (PSNR)** and **0.9896 structural similarity (SSIM)** across the full volumes, at 0.2083 bits per original intensity value.
- **0.9393 whole-tumor Dice** on the reconstructions. The same nnU-Net segmentation model scored 0.9399 on the original images. Dice measures overlap between the predicted tumor and its annotation, with 1 indicating a perfect match.

<a name="research-and-engineering-contributions"></a><a name="how-hiremri-reconstructs-an-examination"></a>

## A compact hierarchy of 3D corrections

The four views are precontrast T1, contrast-enhanced T1, T2 and T2-FLAIR. The encoder reconstructs each view from the shared base, measures the remaining image error (the residual) and encodes a correction. It repeats that process once. An independent decoder uses the resulting file to reconstruct all four volumes in their original geometry.

[![HiReMRI architecture: a shared 3D base, two residual coding stages, the examination file, an independent receiver and encoder-side symbol refinement.](docs/figures/figure_1_architecture.png)](docs/figures/figure_1_architecture.png)

*The base uses a grid at one-sixteenth of the input resolution in each direction. The corrections use quarter- and half-resolution grids. Each stage contributes to a full-resolution image. The examination file carries the coded values, foreground mask, intensity scales and geometry. Decoders reuse the same models and probability tables across examinations.*

On **12 development examinations**, the two corrections raised mean full-volume PSNR from **27.82 to 39.77 dB**, a gain of **11.95 dB**. Their encoders and decoders together contain **72,704 learned parameters**, about **0.64%** of the 11.43 million coefficients in the image transforms and the networks that model coding probabilities.

<a name="hierarchical-reconstruction-and-symbol-refinement"></a>

[![The complete hierarchy study: stage fidelity, paired file-size and fidelity changes, encoder and decoder timing, and progressive MRI reconstruction.](docs/figures/figure_2_hierarchical_reconstruction.png)](docs/figures/figure_2_hierarchical_reconstruction.png)

*Panel a shows fidelity after each stage. The early reconstructions come from stopping the same unrefined file partway through decoding. Panel b pairs the change in PSNR with the change in bytes for each examination after final refinement. Panel c shows encoding and decoding times for three examinations. Panel d follows T2-FLAIR and contrast-enhanced T1 through the stages, with one fixed display window per contrast, in the examination nearest the median gain from the two corrections.*

The encoder makes one final search over the discrete values it will store. This refinement gave **higher PSNR and a smaller complete file in all 12 examinations**. Mean PSNR rose another **0.43 dB**, and total bytes fell **1.27%**. The decoder reads the chosen values directly. In the three timed pairs, mean encoding time increased by 34.51 s and mean decoding time by 0.11 s. [Stage measurements and timing](docs/DIAGNOSTICS.md#reconstruction-hierarchy)

<a name="how-did-the-complete-codec-compare"></a><a name="complete-codec-evaluation"></a>

## Five codecs on the same examinations

Each codec wrote complete files, which a separate decoder reopened. Each patient contributes equally to the image-quality and segmentation averages. Higher PSNR means lower squared reconstruction error. Full PSNR covers the entire image. Support PSNR covers voxels where at least one original contrast was nonzero.

| Codec | Complete size (MB) | Bits/scalar | Full PSNR (dB) | Support PSNR (dB) | WT Dice |
| --- | ---: | ---: | ---: | ---: | ---: |
| Original input | 1,982.07 | — | — | — | 0.9399 |
| **HiReMRI** | 175.73 | 0.2083 | 40.03 | 32.23 | 0.9393 |
| 12-bit HEVC | 177.86 | 0.2108 | 43.24 | 35.43 | 0.9392 |
| JPEG2000 | 171.81 | 0.2036 | 36.01 | 29.10 | 0.4000 |
| TCM | 130.41 | 0.1546 | 36.54 | 28.88 | 0.3886 |
| ZFP | 136.00 | 0.1612 | 33.90 | 27.03 | 0.9169 |

*WT means whole tumor. Bits/scalar divides the total file size in bits by the number of original intensity values. Sizes use decimal MB. HiReMRI also requires 77.5 MB of shared receiver assets, accounted for separately.*

HiReMRI achieved **4.02 dB higher full-volume PSNR than JPEG2000** with **2.28% more bytes**. HEVC, including its transmitted foreground mask, achieved **3.21 dB higher PSNR than HiReMRI** with **1.22% more bytes**. HiReMRI and HEVC had nearly identical observed mean WT Dice (0.9393 and 0.9392). TCM and ZFP produced smaller files at their selected settings.

[Full fidelity and segmentation tables](docs/BENCHMARKS.md#central-setting-results) · [Separate four-examination runtime and memory benchmark](docs/RUNTIME_AND_SCOPE.md#fresh-process-timings)

### One model across four rates

Each of the five codecs ran at four settings on the same **27 examinations from 24 patients**, giving **20 measured operating points**. HiReMRI used the same learned weights at every rate. It varied the spacing between the discrete values available to the final correction.

[![Full-volume and support rate-distortion curves for all five codecs, followed by annotated tumor-region and spatial-gradient errors at the central settings.](docs/figures/figure_3_rate_distortion.png)](docs/figures/figure_3_rate_distortion.png)

*Panels a and b show how full-volume and foreground PSNR changed with file size. Panels c and d compare intensity error within annotated tumor regions and error in the intensity differences between neighboring voxels. Those two panels use each codec’s central setting. Enhancing-tumor intensity error covers the 23 patients and 26 examinations with a nonempty reference region.*

At its **lowest measured rate**, HiReMRI reached **39.60 dB**, compared with **37.68 dB** at JPEG2000’s **highest measured rate**. At those two endpoints, HiReMRI gained **1.92 dB** while using **23.4% fewer bytes**.

At the two codecs’ **central settings** on this subset, HiReMRI had **61.2% lower patient-mean squared error** in normalized intensities inside the annotated whole tumor, with **2.86% more bytes** than JPEG2000.

[All 20 points and segmentation curves](docs/BENCHMARKS.md#four-rates-per-codec) · [Tumor-region and spatial-gradient errors](docs/BENCHMARKS.md#regional-and-gradient-errors)

<a name="tumor-segmentation-from-recovered-volumes"></a>

## Following reconstruction into tumor segmentation

The fixed nnU-Net predicted tumor regions from each set of four images. The three examples below show how its predictions changed for individual examinations.

[![Three complete MRI examples comparing original inputs and five codecs: representative whole-tumor size, a small enhancing tumor, and a selected adverse HiReMRI case.](docs/figures/figure_5_visual_comparison.png)](docs/figures/figure_5_visual_comparison.png)

*Solid cyan outlines the annotation and dashed orange the prediction, both on the same original image. Each intensity row uses a common display window. The first example had a first-visit whole-tumor volume nearest the positive median. Among the remaining patients, the second had the smallest positive first-visit enhancing tumor. The third had the largest HiReMRI whole-tumor Dice decline across visits of the remaining patients. Scores and counts cover the full volume.*

- **Typical whole-tumor volume.** JPEG2000 and TCM produced predictions 3.53 and 3.56 times the annotated volume, respectively.
- **Small enhancing tumor.** The annotation contained 708 enhancing-tumor voxels. The segmenter predicted 416 on HiReMRI and none anywhere in the volume on JPEG2000 or TCM.
- **Selected adverse case.** Whole-tumor Dice fell from 0.7936 on the original input to 0.7897 on HiReMRI.

<a name="investigating-the-segmenters-preprocessing"></a>

### Tracing the segmenter’s input processing

ZFP had lower full-volume PSNR than JPEG2000 and TCM, yet much higher whole-tumor Dice. The segmenter recalculates its foreground mask, crop and intensity normalization for each input. A small reconstructed value in a previously zero background voxel can therefore change which voxels enter preprocessing.

[![The complete preprocessing investigation: filled-mask sizes, intensity normalization, false-positive locations, standardized T1 images and five segmentation overlays.](docs/figures/figure_6_preprocessing_analysis.png)](docs/figures/figure_6_preprocessing_analysis.png)

*Three JPEG2000 and two TCM reconstructions were inspected, covering four distinct examinations. In the shared case, the filled preprocessing mask was 5.41 times its original volume for JPEG2000 and 6.75 times for TCM. TCM's mean standardized T1 intensity inside the original mask shifted from about 0 to +2.34.*

In each of the five inspected reconstructions, **more than 98% of whole-tumor false positives lay inside the original filled mask**.

Crop and normalization changed together. A proposed follow-up would hold the decoded voxels fixed and vary the crop and normalization mask independently to measure their effects. [Inspection results and controlled follow-up](docs/DIAGNOSTICS.md#segmentation-preprocessing)

## Diagnosing the final coding stage

Four experiments on the 12 development examinations tested how rounding, the learned transforms and the coding probabilities affected reconstruction or rate.

- **Rounding and reconstruction.** Feeding unrounded coefficients to the final decoder improved PSNR by 1.24 dB over the refined reconstruction in an uncoded experiment. Refitting only its output layer on 24 training patients gave a 0.015 dB gain on the same archived refined symbols.
- **Joint fitting.** Fine-tuning the final encoder and decoder transforms on 128 training patients gained 0.36 dB on independently decoded files, with 4.35% more bytes.
- **Probability estimates.** For identical symbols and contexts, the tables used by the coder assigned 20.8% fewer modeled bits than the tables used during training. A proposed experiment would test whether using that estimate in training also reduces actual file sizes.

[Complete intervention controls and outcomes](docs/DIAGNOSTICS.md#final-stage-experiments)

<a name="scope-of-the-experiments"></a><a name="explore-the-research"></a>

## Research guide

| Guide | Evidence and technical detail |
| --- | --- |
| [Method](docs/METHOD.md) | Joint 3D transforms, residual coding, four causal passes, quantization, symbol refinement and the independent receiver |
| [Benchmarks](docs/BENCHMARKS.md) | Five-codec main comparison, four rates per codec on 27 examinations, regional errors and uncertainty |
| [Diagnostics](docs/DIAGNOSTICS.md) | Hierarchy and four interventions on 12 development examinations, plus case-level segmentation inspections |
| [Runtime and scope](docs/RUNTIME_AND_SCOPE.md) | 60 fresh encode/decode pairs on four examinations, hardware, memory and asset availability |

This exploratory evaluation used one fixed segmenter. Incomplete historical training records limit claims about cohort independence. [Study scope and training exposure](docs/RUNTIME_AND_SCOPE.md#study-scope)

<a name="run-the-public-components"></a>

## Inspect and run the released components

[Joint 3D model](src/bimamba_codec/models/cnn_hyperprior.py) · [First residual transform](src/side4_pilot/core.py) · [Second residual transform](src/side2_detail200/core.py) · [Array preprocessing](src/bimamba_codec/data/normalization.py) · [Phase-to-voxel mapping](src/clarity1/model.py) · [Scalar rANS encoder](src/bimamba_codec/codec/rans.py) and [decoder](src/bimamba_codec/codec/rans_decoder.py)

Run the component checks from the repository root with Python 3.11 or later.

```console
python -I -B tests/test_release_components.py
```

The unittest suite checks scalar coding and packaged reference records. With NumPy it round-trips four synthetic arrays through preprocessing. With CPU PyTorch it checks the placement of eight voxel values and verifies residual tensor shapes using meta tensors. To run just the standard-library checks, use `python -I -S -B tests/test_release_components.py`. The two package-dependent checks then appear as skips. [Quickstart with a six-integer coding example](docs/QUICKSTART.md)

Full trained MRI encoding and independent decoding use privately provisioned workers, verified weights, shared receiver assets and the pinned runtime. [Developer guide and dependencies](docs/DEVELOPER_GUIDE.md)

## Software citation and data credits

*HiReMRI (Hierarchical Residual MRI Compression): Source Components*. Version 0.1.0 [software]. [Versioned software release](https://github.com/AliSajedifar/HiReMRI/releases/tag/v0.1.0)

The software uses the Apache 2.0 license. The MRI panels show derived views from BraTS 2023 adult glioma under the dataset's noncommercial terms. [Software license](LICENSE) · [BraTS attribution, citations and figure terms](docs/RESULTS.md#data-and-credits)
