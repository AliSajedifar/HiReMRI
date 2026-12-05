# HiReMRI

## Joint 3D compression of four-contrast brain MRI with hierarchical residual coding

HiReMRI uses lossy compression to store four aligned volumes together (precontrast T1, contrast-enhanced T1, T2 and T2-FLAIR). A shared 3D base represents the examination, and two learned residual stages correct it. The encoder reconstructs each stage locally and measures the remaining image error before coding the next correction. An independent receiver reads one examination file and reconstructs the four volumes in their original geometry.

- **11.3× storage reduction** from **1,982.07 MB** of compressed source NIfTI files to **175.73 MB**, across **189 examinations from 170 patients**.
- **40.03 dB full-volume PSNR and 0.9896 full-volume SSIM** at **0.2083 bits per original scalar intensity**.
- **0.9393 mean whole-tumor Dice** with a fixed nnU-Net, compared with **0.9399 on original inputs**.
- **One set of HiReMRI weights, four measured operating points** on a 27-examination subset. The two residual encoders and decoders together use **72,704 learned parameters**, about **0.64%** of the 11.43 million coefficients in the image transforms, hyperprior and causal probability network.

File sizes use decimal MB and include everything transmitted for each examination. The 77.5 MB of shared receiver assets are accounted for separately.

## Research and engineering contributions

- **Joint volumetric coding.** A four-contrast 3D representation and two successive residual stages direct coded corrections to the errors remaining in the receiver's images.
- **Deterministic symbol refinement.** A discrete search in the final causal pass uses a fixed probability context and 125 spatial color classes to evaluate local changes at the encoder.
- **Complete-file evaluation.** Five codecs are compared at their achieved rates using independent decodes, patient-level image and segmentation measurements, and a separate execution benchmark.
- **Investigation of downstream behavior.** The study traces how decoded inputs interact with the fixed segmenter's masking, cropping and intensity normalization.

## How HiReMRI reconstructs an examination

[![Figure 1. The original HiReMRI architecture, including the three coding grids, local decoding, examination file, shared receiver and encoder-side symbol refinement.](docs/figures/figure_1_architecture.png)](docs/figures/figure_1_architecture.png)

*Figure 1. The base representation uses a one-sixteenth-resolution grid. The first and second residual stages use quarter- and half-resolution grids, and each synthesizes full-resolution corrections. The file carries the coded representations, support, scales and geometry. Shared decoding models and probability tables serve multiple examinations.*

## Hierarchical reconstruction and symbol refinement

The two residual corrections increased mean full-volume PSNR by **11.95 dB** on the 12 development examinations. The first correction added **6.61 dB** and the second added **5.34 dB**, recovering further detail after the first stage had already improved the four volumes.

[![Figure 2. All four manuscript panels showing stage fidelity, paired changes in rate and quality, operation timing, and MRI reconstruction from the base through both corrections and final refinement.](docs/figures/figure_2_hierarchical_reconstruction.png)](docs/figures/figure_2_hierarchical_reconstruction.png)

*Figure 2. Panel d follows T2-FLAIR and contrast-enhanced T1 in the examination nearest the median gain from the base to the second correction. It uses the first axial slice of maximal annotated whole-tumor area and one original display window per contrast across all stages.*

| Reconstruction | Full-volume PSNR (dB) | Original-support SSIM |
| --- | ---: | ---: |
| Joint base | 27.82 | 0.5079 |
| First residual correction | 34.43 | 0.8726 |
| Second residual correction | 39.77 | 0.9387 |
| After symbol refinement | **40.19** | **0.9412** |

*The same 12 patients contribute one development examination each. The base and first-corrected images are intermediate decoder outputs. Their standalone file rates were unmeasured.*

Final symbol refinement produced a **smaller complete file and higher PSNR in all 12 examinations**. It added **0.43 dB** on average and reduced total file bytes by **1.27%**. The receiver decodes the chosen symbols directly. In the three timed pairs, mean encoding time rose from 69.9 to 104.4 s. Mean decoding time was 49.4 s before refinement and 49.5 s after it.

<a name="how-did-the-complete-codec-compare"></a>

## Complete-codec evaluation

Five codecs encoded the same **189 examinations from 170 patients** at their selected central settings. Rates include the complete files. Image and segmentation quality give each patient equal weight. Whole-tumor (WT) predictions from every input are scored against the same annotations.

| Codec | Size (MB) | Bits/scalar | Full PSNR (dB) | Support SSIM | WT Dice | WT HD95 (mm) | Encode / decode (s)¹ |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Original input | 1,982.07 | — | — | — | 0.9399 | 7.29 | — |
| **HiReMRI** | **175.73** | **0.2083** | **40.03** | **0.9397** | **0.9393** | **7.34** | **139.21 / 61.85** |
| 12-bit HEVC | 177.86 | 0.2108 | 43.24 | 0.9629 | 0.9392 | 7.36 | 10.31 / 7.88 |
| JPEG2000 | 171.81 | 0.2036 | 36.01 | 0.8672 | 0.4000 | 74.27 | 8.51 / 6.97 |
| TCM | 130.41 | 0.1546 | 36.54 | 0.8831 | 0.3886 | 74.20 | 32.44 / 42.09 |
| ZFP | 136.00 | 0.1612 | 33.90 | 0.8297 | 0.9169 | 8.16 | 3.10 / 6.99 |

*¹ Times are medians from a separate four-examination benchmark with three fresh repetitions on the same Xeon/L4 host. HiReMRI and TCM used the L4. HEVC, JPEG2000 and ZFP ran on CPU. Support SSIM measures structural similarity on original-image support. HD95 is the 95th-percentile Hausdorff distance.* [Timing-subset rates and memory](docs/RUNTIME_AND_SCOPE.md#fresh-process-timings)

HiReMRI achieved **4.02 dB higher PSNR than JPEG2000** for **2.28% more bytes**. The 12-bit HEVC pipeline, including transmitted support, achieved **3.21 dB higher PSNR than HiReMRI** for **1.22% more bytes**. The two codecs' observed mean WT Dice values were **0.9393 and 0.9392**. TCM and ZFP operated at lower central rates. The multirate study provides four achieved points per codec on the same 27 examinations. [Full fidelity, segmentation and rate–distortion results](docs/BENCHMARKS.md)

## Tumor segmentation from recovered volumes

A fixed nnU-Net achieved mean WT Dice of **0.9399 on original images and 0.9393 on HiReMRI reconstructions**. The visual comparisons show reconstructed intensities alongside predicted tumor contours in three examinations selected by predefined rules.

[![Figure 5. All three original manuscript examples showing reconstructed MRI intensities and tumor contours for original inputs and five codecs.](docs/figures/figure_5_visual_comparison.png)](docs/figures/figure_5_visual_comparison.png)

*Figure 5. The selections were the first-visit whole-tumor volume closest to the positive median, the smallest positive first-visit enhancing tumor among remaining patients, and the largest HiReMRI whole-tumor Dice decline among the remaining visits. Each row uses a common display window. Cyan contours show the annotation and dashed orange contours the prediction. Dice measures the full volume.*

### Investigating the segmenter's preprocessing

The codecs' ranking by whole-volume PSNR differed from their ranking by WT Dice. ZFP had lower central-setting PSNR than JPEG2000 and TCM, yet higher WT Dice. The study investigated input processing in three JPEG2000 examinations and two TCM examinations, with one examination in common.

[![Figure 6. The complete preprocessing investigation, including mask sizes, normalization statistics, false-positive locations, standardized T1 and all five image comparisons.](docs/figures/figure_6_preprocessing_analysis.png)](docs/figures/figure_6_preprocessing_analysis.png)

*Figure 6. Three JPEG2000 and two TCM examinations were inspected. In the one examination shared by both inspections, the filled preprocessing mask expanded by **5.41× for JPEG2000** and **6.75× for TCM**. For TCM, mean standardized precontrast T1 inside the original filled mask shifted from approximately **0 to +2.34**. In each inspected JPEG2000 and TCM reconstruction, more than **98% of WT false positives** lay inside the original filled mask.*

Crop and normalization changed together. Varying them independently on the same decoded voxels would test which change affects the prediction. [Case analysis and further experiments](docs/DIAGNOSTICS.md)

## Scope of the experiments

| Study | Coverage | Measurements |
| --- | --- | --- |
| Main comparison | 170 patients, 189 examinations, 5 codecs | Complete-file rates, full-volume and support fidelity, tumor segmentation |
| Multirate and regional analysis | 24 patients, 27 examinations | 20 measured operating points, tumor-region errors and spatial gradients |
| Hierarchy and final-stage experiments | 12 development patients and examinations | Reconstruction stages, refinement, quantization, output-layer refit, joint fine-tuning and probability-table costs |
| Runtime and memory | 4 examinations, 3 repetitions per codec | 60 fresh encode/decode pairs on one host |

The multirate and runtime studies use subsets of the main cohort. The development set supplies the controlled interventions. Some inherited training exposure is unknown. The segmentation results describe one fixed model, and clinical equivalence was unevaluated. [Study populations, settings and uncertainty](docs/BENCHMARKS.md)

## Explore the research

| Guide | What it explains |
| --- | --- |
| [Method](docs/METHOD.md) | 3D transforms, residual coding, entropy model, quantization, symbol search and the independent receiver |
| [Benchmarks](docs/BENCHMARKS.md) | Complete metric tables, study design, 20 operating points, original rate–distortion and segmentation figures |
| [Diagnostics](docs/DIAGNOSTICS.md) | Hierarchy, final-stage interventions, preprocessing observations and proposed follow-up experiments |
| [Runtime and scope](docs/RUNTIME_AND_SCOPE.md) | Execution times, memory, hardware, data and training provenance, and current software availability |

## Run the public components

The source release includes array preprocessing, residual-transform definitions and phase mapping, selected neural and entropy components, and a scalar rANS encoder and decoder. Run the example from the repository root with Python 3.11 or later.

```console
python -I -S -B examples/rans_roundtrip.py 0 1 1 0 2 -1
```

This standard-library example encodes and exactly recovers six integers. Full MRI encoding and independent decoding use privately provisioned workers, verified weights, shared receiver assets and the pinned runtime. [Quickstart](docs/QUICKSTART.md) · [Developer guide](docs/DEVELOPER_GUIDE.md)

## Software citation and data credits

*HiReMRI (Hierarchical Residual MRI Compression): Source Components*. Version 0.1.0 [software]. [Versioned software release](https://github.com/AliSajedifar/HiReMRI/releases/tag/v0.1.0)

The software uses the Apache 2.0 license. The MRI panels show derived views from BraTS 2023 adult glioma, distributed under the dataset's noncommercial terms. The figures were rasterized from the original artwork for display. [Software license](LICENSE) · [BraTS attribution, citations and figure terms](docs/RESULTS.md#data-and-credits)
