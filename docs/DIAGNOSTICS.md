# What the residual stages and the segmenter contributed

## Reconstruction hierarchy

The same 12 development patients each contributed one examination. For the first two readouts, the decoder stopped partway through the complete unrefined file. For the last two, independent decoders reconstructed the respective final streams. One measured file rate therefore belongs to each complete variant. [Figure 2 with all four panels](../README.md#hierarchical-reconstruction-and-symbol-refinement)

The illustrated examination was nearest the median PSNR gain from the base to the second correction (ties resolved by roster order), and the image shows its first axial slice with maximal annotated whole-tumor area.

| Readout | Full PSNR (dB) | Support PSNR (dB) | Full SSIM | Support SSIM | Complete bytes | Bits/scalar |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Base | 27.82 | 20.00 | 0.9122 | 0.5079 | — | — |
| After first correction | 34.43 | 26.61 | 0.9765 | 0.8726 | — | — |
| After second correction | 39.77 | 31.95 | 0.9893 | 0.9387 | 11,079,535 | 0.2068 |
| After symbol refinement | 40.19 | 32.38 | 0.9898 | 0.9412 | 10,938,463 | 0.2042 |

The first correction gained 6.61 dB and the second 5.34 dB. Searching the final-pass integers raised mean full-volume PSNR a further 0.426 dB (post hoc nominal 95% patient-bootstrap interval 0.39–0.47 dB). All twelve pairs improved in both quality and file size. The byte reduction was 141,072, or 1.27% of the unrefined total.

| Operation | Unrefined mean (s) | Refined mean (s) | Paired change (s) |
| --- | ---: | ---: | ---: |
| Encode | 69.9 | 104.4 | +34.51 |
| Decode | 49.4 | 49.5 | +0.11 |

These times cover three prespecified development examinations on an L4. Only the encoder runs the symbol search. [Independent four-examination runtime benchmark](RUNTIME_AND_SCOPE.md#fresh-process-timings)

## Segmentation preprocessing

The [three illustrated examples](../README.md#tumor-segmentation-from-recovered-volumes) were selected in order by first-visit whole-tumor volume nearest the positive median, smallest positive first-visit enhancing tumor among the remaining patients, and largest HiReMRI whole-tumor Dice decline across visits of the remaining patients. Each example shows the first axial slice with maximal annotated area for its selected tumor region. In the typical whole-tumor example the JPEG2000 and TCM predictions extended well beyond the annotation. In the small enhancing-tumor example both methods predicted no enhancing tumor. A separate inspection traced what the segmenter received.

[![Figure 6. Filled mask and crop investigation, T1 normalization statistics, false positives and five whole-tumor overlays in a shared examination.](figures/figure_6_preprocessing_analysis.png)](figures/figure_6_preprocessing_analysis.png)

*Figure 6. Panels a–d describe the examination shared by the JPEG2000 and TCM inspections. Panel e overlays all five whole-tumor predictions on the same axial T2-FLAIR image, windowed at 150–2,524 source intensity units. The solid reference and dashed predictions share a 168 × 168 mm field.*

The segmenter recomputes its filled nonzero mask, crop and normalization from each input. HiReMRI's transmitted support mask instead restores the codec's zero background. Three JPEG2000 examinations and two TCM examinations were inspected, covering four distinct examinations.

| Input | Observation in the inspection |
| --- | --- |
| HiReMRI and HEVC | In the three examinations matched to JPEG2000, the filled preprocessing mask matched the original-input mask. |
| JPEG2000 | The filled mask occupied 4.67–5.41 times the original mask volume. In each inspection, 98.33–99.64% of WT false positives lay inside the original filled mask. |
| TCM | The mask and crop expanded to the whole grid in both examinations. Inside the original mask, 99.65–99.98% of WT false positives were observed. |

In the shared examination the mask-volume ratios were 5.41 for JPEG2000 and 6.75 for TCM. Across the same original-mask voxels, the mean standardized precontrast T1 intensity moved from approximately zero on original input to +2.34 on TCM. These observations locate false positives and document concurrent changes in input processing. They do not identify tissue type or establish what caused the cohort-wide Dice differences. ZFP lacked comparable preprocessing measurements.

## Final-stage experiments

These interventions use four different controls on the same 12 development examinations. Each PSNR change is a mean paired difference calculated before rounding.

| Intervention | Control | Observed fidelity | What was measured about rate |
| --- | --- | --- | --- |
| Supply continuous second-stage coefficients to the frozen decoder | Earlier stages fixed, with initial or refined integers as the reference | 41.43 dB, +1.66 dB over initial symbols and +1.24 dB over refined output | Uncoded reconstruction. There is no measured file size for the continuous coefficients. |
| Refit only the synthesis output layer on 24 training patients | Compare both output layers on the same integers | +0.050 dB on initial symbols (12/12 improved), +0.015 dB on refined symbols (10/12 improved) | Both reconstructions reused existing symbols. |
| Fine-tune final analysis and synthesis on 128 training patients | Selected HiReMRI, with each encoder choosing symbols for its own decoder | +0.36 dB on average, with gains in all four contrasts for all twelve patients | Independent complete files grew from 10.94 to 11.41 MB (+4.35%), or 0.2042 to 0.2131 bits/scalar. |
| Score identical initial symbols and contexts under two families of probability tables | Logistic tables used during training versus empirical tables used by the coder | The reconstructed image was fixed | Empirical tables assigned 56.16 million modeled bits versus 70.94 million, a reduction of 14.78 million (20.8%). |

The 20.8% reduction is in total modeled cost across 43,786,848 identical initial symbols and contexts, while the deployed empirical and training-time logistic tables agreed on the direction of the estimated cost change for 21,885,161 of 21,890,784 legal one-step proposals in the final coding pass (99.9743%).

## Proposed controlled follow-ups

1. **Training probabilities.** Start two fits from the same weights and hold the patients, trainable layers, update count and deployed coder fixed. Change only the rate estimate used during fitting. Compare independently decoded files at several achieved rates to test whether a better estimate translates to smaller files at a given fidelity.
2. **Crop and normalization.** Keep decoded voxels and segmentation weights fixed. Independently vary the crop and the mask used to estimate intensity statistics, recomputing statistics from the same voxels in each chosen mask. Record intermediate masks and region-specific predictions, including the missing ZFP measurements.

These are proposed experiments. [Benchmark tables and uncertainty](BENCHMARKS.md) · [Data and figure credits](RESULTS.md#data-and-credits)
