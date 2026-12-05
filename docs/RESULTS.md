# HiReMRI experiments and results

## Study design

The unit of storage was a complete examination file. The unit of analysis for image and segmentation quality was a patient. The study used aligned precontrast T1, contrast-enhanced T1, T2 and T2-FLAIR volumes from BraTS 2023 adult glioma. For each codec, a separate decoder read the examination file and wrote four volumes in native geometry.

| Comparison | Patients | Exams |
| --- | ---: | ---: |
| Development and refinement | 12 | 12 |
| Main cohort, one setting per codec | 170 | 189 |
| Multirate subset, four settings per codec | 24 | 27 |
| Runtime subset, three repetitions per codec | 4 | 4 |

The multirate subset retained all visits of each selected main-cohort patient, giving 20 measured operating points on the same examinations. Four of those patients supplied one examination each for timing. Some inherited components lack complete training records, so independence from all historical training could not be established.

## Five codecs at their achieved rates

The [central-setting table](../README.md#how-did-the-complete-codec-compare) compares joint 3D HiReMRI, 12-bit monochrome HEVC per contrast, JPEG2000 per axial slice, the four-contrast slice codec TCM and 3D ZFP per contrast. TCM and ZFP reached lower rates at their selected settings. The smaller multirate experiment is the basis for comparisons across settings.

The numerator for rate included coded streams, geometry, intensity mappings, transmitted masks and framing. At its central setting HiReMRI stored 175.73 MB across the main cohort, an 11.3-fold reduction from 1.98 GB of already compressed source NIfTI files. The 77.5 MB of shared receiver assets served all four HiReMRI settings and were accounted for separately.

For PSNR, the study averaged normalized squared intensity error across contrasts and visits within each patient, converted each patient's error to decibels, then averaged patients. Full-volume scoring included the native background and excluded padding. HEVC gained 3.208 dB over HiReMRI for 1.215% more bytes. HiReMRI gained 4.02 dB over JPEG2000 for 2.28% more bytes.

One frozen 3D nnU-Net predicted tumors separately on original images and on decoded images. Each prediction was scored against the reference annotation. The mean paired whole-tumor Dice difference for HiReMRI minus HEVC was +0.00004 (nominal 95% patient-bootstrap interval −0.00032 to +0.00037, 2,000 draws). Tumor-core and enhancing-tumor means slightly favored HEVC. The comparison had no prespecified equivalence margin or clinical endpoint.

## What did each correction add?

![Mean full-volume PSNR on 12 development examinations: base 27.82, first correction 34.43, second correction 39.77 and refinement 40.19 dB.](figures/stages.svg)

*Each point averages the same 12 patients. The first two reconstructions came from the complete unrefined file. Their standalone file sizes were unmeasured.*

The final comparison changed only the encoder's choice of integer symbols. It tried neighboring values against reconstruction error and modeled coding cost. The decoder and its probability tables stayed fixed. All 12 paired files became smaller and all 12 reconstructions gained PSNR. Total storage fell from 11,079,535 to 10,938,463 bytes, with a mean gain of 0.426 dB. In three timed pairs, mean encoding time rose from 69.9 to 104.4 seconds. The receiver reads the selected symbols without repeating the search.

To redraw this figure from the repository root with Python and Matplotlib, run `python docs/figures/plot_stages.py`. The inputs are four saved means. [Plot data](figures/stages.csv) · [Plotting code](figures/plot_stages.py)

## What reached the segmenter?

At their central settings, JPEG2000 and TCM had lower whole-tumor Dice than ZFP even though both had higher full-volume PSNR. To investigate, the study traced preprocessing in three JPEG2000 examinations and two TCM examinations, with one examination in common. The segmenter derived a new mask, crop and intensity normalization from each decoded input. HiReMRI's transmitted support mask serves a different purpose. The codec uses it to restore the zero background.

In the inspected JPEG2000 and TCM inputs the filled preprocessing mask expanded, yet over 98% of whole-tumor false positives in each reconstruction fell **inside the original filled mask**. That locates the errors relative to preprocessing. It does not identify healthy tissue or isolate a cause. Crop and normalization changed together. A follow-up could hold the decoded voxels fixed and vary the crop and normalization mask independently. Comparable intermediate measurements were unavailable for ZFP.

## Runtime on one host

On the same Xeon/L4 host, HiReMRI used CPU and GPU and took **139.21 s to encode and 61.85 s to decode**. CPU-only HEVC took **10.31 s and 7.88 s**, respectively. These are medians of four examination medians, each based on three fresh processes per direction. Each timer included startup, local I/O and required cleanup. The runtime subset reached 0.2376 bits/scalar for HiReMRI and 0.2576 for HEVC. Across the five codecs and 60 encode/decode pairs, all 240 decoded volumes matched their respective archived lossy reconstructions byte for byte.

## What limited the final residual stage?

Four development experiments varied different parts of the codec. Only the joint fine-tuning comparison below measured a change in complete-file size.

| Intervention | Control and observation |
| --- | --- |
| Bypass rounding | Giving the fixed decoder continuous coefficients raised PSNR 1.24 dB above the selected refined images. These coefficients had no measured file rate. |
| Refit the output layer | On the same refined integer symbols, a layer refitted on 24 training patients gained 0.015 dB on average. |
| Fine-tune analysis and synthesis | Training on 128 patients gained 0.36 dB on the 12 development examinations and increased complete-file bytes by 4.35%. Each encoder refined symbols for its own decoder. |
| Change the probability model | On identical initial symbols and contexts, the deployed empirical tables assigned 14.78 million fewer modeled bits (20.8%) than the logistic training tables. Actual file savings were not measured in this comparison. |

[Codec method and source map](METHOD.md) · [Run the public component example](QUICKSTART.md)

## Data and credits

Data used in this publication were obtained as part of the Brain Tumor Segmentation (BraTS) Challenge project through Synapse ID: [syn51156910](https://www.synapse.org/brats2023).

The measurements and redrawn stage plot summarize this project's noncommercial research on the BraTS 2023 adult glioma training release. The project's Apache 2.0 license covers its software. The source data are subject to the organizers' post-challenge terms and CC BY-NC 4.0. [Versioned dataset](https://www.synapse.org/Synapse:syn51514132.1) · [Data access and citation terms](https://www.synapse.org/Synapse:syn51156910/wiki/627000) · [CC BY-NC 4.0](https://creativecommons.org/licenses/by-nc/4.0/)

- [BraTS 2023 Cluster of Challenges](https://zenodo.org/records/7837974) · [Karargyris et al., MedPerf (2023)](https://doi.org/10.1038/s42256-023-00652-2).
- [Baid et al., BraTS benchmark (2021)](https://arxiv.org/abs/2107.02314) · [Menze et al., multimodal segmentation benchmark (2015)](https://doi.org/10.1109/TMI.2014.2377694) · [Bakas et al., glioma annotations (2017)](https://doi.org/10.1038/sdata.2017.117).
- TCIA preoperative segmentation labels and radiomic features for [TCGA-GBM](https://doi.org/10.7937/K9/TCIA.2017.KLXWJJ1Q) and [TCGA-LGG](https://doi.org/10.7937/K9/TCIA.2017.GJQ7R0EF).
