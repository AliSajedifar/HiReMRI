# Complete-codec benchmarks

These are historical study measurements. The [public codec check](QUICKSTART.md) uses one synthetic examination with a versioned public header. Its file size and quality are reported separately.

## Study populations

The study roster comprised three distinct groups of patients, with 850 assigned to training, 113 to development and 170 to the main evaluation. All visits from each patient stayed in the same group. We selected codec settings using 12 of the 113 development patients.

| Comparison | Patients | Examinations | Purpose |
| --- | ---: | ---: | --- |
| Codec development | 12 | 12 | Select central settings, compare reconstruction stages and test final-stage interventions |
| Main cohort | 170 | 189 | Evaluate five codecs at one selected setting each |
| Multirate subset | 24 | 27 | Evaluate four settings per codec and measure regional errors at the central settings |
| Runtime subset | 4 | 4 | Time three fresh encode/decode pairs per codec and examination |

The main cohort included 151 patients with one visit and 19 with two. The multirate subset retained all visits of 21 single-visit and three two-visit patients. Four first visits supplied the runtime subset. [Study scope and segmentation protocol](RUNTIME_AND_SCOPE.md#study-scope)

## Coding domains and settings

| Codec | Unit encoded | Central setting | Transmitted support and receiver |
| --- | --- | --- | --- |
| HiReMRI | Four contrasts jointly in 3D | Final-stage step factor 1.0 | Original support mask. The same 77.5 MB of shared assets serves all four rates. |
| HEVC | One 12-bit monochrome axial sequence per contrast | QP 21 | Original support mask. FFmpeg decodes the four streams. |
| JPEG2000 | Each signed 16-bit axial slice separately, irreversible 9/7 wavelet | Target ratio 76.19048 | No support mask. OpenJPEG decodes the slices. |
| TCM | Four contrasts jointly within each axial slice | Checkpoint C11000 | No support mask. The central receiver model occupies 182.0 MB. Each rate uses a distinct checkpoint. |
| ZFP | Each contrast independently in 3D floating-point blocks | Accuracy tolerance 2.0 | No support mask. The receiver uses the ZFP library. |

Selection used measured development file sizes around the HiReMRI reference budget. HEVC and JPEG2000 approached that budget. TCM and ZFP operated below it at their selected points. All comparisons below use the rates the implementations actually reached.

## Central-setting results

Each file includes all examination-specific streams, intensity mappings, geometry, masks used by that codec and container overhead. Rate is eight times total complete bytes divided by 6,749,568,000 original intensities. Receiver assets installed once are counted separately. The original compressed NIfTI files occupied 1,982,067,614 bytes.

| Codec | Complete bytes | Bits/scalar | Full PSNR (dB) | Support PSNR (dB) | Full SSIM | Support SSIM |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| HiReMRI | 175,727,580 | 0.208283 | 40.029 | 32.225 | 0.9896 | 0.9397 |
| HEVC | 177,862,735 | 0.210814 | 43.237 | 35.433 | 0.9936 | 0.9629 |
| JPEG2000 | 171,806,997 | 0.203636 | 36.005 | 29.105 | 0.9410 | 0.8672 |
| TCM | 130,411,491 | 0.154572 | 36.545 | 28.876 | 0.9782 | 0.8831 |
| ZFP | 136,000,491 | 0.161196 | 33.901 | 27.026 | 0.9636 | 0.8297 |

A fixed full-resolution 3D nnU-Net (ResEnc-M, epoch 250) segmented original and decoded inputs independently. Each prediction was compared with the same reference annotation. WT denotes whole tumor, TC tumor core and ET enhancing tumor. Dice measures overlap. HD95 measures the larger of the two directed, surface-area-weighted 95th-percentile boundary distances in mm.

| Input | WT Dice | TC Dice | ET Dice | WT HD95 (mm) | TC HD95 (mm) | ET HD95 (mm) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Original input | 0.9399 | 0.9133 | 0.8644 | 7.29 | 5.20 | 13.16 |
| HiReMRI | 0.9393 | 0.9125 | 0.8611 | 7.34 | 5.22 | 13.20 |
| HEVC | 0.9392 | 0.9141 | 0.8627 | 7.36 | 5.18 | 13.19 |
| JPEG2000 | 0.4000 | 0.7189 | 0.7064 | 74.27 | 54.90 | 33.19 |
| TCM | 0.3886 | 0.7086 | 0.6993 | 74.20 | 58.55 | 33.27 |
| ZFP | 0.9169 | 0.8811 | 0.8331 | 8.16 | 7.68 | 16.31 |

HiReMRI minus HEVC gave a mean paired WT Dice difference of +0.00004 (nominal 95% interval −0.00032 to +0.00037). TC and ET means slightly favored HEVC. The study specified no equivalence margin.

## Four rates per codec

The 20 points below cover the same 27 examinations and 964,224,000 original scalar intensities per point. **Bold settings** identify the central setting within this subset. The setting is HiReMRI's final-stage step multiplier, HEVC QP, JPEG2000 target ratio, TCM checkpoint or ZFP tolerance.

[![Figure 3. Full and support PSNR versus achieved rate, plus tumor-region and spatial-gradient errors at the five central settings.](figures/figure_3_rate_distortion.png)](figures/figure_3_rate_distortion.png)

*Figure 3. Lines join measured settings. The lower panels compare central-setting errors in annotated regions and neighboring-voxel differences.*

| Codec | Setting | Complete bytes | Bits/scalar | Full PSNR (dB) | Support PSNR (dB) | Full SSIM | Support SSIM |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| HiReMRI | 1.25 | 23,072,041 | 0.191425 | 39.604 | 31.868 | 0.9883 | 0.9331 |
| HiReMRI | 1.125 | 24,064,403 | 0.199658 | 39.853 | 32.117 | 0.9890 | 0.9374 |
| HiReMRI | **1.0** | 25,223,939 | 0.209279 | 40.092 | 32.356 | 0.9898 | 0.9417 |
| HiReMRI | 0.8 | 27,580,960 | 0.228834 | 40.423 | 32.687 | 0.9908 | 0.9479 |
| HEVC | 23 | 21,391,752 | 0.177484 | 41.783 | 34.047 | 0.9917 | 0.9534 |
| HEVC | 22 | 23,724,726 | 0.196840 | 42.586 | 34.850 | 0.9929 | 0.9601 |
| HEVC | **21** | 26,096,586 | 0.216519 | 43.366 | 35.630 | 0.9939 | 0.9657 |
| HEVC | 18 | 34,317,046 | 0.284723 | 45.909 | 38.173 | 0.9964 | 0.9794 |
| JPEG2000 | 95.13304 | 20,078,552 | 0.166588 | 34.541 | 27.798 | 0.9214 | 0.8382 |
| JPEG2000 | 85.08958 | 22,196,349 | 0.184159 | 35.287 | 28.496 | 0.9319 | 0.8557 |
| JPEG2000 | **76.19048** | 24,522,959 | 0.203463 | 36.035 | 29.197 | 0.9415 | 0.8717 |
| JPEG2000 | 60.88515 | 30,110,562 | 0.249822 | 37.682 | 30.754 | 0.9584 | 0.9021 |
| TCM | 8x6000 | 7,266,541 | 0.060289 | 35.232 | 27.714 | 0.9706 | 0.8556 |
| TCM | A7000 | 9,946,705 | 0.082526 | 35.649 | 28.054 | 0.9742 | 0.8650 |
| TCM | B9000 | 14,466,397 | 0.120025 | 36.143 | 28.559 | 0.9756 | 0.8754 |
| TCM | **C11000** | 18,753,269 | 0.155593 | 36.534 | 28.933 | 0.9779 | 0.8832 |
| ZFP | 4.0 | 12,585,001 | 0.104416 | 30.640 | 23.830 | 0.9402 | 0.7259 |
| ZFP | **2.0** | 19,423,497 | 0.161153 | 33.868 | 27.033 | 0.9635 | 0.8321 |
| ZFP | 1.0 | 30,967,705 | 0.256934 | 37.766 | 30.806 | 0.9813 | 0.9113 |
| ZFP | 0.5 | 47,320,857 | 0.392613 | 42.304 | 35.207 | 0.9920 | 0.9602 |

HEVC had higher PSNR across the overlapping measured rate range. TCM's four checkpoints all used fewer bits per scalar than the lowest-rate HiReMRI point. ZFP achieved its highest PSNR at the most expensive of the 20 measured settings.

[![Figure 4. Patient-paired Dice differences on the main cohort and three Dice-versus-rate plots with enlarged HiReMRI and HEVC comparisons.](figures/figure_4_segmentation.png)](figures/figure_4_segmentation.png)

*Figure 4. Panel a uses the main cohort. Panels b–d use the multirate subset and show the original-input reference. Each detail axis has its own Dice range.*

The original-input row below gives the segmentation reference for these same 27 examinations. Each patient's visits are averaged first, then all 24 patients receive equal weight. The 20 codec settings follow.

| Codec | Setting | WT Dice | TC Dice | ET Dice | WT HD95 (mm) | TC HD95 (mm) | ET HD95 (mm) |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Original input | Reference | 0.9537 | 0.9307 | 0.8628 | 2.83 | 1.98 | 17.05 |
| HiReMRI | 1.25 | 0.9528 | 0.9300 | 0.8596 | 2.91 | 1.96 | 17.05 |
| HiReMRI | 1.125 | 0.9529 | 0.9304 | 0.8593 | 2.89 | 1.97 | 17.05 |
| HiReMRI | **1.0** | 0.9532 | 0.9305 | 0.8599 | 2.89 | 1.97 | 17.09 |
| HiReMRI | 0.8 | 0.9532 | 0.9308 | 0.8605 | 2.88 | 1.93 | 17.11 |
| HEVC | 23 | 0.9527 | 0.9304 | 0.8600 | 3.01 | 1.96 | 17.09 |
| HEVC | 22 | 0.9531 | 0.9311 | 0.8608 | 2.89 | 1.96 | 17.10 |
| HEVC | **21** | 0.9531 | 0.9308 | 0.8617 | 2.95 | 1.96 | 17.05 |
| HEVC | 18 | 0.9534 | 0.9309 | 0.8620 | 2.88 | 1.96 | 17.08 |
| JPEG2000 | 95.13304 | 0.3941 | 0.7071 | 0.7077 | 78.42 | 58.18 | 50.38 |
| JPEG2000 | 85.08958 | 0.3976 | 0.7108 | 0.6690 | 78.37 | 57.80 | 65.89 |
| JPEG2000 | **76.19048** | 0.4002 | 0.7117 | 0.6742 | 78.36 | 57.59 | 65.83 |
| JPEG2000 | 60.88515 | 0.4063 | 0.7127 | 0.6796 | 78.05 | 56.01 | 65.77 |
| TCM | 8x6000 | 0.3843 | 0.6989 | 0.6775 | 78.32 | 64.76 | 37.68 |
| TCM | A7000 | 0.3870 | 0.6997 | 0.6805 | 78.27 | 60.68 | 37.94 |
| TCM | B9000 | 0.3900 | 0.7031 | 0.7046 | 78.22 | 64.34 | 36.43 |
| TCM | **C11000** | 0.3881 | 0.7007 | 0.7013 | 78.21 | 63.06 | 36.18 |
| ZFP | 4.0 | 0.9418 | 0.8824 | 0.8056 | 2.89 | 3.96 | 18.14 |
| ZFP | **2.0** | 0.9456 | 0.8892 | 0.8264 | 2.38 | 3.90 | 17.81 |
| ZFP | 1.0 | 0.9471 | 0.8918 | 0.8329 | 2.81 | 3.83 | 17.84 |
| ZFP | 0.5 | 0.9475 | 0.8923 | 0.8345 | 2.40 | 3.78 | 17.79 |

## Regional and gradient errors

At each codec's central setting, normalized intensity error was measured within the annotated region. Gradient error compares one-voxel intensity differences inside original support, averaged over three axes or measured along the superior–inferior axis alone. The table gives patient-mean squared errors in units of 10⁻³. Lower is better. WT, TC and gradients cover 24 patients and 27 examinations. ET intensity analysis covers 23 patients and 26 examinations with a nonempty reference ET.

| Codec | WT nMSE | TC nMSE | ET nMSE | Three-axis gradient | Superior–inferior gradient |
| --- | ---: | ---: | ---: | ---: | ---: |
| HiReMRI | 0.4546 | 0.5670 | 0.6376 | 0.8557 | 0.7814 |
| HEVC | 0.2276 | 0.2603 | 0.2809 | 0.3894 | 0.3228 |
| JPEG2000 | 1.1720 | 1.4731 | 1.6274 | 1.4188 | 1.2419 |
| TCM | 1.4873 | 2.3224 | 2.6577 | 1.3873 | 0.8589 |
| ZFP | 1.6931 | 2.0469 | 2.2620 | 2.5818 | 2.3994 |

HEVC had the smallest regional intensity errors. HiReMRI had lower errors than JPEG2000, TCM and ZFP in each of the three tumor regions. Regional PSNR was averaged in decibels across eligible patients.

| Codec | WT PSNR (dB) | TC PSNR (dB) | ET PSNR (dB) |
| --- | ---: | ---: | ---: |
| HiReMRI | 33.742 | 32.831 | 32.245 |
| HEVC | 36.585 | 36.011 | 35.640 |
| JPEG2000 | 29.675 | 28.709 | 28.167 |
| TCM | 28.945 | 27.242 | 26.403 |
| ZFP | 27.890 | 27.109 | 26.617 |

## Measurement and uncertainty

Fidelity scoring reopened the four native FP32 reconstructions and used the original contrast-specific intensity scales. The full volume includes native background and excludes padding. Original-image support is the union of nonzero voxels across the four original contrasts. For PSNR, contrast and visit mean squared errors were averaged within each patient before conversion to dB (normalized peak one). The cohort mean then gave each patient equal weight. SSIM used an 11 × 11 × 11 Gaussian window (σ = 1.5 voxels). The support version averages the same similarity map over centers inside original support.

For segmentation, visits were averaged within each patient. A pair of empty masks received Dice 1 and HD95 0 mm. Exactly one empty mask received Dice 0 and the prespecified HD95 penalty of 374 mm. All 27 multirate examinations contributed to segmentation, including the examination with empty reference ET.

Nominal 95% intervals use the 2.5th and 97.5th percentiles of 2,000 patient bootstrap draws with replacement. Each draw retains all eligible visits and pairs the same patients across codecs. Stage-change intervals were post hoc. Regional comparisons were exploratory, without multiplicity adjustment. The final-stage interventions and four-point HiReMRI series are descriptive.

[Segmentation preprocessing investigation](DIAGNOSTICS.md#segmentation-preprocessing) · [Data and credits](RESULTS.md#data-and-credits)
