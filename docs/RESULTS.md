# HiReMRI experiments and results

## Study design

[Patients, visits, codec settings and statistical methods](BENCHMARKS.md#study-populations) for the development, main, multirate and runtime comparisons.

## Five codecs at their achieved rates

[Main-cohort fidelity and segmentation tables](BENCHMARKS.md#central-setting-results) · [20 operating points and Figures 3 and 4](BENCHMARKS.md#four-rates-per-codec) · [Tumor-region and gradient errors](BENCHMARKS.md#regional-and-gradient-errors)

## What did each correction add?

[Hierarchy and paired refinement measurements](DIAGNOSTICS.md#reconstruction-hierarchy) · [Figure 2 and the MRI progression](../README.md#hierarchical-reconstruction-and-symbol-refinement)

## What reached the segmenter?

[Preprocessing observations and Figure 6](DIAGNOSTICS.md#segmentation-preprocessing) · [Selected intensities and contours in Figure 5](../README.md#tumor-segmentation-from-recovered-volumes)

## Runtime on one host

[Execution times, achieved rates and memory](RUNTIME_AND_SCOPE.md#fresh-process-timings) · [Training exposure and software availability](RUNTIME_AND_SCOPE.md#study-scope)

## What limited the final residual stage?

[Four controlled interventions and two proposed follow-ups](DIAGNOSTICS.md#final-stage-experiments) · [Codec method and source map](METHOD.md)

## Data and credits

Data used in this publication were obtained as part of the Brain Tumor Segmentation (BraTS) Challenge project through Synapse ID: [syn51156910](https://www.synapse.org/brats2023).

The study used the BraTS 2023 adult glioma training release. Figures 2, 5 and 6 include derived MRI views, reconstructions or predictions. The original artwork was converted to PNG with its panel labels and display windows intact. BraTS material in the figures carries the source attribution and CC BY-NC 4.0 terms. The project software is licensed under Apache 2.0. [Versioned dataset](https://www.synapse.org/Synapse:syn51514132.1) · [Data access and citation terms](https://www.synapse.org/Synapse:syn51156910/wiki/627000) · [CC BY-NC 4.0](https://creativecommons.org/licenses/by-nc/4.0/)

- [BraTS 2023 Cluster of Challenges](https://zenodo.org/records/7837974) · [Karargyris et al., MedPerf (2023)](https://doi.org/10.1038/s42256-023-00652-2).
- [Baid et al., BraTS benchmark (2021)](https://arxiv.org/abs/2107.02314) · [Menze et al., multimodal segmentation benchmark (2015)](https://doi.org/10.1109/TMI.2014.2377694) · [Bakas et al., glioma annotations (2017)](https://doi.org/10.1038/sdata.2017.117).
- TCIA preoperative segmentation labels and radiomic features for [TCGA-GBM](https://doi.org/10.7937/K9/TCIA.2017.KLXWJJ1Q) and [TCGA-LGG](https://doi.org/10.7937/K9/TCIA.2017.GJQ7R0EF).
