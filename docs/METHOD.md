# How the codec reconstructs an examination

## Joint base and two residuals

The encoder stacks four contrasts as channels in a 3D tensor. It divides each contrast by the 99.5th percentile of its nonzero absolute intensities and retains values above one. It records the scales and the union of the four nonzero supports. A native 240 × 240 × 155 grid becomes a padded tensor of shape 4 × 160 × 256 × 256 in channel, depth, height and width order. [Normalization](../src/bimamba_codec/data/normalization.py) · [Axis order and padding](../src/bimamba_codec/data/spatial.py)

[![Figure 1. The three encoder grids, local residual calculations, file boundary, shared receiver and final-pass search.](figures/figure_1_architecture.png)](figures/figure_1_architecture.png)

*Figure 1. Follow the three streams across the file boundary. The receiver can reproduce the images the encoder used to calculate each new residual.*

| Stage | What the encoder represents | What the receiver does |
| --- | --- | --- |
| Joint base | Strided 3D convolutions produce a 192-channel latent on a 10 × 16 × 16 grid. The 128-channel hyperlatent uses a 5 × 8 × 8 grid. | Decode the hyperlatent first to obtain the distributions for the base symbols. Four stages of trilinear upsampling and convolution recover the padded base image, B₀. |
| First residual | Subtract B₀ from the padded input and encode the difference on a quarter-resolution grid (16 × 40 × 64 × 64). | Decode a full-resolution correction, add it to B₀, crop to native geometry and restore zeros outside the support. Call this first corrected image B₁. |
| Second residual | Pad B₁ again and subtract it from the padded input. Analyze the remaining error on a half-resolution grid (16 × 80 × 128 × 128). | Add the second full-resolution correction to padded B₁, crop and restore support. |

The first residual transform pair has 43,328 learned coefficients and the second has 29,376. Both decoders use 3D spatial shuffling. Eight phase values at a grid site become the eight voxels in a 2 × 2 × 2 neighborhood. The first decoder expands twice and the second once. [3D convolutional hyperprior](../src/bimamba_codec/models/cnn_hyperprior.py) · [First residual](../src/side4_pilot/core.py) · [Second residual](../src/side2_detail200/core.py) · [Phase mapping](../src/clarity1/model.py)

## Which symbols enter the file?

Each residual channel has a center and a fine quantization step. The encoder rounds to a fine-grid index and groups adjacent indices into a transmitted integer. The first stage groups five fine indices per symbol and the second groups 33. At the receiver, a symbol q reconstructs to the channel center plus q times the grouped step. Changing the final-stage step factor yields the four measured rates with one weight set.

To decide whether a latent can affect a retained voxel, the encoder traces the support backward through synthesis. A position near the support boundary can still influence an interior voxel. In the second stage, an all-exterior analysis window sees zeros in both the source and B₁. The bias-free transform produces zero there. The encoder verifies the quantizer maps this to integer zero before omitting it. The receiver fills an omitted symbol with integer zero, which dequantizes to the channel center.

The first stream codes its 16 residual channels in order. The second uses four causal passes. For channels 0–7 it visits even, then odd, spatial parity. It repeats that order for channels 8–15. Parity is the sum of the three grid coordinates modulo two. For each pass, the probability network can use the transmitted support, position, first-stage symbols and previously decoded second-stage symbols.

The network predicts a mean and scale. The rounded mean centers the integer residual, the fractional part selects one of four empirical table banks, and the quantized scale selects its row. A range asymmetric numeral system (rANS) codes the resulting symbols under the discrete cumulative distribution. An out-of-range signed value uses an escape and a reversible unsigned 32-bit distance code. Raw bins use signed int32. [CDF interface](../src/bimamba_codec/codec/cdf.py) · [Scalar rANS encoder](../src/bimamba_codec/codec/rans.py) · [Scalar decoder](../src/bimamba_codec/codec/rans_decoder.py)

## Deterministic final-pass search

With the original volumes still available, the encoder can test a different integer in the fourth pass. The probability context for each proposal is already determined by prior passes. Its score adds squared image error across all four normalized native volumes to the final-pass modeled bit cost weighted by exactly 0.0013496411453698275. The bit estimate includes escape tails.

1. Compute the full-image score for the initial symbols. Visit eligible channels in ascending order.
2. Within each channel, group spatial positions by the three coordinates modulo five. These 5 × 5 × 5 color classes are visited in lexicographic order. A symbol can affect at most 10 × 10 × 10 output voxels. Sites of one color are at least five half-grid steps apart on one axis, so their output neighborhoods do not overlap.
3. At each eligible site, evaluate the current integer k and admissible neighbors in order k, k − 1, k + 1. Compare changes in image error over the affected voxels and in modeled symbol cost. Commit strict improvements for this color before the next color.
4. Reconstruct the full examination and recompute the objective. Keep the updated symbols only if the total score improves. The receiver reads the selected symbols without running the search.

[Paired experiment and complete-file cost](DIAGNOSTICS.md#reconstruction-hierarchy)

## Full codec requirements

The selected configuration uses PC96_ANALYSIS_C at update 96, original C0 synthesis and LP10 at unity. Once symbols are fixed, the producer compares permitted lossless representations by actual byte count, including framing and side information. The examination file carries the base and residual streams, original support, four scales, geometry and case-specific coding metadata. The receiver combines these with its fixed models and tables, restores source intensity units and writes four FP32 NIfTI volumes in native axis order.

The public release supplies the [producer](../src/hiremri/encoder.py), [receiver](../src/hiremri/decoder.py), [shared numerical assets](https://huggingface.co/MaxiWb/HiReMRI-PC96) and [locked runtime recipe](QUICKSTART.md). The receiver loads the synthesis and prediction modules without constructing the analysis transforms or running LP10. See [runtime and scope](RUNTIME_AND_SCOPE.md).

## PC96 public v1 stream

The public file uses neutral headers for a local quartet. A study worker originally bound the case to a registered identifier, source records and private receiver packages. The new JSON schemas omit those fields. They bind the two public asset digests, the allocation, spatial fields and two numerical commitments. The underlying integer streams and envelope layouts follow the evaluated implementation. Do not send public files to a historical study worker or expect the public reader to accept study headers.

- **Allocation.** At factor 1.0, use the stored 104-byte allocation directly. At 1.25, 1.125 or 0.8 the stream starts with `PC96PF1\n`, a 104-byte `S2RDF01\n` profile and 32 bytes of SHA-256 over profile plus carrier. The profile binds the fine profile digest and sixteen FP32 steps, multiplied by the chosen factor in FP32 before grouping by 33. These 144 bytes are charged. There is no interpolation.
- **Carrier.** R9 uses `GPP1RO1\n` / `GPP1B01\n` for the outer and base containers, with modes 4 and 5. R12 uses `GCX1RO1\n` / `GCX1B01\n` for modes 5 and 6. Only a complete mode-5 precursor permits testing channel splits. Each raw candidate competes with one level-9 zlib wrapper. Their tags are `M5ZLIB1\n` and `M5CXZL1\n`. The 56-byte wrapper records exact uncompressed and compressed sizes as unsigned 64-bit values, then the 32-byte inner SHA-256. A tie keeps raw, then R9. The reader bounds expansion and requires a single stream with no trailing bytes.
- **Public fallback.** Some study producers stopped when an earlier exact representation won. If any channel retains mode 0–3, the public mixed family `HRM4RO1\n` / `HRM4B01\n` / `HRM4ZL1\n` retains those frames alongside successful later modes. No missing precursor is fabricated. A failed whole-file row-offset saving retains the initial groups and signals 32 zero offsets. These changes encode the same hard symbols. The mixed tags have the same width as the other tags.
- **Headers.** Both containers start with 84 bytes in little-endian `<8sIQ32s32s` layout. Fields are magic, header length, total length, SHA-256 of canonical JSON and SHA-256 of body. Outer/base caps are 256/32 MiB, with header caps of 32/512 KiB. Each selected file reports a byte ledger including headers, wrapper and the signed size change from DEFLATE. The outer body is 32 signed row offsets, the checked base and the SIDE2 groups.
- **Base.** Store the bounded `MX10V01\n` support frame, z payload, z tails, y payload, y tails and sixteen SIDE4 channels in order. Raw spatial fields retain the actual NIfTI-1 quaternion, offsets, srows, spacing, qfac, unit flags and form codes. Each original scale is transmitted in FP32. Neither filenames nor NIfTI text extensions enter the file. The decoder recovers the padded latent dependencies from the support.
- **SIDE4.** For each required channel compare the exact signed or centered plane representation (0), fixed checkerboard (1), unsplit and activity-bucket rows (2–3), causal anchors (4), causal odd sites (5) and eligible splits by earlier channel votes (6). Ties keep the earlier representation. Group tables address 32 checkerboard rows followed by 4 × 113 fractional rows.
- **SIDE2.** Pass-major, then relative channel, then raster-ordered chunks of at most 65,536 integers. Each chunk has a 40-byte `<BBHI32s` channel/pass/flags/count/checksum header and four logical fractional bins. Two bits per bin select rANS (0), raw little-endian signed int32 (1) or empty (2). A present bin has two uint32 byte lengths, payload and tails. Raw wins only when strictly smaller. For each of 32 pairs, offsets −112 through 112 minimize modeled information with ties broken by smaller magnitude then smaller signed value. The row is clamped to 0…112. Offsets must save serialized bytes for that pair and cover the historical complete-header difference in aggregate.
- **Entropy and consistency.** The 16-bit integer rANS tables include an escape slot. Subtract the CDF row offset to obtain u and call the escape slot e. For u < 0 the transmitted uint32 is −2u−1. For u ≥ e it is 2(u−e). The signed symbol is recovered from that distance. Require terminal state 2²³ and exact consumption of both byte ranges. Hashes of ordered entropy decisions and FP32 reconstructions must match before export. Checksums diagnose corruption and incompatible numerics. They do not authenticate the sender.

All overhead is part of the measured stream. Header sizes depend on the serialized directory and coverage counts. See [the writer and bounded parser](../src/hiremri/transport.py) and [the fixed asset manifest](../src/hiremri/assets.json).

### The synthetic file and the study format

The [unity reference](QUICKSTART.md#encode-receive-and-verify) retains mode 4 on all sixteen channels. The mode-5 proposals did not save bytes. The study producer required a strict saving over its R8 precursor to advance. R8 and R9 used equally long identifiers, so unchanged frames would give a tie. The evaluated R9 reader already accepts mode 4. In public v1 the writer keeps those exact frames in the R9 layout even on that tie. No mode-5 precursor exists here for R12. This is a carrier decision after quantization. It has no effect on reconstructed intensities.

The two public headers cost 1,958 base bytes and 1,144 outer bytes, including their 84-byte prefixes. The outer JSON includes 169 bytes for the two combined numerical checks, including their field names and separator. Together with 32 offset bytes, 8,705 mask bytes, 32,184 parent bytes, 269,754 SIDE4 bytes and 418,137 SIDE2 bytes, the raw file is 731,914 bytes. DEFLATE removes 1,583 bytes and the wrapper adds 56, giving **730,387 bytes**. Unity has no profile prefix. Substituting equally wide public R8 tags and recomputing dependent checksums changes the raw length by zero. The measured R9 minus R8 difference after wrapping is +3 bytes in this controlled comparison. There is no historical study file for this phantom from which to infer a study-to-public size delta.

## Training provenance and selection

The released inference state combines **PC96_ANALYSIS_C at optimizer update 96**, the original **C0** synthesis and a fixed probability Head. Training used the [BraTS 2023 adult glioma training release](RESULTS.md#data-and-credits). The table summarizes the retained branch. Some earlier runs have incomplete records of which patients were sampled.

| Stage | What was fitted |
| --- | --- |
| Joint parent | Seed 101 initialized a 3D CNN. Initial Adam fitting used four 96³ crops per update for 1,000 updates with 80 times the mean channel MSE plus a rate term ramped from 0.05 to 1. The main learning rates were 10⁻⁴, 3×10⁻⁵ and 10⁻⁵. Quantiles had a separate 0.001 optimizer. A 200-step density fit on eight cached examinations and 2,000 synthesis-only steps with hard latents preceded joint rate–distortion training. After 4,000 joint steps, the rate weight changed to 0.0625 for 500 steps and the final 5,000-step continuation. That continuation used four patches per update and a 500-step warm-up to 3×10⁻⁵. |
| Residual transforms | With the parent fixed, SIDE4 learned continuous corrections for 1,500 steps, first on 16 then 64 cached patches. SIDE2 started with 200 steps on 64 patches. Each used four 96³ patches per step, Adam at 0.001 and 80 times the four-channel MSE. |
| Probability model and fine profiles | The initial 500 updates fitted only the Head. Joint fitting followed on 32 training examinations with teacher-relative distortion and a rate ramp to 0.25. From update 1,500, a further 1,000 rate-focused steps used Adam at 10⁻⁵ for the image branch and 2×10⁻⁵ for the Head. The resulting analysis initialized PC96 and the Head stayed fixed. Each fine profile used 64 training patches. The empirical frequency banks were calibrated separately. |
| C0 synthesis | With features and symbols fixed, eight phase-wise FP64 ridge solves on 96 views of 24 training examinations fitted 13,824 output weights. Each phase used up to 1,024 supported sites per view and a penalty of 0.001 times the Gram trace divided by 432 toward the preceding weights. The 6,912 hidden weights stayed fixed. |
| PC96 | Only 8,640 SIDE2 analysis weights changed. Four seeded permutations of 24 training examinations gave 96 full-volume steps, one examination each. The seed was 20261114. Adam used fresh moments, a fixed 10⁻⁵ learning rate, β₁ = 0.9, β₂ = 0.999, ε = 10⁻⁸, zero weight decay and norm clipping at one. Arithmetic was FP32 with AMP and TF32 off. |

For the last stage, let D be the mean over contrasts of (Support MSE + 0.25 × Full MSE) / 1.25. G is the mean squared error in one-voxel forward differences on adjacent supported pairs, averaged over valid axes and contrasts. R is the hard logistic-table information per original scalar. The loss before LP10 was

```text
D / 0.000540509930033295
+ 0.25 × G / 0.0008307990210596472
+ 0.25 × R / 0.46028579896600624
```

Hard quantization passed image gradients at active sites. The rate surrogate used logistic bin derivatives at the hard symbol and chosen row. The encoder uses the frozen empirical tables and compares actual complete byte counts. The 12-patient development comparison selected the terminal PC96 configuration at unity under the prescribed file-size allowance. The other three factors reuse the same tensors.

The package supports inference and local distortion measurement. Recreating optimization would also require the authorized training inputs, sampled crops, caches and optimizer history. The exact draw census is incomplete for parts of the parent lineage. Training, historical cohort assembly and downstream segmentation are outside this release.
