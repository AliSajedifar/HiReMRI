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

The network predicts a mean and scale. The rounded mean centers the integer residual, the fractional part selects one of four empirical table banks, and the quantized scale selects its row. A range asymmetric numeral system (rANS) codes the resulting symbols under the discrete cumulative distribution. An out-of-range value uses an escape and a signed 32-bit tail. [CDF interface](../src/bimamba_codec/codec/cdf.py) · [Scalar rANS encoder](../src/bimamba_codec/codec/rans.py) · [Scalar decoder](../src/bimamba_codec/codec/rans_decoder.py)

## Deterministic final-pass search

With the original volumes still available, the encoder can test a different integer in the fourth pass. The probability context for each proposal is already determined by prior passes. Its score adds squared image error across all four normalized native volumes to the final-pass modeled bit cost weighted by approximately 0.00135. The bit estimate includes escape tails.

1. Compute the full-image score for the initial symbols. Visit eligible channels in ascending order.
2. Within each channel, group spatial positions by the three coordinates modulo five. These 5 × 5 × 5 color classes are visited in lexicographic order. A symbol can affect at most 10 × 10 × 10 output voxels. Sites of one color are at least five half-grid steps apart on one axis, so their output neighborhoods do not overlap.
3. At each eligible site, evaluate the current integer k and admissible neighbors in order k, k − 1, k + 1. Compare changes in image error over the affected voxels and in modeled symbol cost. Commit strict improvements for this color before the next color.
4. Reconstruct the full examination and recompute the objective. Keep the updated symbols only if the total score improves. The receiver reads the selected symbols without running the search.

[Paired experiment and complete-file cost](DIAGNOSTICS.md#reconstruction-hierarchy)

## Full codec requirements

The selected configuration uses PC96_ANALYSIS_C at update 96, original C0 synthesis and LP10 at unity. Once symbols are fixed, the producer compares permitted lossless representations by actual byte count, including framing and side information. The examination file carries the base and residual streams, original support, four scales, geometry and case-specific coding metadata. The receiver combines these with its fixed models and tables, restores source intensity units and writes four FP32 NIfTI volumes in native axis order.

The public code exposes preprocessing, transform definitions, phase mapping and entropy components. The [evaluated PC96 weights](https://huggingface.co/MaxiWb/HiReMRI-PC96) are publicly available. The encoder search and independent decoding still require private workers, receiver assets, admission records and a pinned runtime. [Asset categories](../configs/assets.example.json) · [Public quickstart](QUICKSTART.md) · [Runtime and scope](RUNTIME_AND_SCOPE.md)
