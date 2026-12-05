# Reconstruction and source map

The base codec represents four aligned contrasts (T1n, T1c, T2w and T2f) with a 3D convolutional transform and hyperprior. The encoder decodes the base locally, then subtracts it from the padded input. The first residual stage (SIDE4) represents that difference on a quarter-resolution grid and synthesizes a full-resolution correction.

After adding the first correction, the encoder crops to native geometry, restores the zero background with the transmitted support mask, and pads the corrected image again. It subtracts this image from the padded input for the second residual stage (SIDE2). That stage uses a half-resolution grid and also synthesizes a full-resolution correction. The receiver follows the same reconstruction sequence and restores each contrast's intensity scale. [Encoder and receiver diagram](figures/codec.svg)

| Step | Shipped interface |
| --- | --- |
| Prepare the input | `normalize_modalities_xyz` takes four float32 XYZ arrays and divides each by a per-modality nonzero absolute-intensity percentile scale. `modalities_xyz_to_cdhw` reorders to C,Z,Y,X and `pad_cdhw` handles stride padding. [Normalization](../src/bimamba_codec/data/normalization.py) · [Spatial mapping](../src/bimamba_codec/data/spatial.py) |
| Define the shared base | [CNN/hyperprior components](../src/bimamba_codec/models/) and [entropy adapters](../src/bimamba_codec/entropy/) describe the neural foundation. |
| Analyze and synthesize residuals | [Side4Core and Side4Decoder](../src/side4_pilot/core.py) · [Side2Core and Side2Decoder](../src/side2_detail200/core.py) · [Shared phase functions](../src/clarity1/model.py) |
| Code integer symbols | The scalar example exercises the [rANS encoder](../src/bimamba_codec/codec/rans.py) and [inverse](../src/bimamba_codec/codec/rans_decoder.py) with a fixed CDF. |

## Full codec requirements

The final encoder search tries the current integer and its two neighbors for eligible final-pass symbols. It scores reconstruction error and modeled symbol cost with the context held fixed, then checks the result on the full image. The receiver reads the chosen symbols directly. [Paired refinement experiment](RESULTS.md#what-did-each-correction-add)

The evaluated configuration uses PC96_ANALYSIS_C at optimizer update 96, original C0 synthesis, Parent + SIDE4 + SIDE2 and LP10 at unity. Its encoder needs the private producer, admitted source examination, analysis weights, shared banks and profiles. The separate receiver reads a committed stream with completion and admission records, original C0 synthesis weights, receiver capsule, Head/Fine components, masks and entropy tables. It reconstructs the contrasts using stream geometry. Both routes require their pinned runtime and native libraries. [Asset categories](../configs/assets.example.json)
