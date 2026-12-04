# Reconstruction and source map

HiReMRI jointly represents four aligned, three-dimensional contrasts in T1n, T1c, T2w, T2f order. A convolutional hyperprior supplies the shared base reconstruction. The SIDE4 branch encodes a residual on a coarser grid and synthesizes a correction. The SIDE2 branch encodes the residual relative to that reconstruction on a finer grid. Its decoder synthesizes the final correction. Both residual branches map phase channels back to spatial positions.

| Step | Shipped interface |
| --- | --- |
| Prepare the input | `normalize_modalities_xyz` takes four float32 XYZ arrays and divides each by a per-modality nonzero absolute-intensity percentile scale. `modalities_xyz_to_cdhw` reorders to C,Z,Y,X and `pad_cdhw` handles stride padding. [Normalization](../src/bimamba_codec/data/normalization.py) · [Spatial mapping](../src/bimamba_codec/data/spatial.py) |
| Define the shared base | [CNN/hyperprior components](../src/bimamba_codec/models/) and [entropy adapters](../src/bimamba_codec/entropy/) describe the neural foundation. |
| Analyze and synthesize residuals | [Side4Core and Side4Decoder](../src/side4_pilot/core.py) · [Side2Core and Side2Decoder](../src/side2_detail200/core.py) · [Shared phase functions](../src/clarity1/model.py) |
| Code integer symbols | The scalar example exercises the [rANS encoder](../src/bimamba_codec/codec/rans.py) and [inverse](../src/bimamba_codec/codec/rans_decoder.py) with a fixed CDF. |

## Full codec requirements

The evaluated configuration uses PC96_ANALYSIS_C at optimizer update 96, original C0 synthesis, Parent + SIDE4 + SIDE2 and LP10 at unity. Its encoder needs the private producer, admitted source examination, analysis weights, shared banks and profiles. The separate receiver reads a committed stream with completion and admission records, original C0 synthesis weights, receiver capsule, Head/Fine components, masks and entropy tables. It reconstructs the contrasts using stream geometry. Both routes require their pinned runtime and native libraries. [Asset categories](../configs/assets.example.json)
