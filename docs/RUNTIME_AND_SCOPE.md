# Execution time, memory and study scope

## Fresh-process timings

Four examinations from four patients in the multirate subset ran on one 2.20 GHz Intel Xeon host with 12 logical CPUs available and an NVIDIA L4. Each codec completed three encode/decode pairs per examination, for 60 pairs. A fresh encoder wrote a complete file and a separate fresh decoder read it. Codec order rotated across examination–repetition blocks.

Times are medians of the four examination-level medians. Brackets give the range of those four medians. The external timer included process startup, local I/O, output finalization and child-process cleanup. Environment setup, transfers and reference verification occurred outside the timer. Rate counts each examination's complete file once.

| Codec | Hardware | Bits/scalar | Encode s [range] | Decode s [range] | Peak encode RSS (MiB) | Peak decode RSS (MiB) |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| HiReMRI | CPU + L4 | 0.2376 | 139.21 [128.18–154.41] | 61.85 [57.23–65.69] | 6,072.5 | 5,720.6 |
| HEVC | CPU | 0.2576 | 10.31 [8.96–10.71] | 7.88 [7.38–8.50] | 874.4 | 672.6 |
| JPEG2000 | CPU | 0.2071 | 8.51 [7.59–9.39] | 6.97 [6.71–7.29] | 701.2 | 431.8 |
| TCM | CPU + L4 | 0.1756 | 32.44 [32.23–32.74] | 42.09 [41.77–42.62] | 1,932.5 | 1,631.5 |
| ZFP | CPU | 0.1847 | 3.10 [2.58–3.71] | 6.99 [5.92–7.34] | 180.2 | 212.6 |

HiReMRI had the longest median encoding and decoding times on this workload. Its four timing examinations reached 0.2376 bits/scalar, compared with 0.2083 across the main cohort. All 240 decoded volumes in the timing study matched their respective archived codec reconstructions byte for byte. The MRI compression itself is lossy.

## Memory measurements

Host peak RSS is the largest sampled sum of resident memory for a codec process and its active children over the 12 runs in each direction. Sampling was every 100 ms. Shared pages can be counted in more than one process, and a short peak can fall between samples.

| Implementation and measured interval | Encode allocated / reserved | Decode allocated / reserved |
| --- | ---: | ---: |
| HiReMRI, recorded owner-process CUDA intervals | 12.34 / 16.64 GiB | 12.34 / 16.46 GiB |
| TCM, encoder after configuration and fresh decoder allocator lifetime | 327 / 352 MiB | 328 / 352 MiB |

TCM's decoder tracked the allocator through cleanup without resetting the peak. These counters measure allocations in the specified process and interval. They cannot establish a device-wide peak across implementations. The three CPU implementations have no CUDA measurement.

## Study scope

The historical comparison used co-registered BraTS 2023 adult glioma examinations. The five central settings were selected on the 12 development patients. A frozen 3D nnU-Net trained on original images from 850 patients (935 examinations) supplied downstream predictions. Its checkpoint was selected on original images from 113 validation patients (127 examinations). All decoded inputs used that same segmenter. The image-quality and tumor-segmentation endpoints describe the studied cohort and settings. Some inherited components have incomplete historical exposure records, so independence from all earlier training cannot be certified. Diagnostic safety, human-reader performance and clinical equivalence were unevaluated.

## Software and assets

The public release provides array preprocessing, residual transforms and phase shuffling, neural and entropy components, a scalar rANS round trip, and optional synthetic component checks. The [PC96 weights and CPU example](https://huggingface.co/MaxiWb/HiReMRI-PC96) are available separately on Hugging Face.

The 46.6 MB Safetensors file contains the learned parameters and base entropy buffers. Full MRI encoding and independent decoding also require private producer and receiver workers, quantizers and probability tables, input admission records, and the pinned numerical runtime. The 77.5 MB HiReMRI receiver asset set includes non-neural assets and is shared across examinations and operating points. The TCM central checkpoint's receiver model file occupies 182.0 MB.

[Reader quickstart](QUICKSTART.md) · [Developer guide](DEVELOPER_GUIDE.md) · [Asset categories](../configs/assets.example.json) · [v0.1.0 software release](https://github.com/AliSajedifar/HiReMRI/releases/tag/v0.1.0) · [Data and credits](RESULTS.md#data-and-credits)
