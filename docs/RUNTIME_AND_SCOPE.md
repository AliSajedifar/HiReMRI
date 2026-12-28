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

The study used co-registered BraTS 2023 adult glioma examinations. We selected each codec’s central setting on a [12-patient development set](BENCHMARKS.md#study-populations) and fixed all five settings before evaluating 189 examinations from 170 other patients.

We trained a 3D nnU-Net on 935 original examinations from 850 patients and selected its checkpoint using 127 original examinations from 113 validation patients. We then used that same frozen segmenter on every original and reconstructed examination in the comparison.

The image-quality and tumor-segmentation results describe the main cohort at the measured settings. The study did not evaluate diagnostic safety, human-reader performance or clinical equivalence.

## Software and assets

[Run the PC96 synthetic check](QUICKSTART.md) or use four eligible local volumes. Version 0.2.0 includes the encoder, decoder, native source, scoring tools and one synthetic unity stream. The [Hub manifest](../src/hiremri/assets.json) specifies 46,604,892 bytes of Safetensors and 33,106 bytes of fixed tables. The same 46,637,998 bytes cover all four operating points. The historical 77,521,854-byte receiver package included additional objects. The public implementation reuses the shared neural file, including its stored entropy buffers. It never fits tables during inference. Shared files and software are outside the per-examination rate.

### Public qualification on one synthetic examination

| Component | Tested configuration |
| --- | --- |
| Host | Linux x86-64, Intel Xeon 2.20 GHz, 12 logical CPUs, AVX512, g++ 13.3.0 with C++17 |
| Device | NVIDIA L4, driver 580.82.07, CUDA 13.0, cuDNN runtime 91900 |
| Numerical stack | CPython 3.11.14, PyTorch 2.11.0+cu130, NumPy 1.26.4, SciPy 1.17.1, zlib 1.3.1 |
| Files | nibabel 5.4.2, Safetensors 0.8.0 |
| Provisioning | uv 0.11.6, [wheel lock](../requirements-l4.txt), [installer](../scripts/install.sh) |

One staged Colab run took **77.3 s to encode** and **35.5 s to decode** at unity, including fresh processes and local I/O. Standalone scoring took 14.8 s. PyTorch reported peak allocated GPU memory of 12.34 and 12.32 GiB respectively. This excludes CUDA context overhead and reserved memory. Downloads for the 36 locked wheels total about 2.78 GB. The staged environment and separate wheel cache each occupied 4.7 GiB. The managed interpreter used another 98 MiB. Allow extra room for the cache, native build and volumes. These observations describe a single phantom. The study timing and memory tables above refer to different inputs and software packaging.

On this input, the extracted original numerical functions and the public implementation agreed on hard symbols, context decisions, fractional bins, LP10 choices, intermediate reconstructions, complete file with [public v1 headers](METHOD.md#the-synthetic-file-and-the-study-format) and four reopened FP32 arrays. Cross-decoding succeeded in both directions. The original-function harness used the same numerical assets and a neutral header adapter. It did not execute the restricted study workflow. Each nonunity factor also completed an independent public round trip. A truncated file failed without exporting a quartet.

Use the tested stack for whole-volume inference. The implementation disables autocast and TF32 for the evaluated path, uses deterministic PyTorch kernels, computes hyperprior and context probabilities on CPU and checks symbol and image commitments before writing volumes. An additional AVX2 host with the CPU-only PyTorch wheel reproduced the base integer streams, SIDE4 and the initial occupancy masks. Both the original numerical decoder and this implementation failed to consume the same SIDE2 group there (pass 0, channel 4). The host and wheel changed together, so this check does not isolate a single cause. Full inference checks for the tested AVX-512 CPU capability, GPU and PyTorch build. A change to an entropy decision is a compatibility failure, even when a distortion metric looks plausible.

The public Head processes active tiles concurrently while retaining the original halo and output order. LP10 uses the original color order, local batches and last partial batch. Bitwise claims are confined to the observed reference on this stack. The [CPU example](https://huggingface.co/MaxiWb/HiReMRI-PC96#load-the-weights) covers small components only.

[Developer guide](DEVELOPER_GUIDE.md) · [Earlier component release](https://github.com/AliSajedifar/HiReMRI/releases/tag/v0.1.0) · [Data and credits](RESULTS.md#data-and-credits)
