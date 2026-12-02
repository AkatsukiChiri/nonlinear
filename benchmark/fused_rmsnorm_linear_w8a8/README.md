# W8A8 RMSNorm + Linear decode

`fused_w8a8` accepts FP16/BF16 decode activations, contiguous signed INT8
`[OutDim, HiddenDim]` weights with gamma already folded, FP32 weight scale,
and optional bias. Pass a calibrated FP32 activation scale to use the offline
path. Omitting it selects per-token absmax. The supplied path also accepts
per-token scales to allow a paired benchmark with identical integer codes.

Use `pack_w8a8_weight` at model load to reorder the INT8 codes as
`[KTiles, 4, OutDim, 16]`. Pass the packed tensor to `make_workspace` and
either fused entry point. Each 16-byte segment is contiguous in the order
consumed by the warp loads, and weights are double buffered with `cp.async`.
The statistics warp reads the INT8 activation tile directly as its transposed
operand. With inline quantization, the packed path writes each inactive row
once and uses vector loads for absmax on aligned inputs. Quantization uses a
reciprocal for the common case and correctly rounded division near INT8
rounding boundaries. Packing preserves the original codes and scales.

Pass `residual=skip` to `fused_w8a8` to add the skip connection in the
same launch. The call returns `(projected, summed_residual)`. Absmax and
quantization both consume the sum rounded to the input dtype. The first
output tile writes the residual and each split-K block writes its own
slice. The two input tensors are read-only.

Both paths use Ampere INT8 WMMA and accumulate integer dots and squared
activations. One warp computes the diagonal of the additional dynamic B tile.
The epilogue combines the INT32 partials, applies RMS normalization and the
weight scale, then adds bias. For split-K benchmarking the caller allocates
workspace once and reuses it sequentially on the same stream. The online path
scans the whole row in each CTA. Aligned weights begin prefetching before that
reduction. The target is small-batch decode (BS 1–8, input rank 2 or singleton
sequence rank 3).

The two-launch alternative calls `quantize_w8a8(x, scale)` once, then passes
its INT8 codes and FP32 scales to `fused_w8a8_prequantized`. Leaving the scale
unset lets the first kernel compute one absmax per token. The second kernel
shares the codes across all output stripes and K splits. It keeps the dynamic
B columns and the same normalization epilogue. Both versions produce
identical integer dots, square sums and final outputs with the same codes.

## Eager benchmark

The benchmark starts from the same FP16 activations for each path. It uses
dense Llama‑3 8B block weights to build symmetric per-tensor INT8 (after
folding gamma) and group-128 AWQ-format INT4. Inputs and offline activation
calibration samples are synthetic and seeded. The timing excludes calibration,
weight preparation and split workspace setup. vLLM W8A8 is its fused
RMSNorm + dynamic INT8 quantization followed by CUTLASS scaled GEMM. The W4A16
controls use the prior dynamic-B tile/split configurations and vLLM's RMSNorm
plus AWQ-Marlin. Residual addition is outside the benchmark.

The supplied per-token timing uses the same scales the inline online kernel
computes. The benchmark checks identical outputs for that pair and for
each inline versus up-front quantization pair. It reports the median paired
differences in `online_over_supplied_us` and `prequant_minus_inline_*_us`.
The up-front paths include both launches, starting with FP16 input and
ending with the projected output.

```bash
export CUDA_VISIBLE_DEVICES=0
export CUDA_HOME=/home/mashaobo/local_envs/cuda-12.4
export CC=/home/mashaobo/local_envs/gcc-11/bin/gcc
export CXX=/home/mashaobo/local_envs/gcc-11/bin/g++
export TORCH_CUDA_ARCH_LIST=8.6
export MAX_JOBS=2
conda run -n nonl --no-capture-output python -m \
  benchmark.fused_rmsnorm_linear_w8a8.bench_decode \
  --model /home/mashaobo/models/llama3-8b \
  --csv /tmp/nonlinear-w8a8-benchmark.csv
```

The benchmark defaults to packed W8 weights. Use `--w8-raw --w8-splits 4`
to reproduce the original layout and launch geometry in the historical
tables. `--w8-splits` overrides the per-projection default.

Use `--w8-compact` to benchmark lossless INT8 weight compression.
`compact_w8a8_weight` stores 16 × 16 panels in 4 bits per code when every
code in the panel is in [−8, 7]. Panels containing outliers use 8 bits
per code. The kernel expands the original codes into registers for
`mma.m16n8k32`, including the activation square sums. The benchmark
reports the compressed payload and index size as `w8_online_weight_bytes`.
The up-front controls in this mode still use ordinary packed INT8 weights
and check identical outputs against the compact inline paths.
[NVIDIA PTX matrix fragment layout](https://docs.nvidia.com/cuda/parallel-thread-execution/index.html#warp-level-matrix-fragment-mma-16832)

## Previous RTX 3090 inline results

Llama‑3 8B block 0, FP16 input, vLLM 0.8.5, W8 split-K=4. Values are
the median of three eager p50 measurements, each with 200 samples per path.
All times are in µs.

| Projection | BS | W8 supplied static | W8 online | vLLM W8A8 | Existing fused W4A16 | vLLM W4A16 | Online minus supplied per-token |
|---|---:|---:|---:|---:|---:|---:|---:|
| QKV | 1 | 101.38 | 95.74 | 91.14 | 40.96 | 67.58 | −6.14 |
| QKV | 2 | 102.40 | 96.26 | 90.11 | 39.94 | 66.56 | −7.94 |
| QKV | 3 | 105.47 | 87.04 | 89.89 | 39.94 | 66.56 | −19.46 |
| QKV | 4 | 104.29 | 87.04 | 89.14 | 40.83 | 66.56 | −16.38 |
| Gate/Up | 1 | 516.10 | 444.19 | 209.76 | 98.30 | 123.07 | −72.70 |
| Gate/Up | 2 | 513.02 | 432.13 | 210.77 | 98.30 | 123.90 | −79.87 |
| Gate/Up | 3 | 524.29 | 416.77 | 209.89 | 104.45 | 123.31 | −107.57 |
| Gate/Up | 4 | 523.26 | 431.10 | 208.90 | 104.45 | 122.88 | −93.18 |

The final column measures the net timing change between the two scale paths
at identical integer codes. Online was faster in every paired configuration
in all three rounds. This measurement includes how the scale path interacts
with the rest of the kernel, including weight prefetch. It does not separately
time the absmax instructions. The Gate/Up prototype remains slower than
both vLLM paths.

## Up-front quantization results

Same configuration as above, with three new paired rounds. W8 split-K=4.
Times are medians of the three eager p50s in µs. The last column is the
median of the three paired online differences (up-front minus inline).

| Projection | BS | Offline inline | Offline up-front | Online inline | Online up-front | vLLM W8A8 | Paired online delta |
|---|---:|---:|---:|---:|---:|---:|---:|
| QKV | 1 | 101.38 | 98.30 | 96.26 | 99.33 | 92.16 | +3.30 |
| QKV | 2 | 100.27 | 99.33 | 96.26 | 100.35 | 92.10 | +4.11 |
| QKV | 3 | 108.27 | 100.34 | 86.38 | 101.38 | 92.10 | +14.34 |
| QKV | 4 | 106.50 | 100.35 | 86.02 | 101.38 | 91.14 | +15.36 |
| Gate/Up | 1 | 516.10 | 438.27 | 440.32 | 439.30 | 210.94 | −1.02 |
| Gate/Up | 2 | 516.10 | 439.30 | 428.03 | 441.17 | 212.06 | +13.06 |
| Gate/Up | 3 | 524.29 | 442.32 | 416.77 | 443.39 | 211.94 | +26.21 |
| Gate/Up | 4 | 523.26 | 442.37 | 422.91 | 443.39 | 211.74 | +20.48 |

Up-front quantization reduced Gate/Up offline latency by 77–82 µs in
paired measurements. Online Gate/Up BS=1 was about 1 µs faster, while
BS=2–4 were 13–26 µs slower. Each comparison uses identical outputs within
its own scale mode. The paired changes include the extra launch, changed
activation staging, and interactions with weight loading.

On the Gate/Up BS=1 geometry, an independent Nsight Compute capture with
synthetic inputs timed the two online stages at 4.51 µs for quantization
and 431.10 µs for the fused projection. The projection reached 279 GB/s
DRAM throughput. The same capture measured 165.31 µs and 813 GB/s for vLLM
CUTLASS INT8 GEMM. These profiler durations are separate from the eager table.

## Packed online results on RTX 3090

Llama‑3 8B block 0, FP16 input, vLLM 0.8.5, eager with CUDA Graph disabled.
Each latency is the median of three run p50s with 200 samples per path.
Timing starts with floating-point activations and ends with the projected
output. Packing and workspace allocation happen before timing.

| Projection | BS | W8 split-K | W8 online inline (µs) | W8 online up-front (µs) | vLLM W8A8 (µs) | Fused W4A16 (µs) | vLLM W4A16 (µs) | vLLM W8A8 / inline |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| QKV | 1 | 4 | 45.06 | 54.24 | 92.16 | 41.95 | 68.82 | 2.05× |
| QKV | 2 | 4 | 48.13 | 54.13 | 92.16 | 41.98 | 69.60 | 1.91× |
| QKV | 3 | 4 | 47.10 | 54.19 | 91.14 | 39.94 | 68.54 | 1.93× |
| QKV | 4 | 4 | 47.09 | 54.11 | 91.14 | 40.96 | 68.61 | 1.94× |
| Gate/Up | 1 | 2 | 155.65 | 180.22 | 210.94 | 99.20 | 124.93 | 1.36× |
| Gate/Up | 2 | 2 | 156.67 | 180.13 | 211.90 | 99.33 | 125.95 | 1.35× |
| Gate/Up | 3 | 2 | 156.67 | 182.27 | 210.94 | 106.32 | 124.93 | 1.35× |
| Gate/Up | 4 | 2 | 157.55 | 182.13 | 210.94 | 106.50 | 125.42 | 1.34× |

The packed inline path specializes batch sizes 1–4. The N112 output tile
performed better overall than N64. The benchmark defaults to split-K=4
for QKV and split-K=2 for Gate/Up. QKV BS=1 reached 2.02–2.05× in the three
runs. A rerun with the original weight layout measured 85–97 µs for QKV
and 416–444 µs for Gate/Up with inline quantization.

Gate/Up reads 112 MiB of dense INT8 weights. If those bytes come from DRAM,
the RTX 3090's 936 GB/s peak implies 125.5 µs for weights alone. The 2×
target would require about 105–106 µs for the full layer.
[NVIDIA GA102 architecture whitepaper](https://www.nvidia.com/content/PDF/nvidia-ampere-ga-102-gpu-architecture-whitepaper-v2.pdf)

## Lossless compact online W8A8

On Llama‑3 8B block 0, compact storage including panel indices takes
15.23 MiB for QKV and 60.90 MiB for Gate/Up. The original INT8 layouts
take 24 MiB and 112 MiB respectively. In a separate CUDA Graph profile
of Gate/Up at BS=4 and split-K=2, Nsight Compute measured 64.45 MB of
DRAM reads and 47.30% of peak DRAM throughput for the compact kernel.

The compact benchmark uses split-K=4 for QKV and split-K=5 for Gate/Up.
QKV uses warp-private weight staging and quantizes its K partition into
shared memory within the same kernel. Gate/Up uses cooperative staging
with CTA-wide prefetch of panel indices and two weight buffers.

The stopping criterion uses the latency reduction in the geometric mean
of BS=1–4 p50s, relative to the fastest configuration already measured.
Each tuning family counts as one attempt. The retained implementation
uses N112 and two weight buffers.

| Gate/Up attempt | Best candidate geometric mean (µs) | Latency reduction vs incumbent |
|---|---:|---:|
| Split-K sweep, five splits | 118.44 | 3.17% |
| CTA width sweep, N128 | 123.86 | −4.58% |
| Three weight buffers | 142.84 | −20.60% |

Final eager results with CUDA Graph disabled on RTX 3090, using
Llama‑3 8B block 0 FP16 inputs and vLLM 0.8.5. Each latency is the median
of three run p50s with 200 samples per path. The speedup column shows
the range of ratios paired by run.

| Projection | BS | Compact online (µs) | vLLM W8A8 (µs) | Speedup across runs |
|---|---:|---:|---:|---:|
| QKV | 1 | 35.89 | 91.14 | 2.41–2.54× |
| QKV | 2 | 37.89 | 91.15 | 2.35–2.41× |
| QKV | 3 | 38.91 | 92.16 | 2.37–2.39× |
| QKV | 4 | 40.96 | 92.16 | 2.21–2.25× |
| Gate/Up | 1 | 111.62 | 212.91 | 1.89–1.91× |
| Gate/Up | 2 | 117.76 | 212.99 | 1.81–1.82× |
| Gate/Up | 3 | 121.86 | 212.11 | 1.74–1.76× |
| Gate/Up | 4 | 124.74 | 212.85 | 1.70–1.71× |

The project GPU suite passed 321 tests with 5 expected failures.
The compact tests compare the INT32 projection, the INT32 sum of squares,
and the final output bitwise against the original INT8 layout.

## Llama 3.1 8B W8A8 end to end with external residual add

Use the local `Meta-Llama-3.1-8B-Instruct-W8A8` compressed-tensors checkpoint.
The benchmark runs fixed BS=1–4, 128-token prompts and 32 generated tokens.
It uses FP16 model activations and KV cache on one RTX 3090. Each backend
warms up once per batch and runs six measured requests. The vLLM paths
run on the same engine. The current runner also emits an inline residual
variant, and the historical fused column below is now labeled
`external_add` in its JSON output. Timing includes model execution, greedy
sampling and synchronization. The vLLM measurements include scheduler
and request handling. Tokenization, detokenization, model loading and
weight packing are outside the timing.

- Native vLLM 0.8.5 V0 uses FlashAttention and compressed-tensors INT8 CUTLASS.
- Fused vLLM uses native prefill and replaces RMSNorm+QKV and RMSNorm+Gate/Up
  in all 32 layers for decode. It folds gamma into reconstructed weights
  and requantizes them per output channel. Residual add remains separate.
  Attention, KV cache, O/down projections and sampling use native vLLM.
  All 64 projections use the ordinary packed INT8 layout because they
  fail the compact selection criterion of at least 25% storage reduction.
- The PyTorch 2.6 reference uses Transformers 4.51 Llama, eager PyTorch SDPA
  with a KV cache, per-token INT8 activation quantization and CUDA
  `torch._int_mm` for all quantized projections. The INT8 matmul pads
  decode activations to 17 rows to satisfy the CUDA operator's minimum.

Decode step p50 excludes the first token, which prefill generates.

| BS | PyTorch (ms) | vLLM (ms) | Fused (ms) | vs PyTorch | vs vLLM |
|---:|---:|---:|---:|---:|---:|
| 1 | 82.44 | 20.22 | 17.33 | 4.76× | 1.17× |
| 2 | 82.69 | 20.46 | 17.62 | 4.69× | 1.16× |
| 3 | 82.50 | 20.61 | 17.72 | 4.66× | 1.16× |
| 4 | 82.35 | 20.73 | 17.86 | 4.61× | 1.16× |

Full request batch p50 includes prefill and all 32 generated tokens.

| BS | PyTorch (ms) | vLLM (ms) | Fused (ms) | vs PyTorch | vs vLLM |
|---:|---:|---:|---:|---:|---:|
| 1 | 2644.91 | 652.87 | 567.40 | 4.66× | 1.15× |
| 2 | 2646.24 | 664.26 | 574.31 | 4.61× | 1.16× |
| 3 | 2670.33 | 681.39 | 590.10 | 4.53× | 1.15× |
| 4 | 2692.07 | 698.88 | 604.41 | 4.45× | 1.16× |

The run verified 868 fused model decode steps including warmups. At BS=4
the four greedy continuations shared 31, 15, 7 and 12 initial tokens with
native vLLM, respectively. The quantization order and folded weights differ
in fused decode, and this timing experiment leaves model quality open.
The adapter retains the original weights for native prefill and adds
4.25 GiB of packed weights and scales plus split-K scratch.

Use the WikiText-2 raw test first 256 lines as a UTF-8 file, with newline
separators and no extra terminal newline. The file used for the run has
SHA-256 `1b4b60048d742d019d082eca9ab320ba5aef0b849ee8f419eea95a2cf09abbda`.

```bash
export CUDA_VISIBLE_DEVICES=0 HF_HUB_OFFLINE=1
export CUDA_HOME=/home/mashaobo/local_envs/cuda-12.4
export CC=/home/mashaobo/local_envs/gcc-11/bin/gcc
export CXX=/home/mashaobo/local_envs/gcc-11/bin/g++
export TORCH_CUDA_ARCH_LIST=8.6 MAX_JOBS=2
for backend in vllm pytorch; do
  conda run -n nonl --no-capture-output python -m \
    benchmark.fused_rmsnorm_linear_w8a8.bench_llama_e2e \
    --model /home/mashaobo/models/Meta-Llama-3.1-8B-Instruct-W8A8 \
    --corpus-text /tmp/nonl-wikitext2-test-first256.txt \
    --backend "$backend" --batches 1 2 3 4 --repeats 6 \
    --output "/tmp/nonlinear-w8-e2e-$backend.json"
done
```

## End-to-end residual add fusion

The same vLLM engine runs native W8A8, the online W8A8 kernel with external
PyTorch add, and the online W8A8 kernel with inline add. Prefill is native
in all three cases. The first QKV has no skip input, and the inline version
combines the remaining 63 adds per model decode step with the quantization
and projection kernels. The checkpoint uses ordinary packed INT8 weights.

Same RTX 3090, checkpoint, prompts and lengths as above. CUDA Graph is
disabled. One warmup per mode precedes six rounds that cycle through all
permutations of the execution order. Latencies are p50, in milliseconds.
Use the reproduction command above with `--backend vllm` and a fresh path
to measure all three columns in one run.

| BS | Decode external add | Decode inline add | Decode native vLLM | Decode reduction vs external | Decode speedup vs vLLM | Request external add | Request inline add | Request native vLLM |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 1 | 17.21 | 16.53 | 20.05 | 3.90% | 1.21× | 559.63 | 537.62 | 647.13 |
| 2 | 17.50 | 16.77 | 20.35 | 4.16% | 1.21× | 571.58 | 547.57 | 662.19 |
| 3 | 17.58 | 16.89 | 20.36 | 3.90% | 1.21× | 586.93 | 563.95 | 671.92 |
| 4 | 17.85 | 17.16 | 20.58 | 3.87% | 1.20× | 605.60 | 582.09 | 692.87 |

All 60 measured greedy continuations matched between external and inline add.
The CUDA unit tests also compare the sum, INT32 dot products and squared sums,
and FP16/BF16 outputs with zero tolerance. Full GPU regression reported
331 passed and 5 expected failures.
