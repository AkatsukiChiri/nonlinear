# W4A4 online decode

The CUDA kernel takes FP16 or BF16 activation and optional residual, rounds
their sum to the input dtype, and computes symmetric per-token INT4 codes
in [-8, 7]. The scale is `clamp(2 * absmax / 15, 1e-4, 1e4)`, matching
the PrefixQuant absmax experiment. Fold RMSNorm gamma into the weights
before weight quantization. The API takes one FP32 weight scale or one
per output channel. The first output stripe writes the residual sum, and
the K partitions write disjoint input intervals.

The weights stay packed, two codes per byte. The projection and a separate
statistics warp use signed INT4 `mma.m16n8k64` with INT32 accumulators.
The statistics warp reads the activation codes as both MMA operands and
keeps the diagonal of the resulting Gram matrix. Given integer dot `D`,
squared sum `S`, activation scale `sx`, weight scale `sw`, and input
width `K`, the epilogue implements
`(D * sw) / sqrt(S / K + epsilon / sx²)`.
[PTX matrix fragments](https://docs.nvidia.com/cuda/parallel-thread-execution/index.html#warp-level-matrix-fragment-mma-16864)

The benchmark supplies preallocated split-K workspace, so each call has
one CUDA kernel launch including residual and split reduction. It uses
N112 for both shapes, split-K=4 for QKV and split-K=2 for Gate/Up. The
wide projection uses a reciprocal quantization fast path with exact
division near INT4 rounding boundaries.

## Method

RTX 3090, Llama‑3 8B block 0, FP16 inputs, fixed seed input and residual.
Reconstruct signed W4 weights from the dense checkpoint using folded gamma
and per-output-channel absmax. Marlin uses the identical codes with an
offset of 8 and repeats the corresponding scales across AWQ K groups.
The vLLM W8A8 control expands these same weight codes to INT8. The two
stock paths have W4A16 and W8A8 activation/weight storage respectively.
The historical controls use vLLM 0.8.5 from the `nonl` environment.

The timed path starts at two FP16 inputs and ends at projection and residual
outputs. Native residual operators mutate two scratch input buffers, which
the benchmark resets before each timed sample. Timing uses CUDA events
with host synchronization and CUDA Graph disabled. Packing and workspace
allocation are outside timing. The benchmark also checks the fused output
against explicit PyTorch INT4 QDQ and RMSNorm.

## Final layer measurements

### vLLM 0.26.0 Humming W4A4

The same RTX 3090 ran the fused kernel and vLLM in the
`nonlinear-vllm-026` environment with PyTorch 2.11.0+cu129 and Humming
0.1.10. Both paths use identical signed INT4 weight codes and per-output
channel scales. The fused path quantizes the residual sum and normalizes
using its integer squared sums. The vLLM path uses its fused residual
add and RMSNorm followed by Humming's dynamic per-token INT4 quantization
and INT4 GEMM. Each output was checked against its corresponding PyTorch
reference before timing.

Latency in µs is the median of six eager p50s from two independent processes,
with three repeats of 200 samples per process. Speedup ranges use paired p50s
from each repeat. CUDA Graph was disabled throughout.

| Projection | BS | Fused W4A4 | vLLM Humming W4A4 | Speedup |
|---|---:|---:|---:|---:|
| QKV | 1 | 46.08 | 269.38 | 5.43–6.04× |
| QKV | 2 | 46.08 | 233.99 | 4.77–5.37× |
| QKV | 3 | 48.64 | 234.50 | 4.59–5.00× |
| QKV | 4 | 48.64 | 235.50 | 4.57–5.05× |
| Gate/Up | 1 | 114.16 | 278.01 | 2.32–2.59× |
| Gate/Up | 2 | 113.66 | 277.98 | 2.36–2.50× |
| Gate/Up | 3 | 114.69 | 275.97 | 2.36–2.47× |
| Gate/Up | 4 | 120.51 | 275.85 | 2.24–2.36× |

The geometric mean of the eight per-case median speedups was 3.50×.
These are decode layer measurements on synthetic activations.

### End-to-end Llama-3 8B generation

One RTX 3090 ran both modes in the same vLLM 0.26.0 engine with Humming
0.1.10, FlashAttention 2, V2 Model Runner, and CUDA Graph disabled.
The 32-layer model ran five measured requests per mode and batch after
warmup. Each sequence consumed 128 WikiText-2 prompt tokens and generated
32 greedy tokens. Request p50 includes prefill, decode, and engine
scheduling. Decode p50 covers the 31 KV-cached steps after prefill.

| BS | vLLM request p50 (ms) | Fused request p50 (ms) | Request speedup | vLLM decode p50 (ms/token) | Fused decode p50 (ms/token) | Decode speedup |
|---:|---:|---:|---:|---:|---:|---:|
| 1 | 1209.47 | 846.10 | 1.43× | 37.71 | 25.94 | 1.45× |
| 2 | 1243.05 | 876.73 | 1.42× | 38.63 | 26.70 | 1.45× |
| 3 | 1244.22 | 870.47 | 1.43× | 38.66 | 26.78 | 1.44× |
| 4 | 1232.95 | 865.61 | 1.42× | 38.49 | 26.60 | 1.45× |

At BS=4, aggregate decode throughput increased from 103.6 to 149.9 tokens/s.
The shared prefill took 36–38 ms in both modes. Decode still runs attention,
the output and down projections, logits, and sampling through vLLM.
The experiment checks that the fused path handles both target projections
in all 32 layers at each decode step. Native Humming prefill produced
different first tokens across some identical requests, so the benchmark
records first-token variation and compares latency at fixed sequence
lengths. It does not evaluate generation accuracy.

### Matched W4A4 and W8A8 end-to-end results

Both checkpoints were quantized from the same Llama‑3 8B weights. This
comparison uses the same RTX 3090, vLLM 0.26.0+cu129, PyTorch 2.11.0+cu129,
V2 Model Runner, FlashAttention 2, and exact prompt token IDs for all
four paths. CUDA Graph, prefix caching, and asynchronous scheduling were
disabled. Both modes at each precision share the same checkpoint and prefill.
W4A4 uses Humming 0.1.10 and W8A8 uses CUTLASS INT8 for native projections.
Each mode was warmed up and then measured five times at every batch size.
Each request uses 128 input tokens and produces 32 tokens per sequence.

| BS | Native W4A4 decode (ms/step) | Fused W4A4 decode | Native W8A8 decode | Fused W8A8 decode |
|---:|---:|---:|---:|---:|
| 1 | 36.84 | 25.20 | 22.79 | 17.89 |
| 2 | 37.17 | 25.65 | 23.16 | 18.31 |
| 3 | 36.99 | 25.60 | 23.32 | 18.39 |
| 4 | 37.16 | 25.62 | 23.28 | 18.37 |

| BS | Native W4A4 request (ms) | Fused W4A4 request | Native W8A8 request | Fused W8A8 request |
|---:|---:|---:|---:|---:|
| 1 | 1183.30 | 819.93 | 733.73 | 579.74 |
| 2 | 1190.17 | 833.47 | 746.30 | 594.70 |
| 3 | 1183.79 | 830.14 | 767.74 | 615.47 |
| 4 | 1189.86 | 833.59 | 775.71 | 621.64 |

All reported latencies are p50. Native W4A4 took 1.59–1.62× as long as native
W8A8 per decode step. Fusion accelerated decode by 1.44–1.46× at W4A4 and
1.26–1.27× at W8A8. At BS=4, aggregate decode throughput was 107.2 and
155.6 tokens/s for native and fused W4A4, and 170.4 and 215.4 tokens/s for
native and fused W8A8. The W4A4 prefill first token varied across repeated
identical requests at BS=1 and 4 in both modes.

### Historical vLLM 0.8.5 controls

Latency in µs is the median of three eager run p50s, with 200 samples
in each run. Speedup ranges pair the fused path with each baseline
within the same run.

| Projection | BS | W4A4 | vLLM W4A16 | vLLM W8A8 | vs W4A16 | vs W8A8 |
|---|---:|---:|---:|---:|---:|---:|
| QKV | 1 | 38.91 | 70.66 | 100.35 | 1.82–1.82× | 2.58–2.61× |
| QKV | 2 | 39.94 | 69.63 | 99.33 | 1.68–1.76× | 2.40–2.49× |
| QKV | 3 | 41.86 | 69.63 | 99.33 | 1.66–1.68× | 2.37–2.39× |
| QKV | 4 | 40.96 | 70.43 | 99.33 | 1.72–1.74× | 2.42–2.49× |
| Gate/Up | 1 | 104.45 | 125.95 | 219.14 | 1.20–1.21× | 2.10–2.10× |
| Gate/Up | 2 | 103.42 | 124.93 | 218.29 | 1.21–1.21× | 2.11–2.12× |
| Gate/Up | 3 | 105.26 | 124.93 | 218.11 | 1.19–1.19× | 2.07–2.09× |
| Gate/Up | 4 | 110.59 | 124.93 | 218.11 | 1.13–1.14× | 1.97–1.98× |

The W4A16 comparison remains below 2× in all eight configurations.
Gate/Up BS=4 also remains below 2× against the W8A8 control.
These are layer timings with synthetic activations.

For diagnosis, Nsight Compute profiled Gate/Up BS=4 and split-K=2
under CUDA Graph. The single kernel read 59.43 MB from DRAM and used
60.71% of peak DRAM throughput. The dense INT4 weight payload was 56 MiB.
The profile ran separately from the eager measurements above.

GPU regression passed 350 tests with 5 expected failures. W4A4 tests
check the rounded residual, integer projection and squared sums exactly,
and the floating-point projection within the dtype tolerance.

## Optimization stop rule

The metric is the geometric mean of layer p50 across eight configurations
(QKV and Gate/Up at BS=1–4). Each candidate receives the same split-K sweep
(2, 4, 6 and 8). The per-configuration best split was used for this tuning
summary. Lower is better.

| Candidate | Geometric mean (µs) |
|---|---:|
| First implementation | 64.81 |
| Reciprocal quantization and warp reduction | 65.13 |
| Grouped K128 prefetch and staging | 64.19 |
| Warp-owned pipeline and CTA-local quantization | 64.45 |
| Minimum across all implementations for each row | 62.34 |

The last row is the optimistic envelope and improves on the first version
by 3.81%. The selected deployment combines the first version for QKV and
the reciprocal path for Gate/Up. The three attempts triggered the under-5%
cumulative stop criterion.

## Reproduce

`prepare_llama` creates a local compressed-tensors checkpoint at each
precision for `bench_llama_e2e`. All seven decoder projections per layer
use the selected precision.
The embedding and language-model head use FP16. QKV and Gate/Up fold
RMSNorm gamma before weight quantization, and their checkpoint norms
use unit weights. Both modes use the same checkpoint and vLLM engine.
During fixed-size decode, the fused mode switches QKV and Gate/Up
in every decoder layer to the single kernel. Prefill, KV cache,
attention, output projection, down projection and greedy sampling
run through vLLM in both modes.

```bash
export CUDA_VISIBLE_DEVICES=0 VLLM_ENABLE_V1_MULTIPROCESSING=0
export VLLM_USE_FLASHINFER_SAMPLER=0
export CC=/home/mashaobo/local_envs/gcc-11/bin/gcc
export CXX=/home/mashaobo/local_envs/gcc-11/bin/g++
export TORCH_CUDA_ARCH_LIST=8.6 MAX_JOBS=2
run_dir=$(mktemp -d /tmp/nonlinear-w4a4-e2e.XXXXXX)
for bits in 8 4; do
  conda run -n nonlinear-vllm-026 --no-capture-output python -m \
    benchmark.fused_rmsnorm_linear_w4a4.prepare_llama --bits "$bits" \
    --model /home/mashaobo/models/llama3-8b --output "$run_dir/checkpoint-$bits"
  conda run -n nonlinear-vllm-026 --no-capture-output python -m \
    benchmark.fused_rmsnorm_linear_w4a4.bench_llama_e2e --bits "$bits" \
    --model "$run_dir/checkpoint-$bits" --corpus-text /tmp/nonl-wikitext2-test-first256.txt \
    --output "$run_dir/results-$bits.json"
done
```

`bench_humming` runs the vLLM 0.26.0 comparison. The conda environment
provides CUDA 12.9 and selects nvcc for Humming's JIT.

```bash
export CUDA_VISIBLE_DEVICES=0
export CC=/home/mashaobo/local_envs/gcc-11/bin/gcc
export CXX=/home/mashaobo/local_envs/gcc-11/bin/g++
export TORCH_CUDA_ARCH_LIST=8.6 MAX_JOBS=2
conda run -n nonlinear-vllm-026 --no-capture-output python -m \
  benchmark.fused_rmsnorm_linear_w4a4.bench_humming \
  --model /home/mashaobo/models/llama3-8b --samples 200 --repeats 3 \
  --output /tmp/nonlinear-w4a4-humming-repeat.json
```

`bench_decode` runs the historical comparison.

```bash
export CUDA_VISIBLE_DEVICES=0
export CUDA_HOME=/home/mashaobo/local_envs/cuda-12.4
export CC=/home/mashaobo/local_envs/gcc-11/bin/gcc
export CXX=/home/mashaobo/local_envs/gcc-11/bin/g++
export TORCH_CUDA_ARCH_LIST=8.6 MAX_JOBS=2
conda run -n nonl --no-capture-output python -m \
  benchmark.fused_rmsnorm_linear_w4a4.bench_decode \
  --model /home/mashaobo/models/llama3-8b --splits 2 4 --samples 200 \
  --output /tmp/nonlinear-w4a4-repeat.json
```
