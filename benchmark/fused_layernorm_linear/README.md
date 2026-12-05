# Online LayerNorm + Linear decode benchmark

Single RTX 3090, OPT-2.7B block 0, FP16 input and residual, vLLM 0.26.0+cu129.
QKV concatenates the three attention projections from input width 2560 to
output width 7680. FC1 maps width 2560 to 10240. The fused split-K is 4 for
QKV and 2 for FC1. Both paths use identical integer weight codes and
effective scales, with gamma folded into the weights and the LayerNorm
beta contribution folded into the projection bias.

The native path uses residual add, PyTorch LayerNorm as in vLLM's OPT
implementation, then dynamic per-token vLLM Humming INT4 or CUTLASS INT8
Linear. The fused path quantizes before LayerNorm and uses the integer
statistics epilogue. Both are checked against their respective references
before timing. The inputs are synthetic. Timings cover residual and
projection output, with weight preparation and workspace allocation outside
timing. CUDA Graph is disabled. Each configuration uses three interleaved
repeats of 200 samples after warmup, timed with CUDA events.

## RTX 3090 results

Latency is in µs and shows the median of three run p50s. Speedup is the
median of three within-run vLLM-to-fused latency ratios.

| Projection | BS | vLLM W4A4 | Fused W4A4 | Speedup | vLLM W8A8 | Fused W8A8 | Speedup |
|---|---:|---:|---:|---:|---:|---:|---:|
| QKV | 1 | 233.95 | 40.85 | 5.73× | 131.07 | 56.29 | 2.33× |
| QKV | 2 | 239.82 | 41.84 | 5.73× | 129.02 | 56.32 | 2.29× |
| QKV | 3 | 239.04 | 46.08 | 5.19× | 130.05 | 57.34 | 2.28× |
| QKV | 4 | 238.11 | 44.03 | 5.41× | 130.05 | 59.39 | 2.19× |
| FC1 | 1 | 246.78 | 46.90 | 5.26× | 141.31 | 54.74 | 2.57× |
| FC1 | 2 | 237.57 | 47.10 | 5.04× | 139.26 | 59.39 | 2.34× |
| FC1 | 3 | 238.59 | 51.20 | 4.66× | 139.26 | 56.19 | 2.48× |
| FC1 | 4 | 236.54 | 55.30 | 4.28× | 139.26 | 56.32 | 2.47× |

Across all paired repeats, speedup ranged from 4.27× to 5.80× for W4A4
and 2.19× to 2.58× for W8A8. These are eager layer measurements.

## End-to-end OPT generation

The end-to-end benchmark exports both precisions from the same local
OPT-2.7B weights. All six decoder projections use the selected precision.
The native and fused paths share the checkpoint, vLLM engine, prefill,
attention, output projection, FC2, and sampling. Fused decode replaces QKV
and FC1 in all 32 layers. It carries the previous layer's FFN residual
into the next layer's QKV kernel and materializes the final FFN residual
before the model's final LayerNorm.

On one RTX 3090 with CUDA Graph disabled, each configuration uses 128
prompt tokens, 32 output tokens, one warmup per mode, and five paired
measurements. The benchmark checks the number of fused decoder layer
calls and output lengths for every request.

| BS | Native W4A4 decode | Fused W4A4 decode | Speedup | Native W8A8 decode | Fused W8A8 decode | Speedup |
|---:|---:|---:|---:|---:|---:|---:|
| 1 | 34.98 ms | 22.32 ms | 1.57× | 20.88 ms | 14.88 ms | 1.40× |
| 2 | 34.83 ms | 22.19 ms | 1.57× | 20.96 ms | 14.95 ms | 1.40× |
| 3 | 35.20 ms | 22.46 ms | 1.57× | 21.14 ms | 15.09 ms | 1.40× |
| 4 | 34.65 ms | 22.19 ms | 1.56× | 21.03 ms | 15.04 ms | 1.40× |

Decode latency is the p50 across the 31 cached generation steps of each
request. Full-request p50 speedup was 1.53–1.55× at W4A4 and 1.38–1.39×
at W8A8. At BS=4 aggregate decode throughput was 114.95 → 179.96 tokens/s
for W4A4 and 189.30 → 265.12 tokens/s for W8A8. All paired first tokens
from prefill matched. Greedy continuations differed in decode. The two
paths place activation quantization on different sides of LayerNorm and
the benchmark measures latency at fixed lengths.

### Reproduce end to end

```bash
export CUDA_VISIBLE_DEVICES=0 VLLM_ENABLE_V1_MULTIPROCESSING=0
export VLLM_USE_FLASHINFER_SAMPLER=0 HF_HUB_OFFLINE=1
export CC=/home/mashaobo/local_envs/gcc-11/bin/gcc
export CXX=/home/mashaobo/local_envs/gcc-11/bin/g++
export TORCH_CUDA_ARCH_LIST=8.6 MAX_JOBS=2 OMP_NUM_THREADS=4
run_dir=$(mktemp -d /tmp/nonlinear-opt-layernorm-e2e.XXXXXX)
for bits in 4 8; do
  conda run -n nonlinear-vllm-026 --no-capture-output python -m \
    benchmark.fused_layernorm_linear.prepare_opt --bits "$bits" \
    --model /home/mashaobo/models/opt-2.7b --output "$run_dir/checkpoint-$bits"
  conda run -n nonlinear-vllm-026 --no-capture-output python -m \
    benchmark.fused_layernorm_linear.bench_opt_e2e --bits "$bits" \
    --model "$run_dir/checkpoint-$bits" --corpus-text /tmp/nonl-wikitext2-test-first256.txt \
    --output "$run_dir/w$bits.json"
done
```

## Reproduce

```bash
export CUDA_VISIBLE_DEVICES=0
export CC=/home/mashaobo/local_envs/gcc-11/bin/gcc
export CXX=/home/mashaobo/local_envs/gcc-11/bin/g++
export TORCH_CUDA_ARCH_LIST=8.6 MAX_JOBS=2 OMP_NUM_THREADS=4
conda run -n nonlinear-vllm-026 --no-capture-output python -m \
  benchmark.fused_layernorm_linear.bench_decode \
  --model /home/mashaobo/models/opt-2.7b --output /tmp/nonlinear-layernorm-decode.json
```
