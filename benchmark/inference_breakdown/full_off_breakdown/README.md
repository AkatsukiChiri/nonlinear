# Full Graph Off inference breakdown

RTX 3090, Llama-3-8B and OPT-6.7B, FP16/W8A8/W4A4, BS=1, input 512,
output 256. All measurements use the original Norm-enabled model and
dynamic activation quantization where applicable, with the same input IDs,
fixed 768-token static KV cache, eager prefill and eager decode loop as
the preceding Graph Off ablation. Llama uses its native eager RMSNorm.
OPT uses the decomposed FP32 LayerNorm reference. W8A8 uses vLLM INT8
CUTLASS, W4A4 uses QuaRot packed INT4 (group size 128), both with activation
reuse and FP16 LM head. No CUDA Graph is enabled.

Each configuration has one warmup, three capture-disabled requests and one full
Nsight Systems trace. The capture-disabled samples run inside the Nsight
process. The preceding standalone ablation's original-mode P50, measured
without launching Nsight and with the same prompt IDs, is recorded as a
separate reference. NVTX marks Linear, Softmax, Norm and independent
activation Quant/dequant. Fused GEMM scaling is included in Linear.
GPU activities are associated with the CPU NVTX range that launched them.
During GPU-active intervals, wall time is attributed to the corresponding
GPU activity; during GPU-idle intervals, the active CPU category is used.
Unmarked time is Other. This accounts for the complete traced request
once, including asynchronous overlap, scheduling and waiting. Kernel
durations, excluding memcpy/memset, are also reported as a separate check.
All displayed shares use the traced complete-request wall time as the
denominator. Instrumentation affects latency; the standalone P50 is the
independent end-to-end reference, and trace overhead is relative to it.

The Llama measurements run sequentially on GPU 0, and OPT measurements
run sequentially on GPU 1. Both are RTX 3090 cards.

[Excel table](breakdown.xlsx) · [Raw aggregate data](results.json)

All six traced output sequences match their standalone original-model
measurements. Each trace contains 16,640 Norm calls and 8,192 Softmax
calls; the integer configurations also record 32,768 independent
activation quantizations. The raw Nsight reports and SQLite exports are
in `/tmp/nonl-full-off-breakdown.L682R0`.

## Reproduce

```bash
out=$(mktemp -d /tmp/nonl-full-off-breakdown.XXXXXX)
p=benchmark/inference_breakdown/norm_ablation
export HF_HUB_OFFLINE=1 TOKENIZERS_PARALLELISM=false
export CUDA_HOME="$HOME/local_envs/cuda-12.4" TORCH_CUDA_ARCH_LIST=8.6 MAX_JOBS=2
export CC="$HOME/local_envs/gcc-11/bin/gcc" CXX="$HOME/local_envs/gcc-11/bin/g++"
run_model() {
  local model=$1 label=$2 prompt=$3 precision target
  for precision in FP16 W8A8 W4A4; do
    target="$out/$label-$precision"
    nsys profile --trace=cuda,nvtx --sample=none --cpuctxsw=none \
      --cuda-flush-interval=60000 --capture-range=cudaProfilerApi \
      --capture-range-end=stop --output="$target" \
      conda run -n nonl --no-capture-output python -m benchmark.inference_breakdown.full_off_breakdown.run \
      --model "$model" --prompt-ids "$prompt" --precision "$precision" --output "$target.json"
    nsys export --type sqlite --output "$target.sqlite" "$target.nsys-rep"
  done
}
CUDA_VISIBLE_DEVICES=0 run_model "$HOME/models/llama3-8b" llama "$p/results_static_eager.json"
CUDA_VISIBLE_DEVICES=1 run_model /dev/shm/nonl-opt-6.7b-20261214/verified/opt-6.7b opt "$p/results_opt_fp16_graph_off.json"
conda run -n nonl --no-capture-output python -m benchmark.inference_breakdown.full_off_breakdown.report \
  --traces "$out" --output benchmark/inference_breakdown/full_off_breakdown
```
