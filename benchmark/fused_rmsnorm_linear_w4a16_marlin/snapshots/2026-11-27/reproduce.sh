#!/usr/bin/env bash
set -euo pipefail

# Run from the repository root.
if [[ $# -ne 3 ]]; then
  echo "Usage: bash $0 LLAMA2_CHECKPOINT LLAMA31_AWQ_CHECKPOINT NEW_RESULT_DIR" >&2
  exit 2
fi
llama2=$1
llama31=$2
results=$3
export CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-0}"
mkdir "$results"
mkdir "$results/rmsnorm-linear" "$results/residual-three-path"

bench() {
  local checkpoint=$1 projection=$2 stripe=$3 output=$4
  shift 4
  conda run -n nonl --no-capture-output python -m \
    benchmark.fused_rmsnorm_linear_w4a16_marlin.bench_llama_all_layers \
    --model "$checkpoint" --projection "$projection" --csv "$output" \
    --dynamic-b --eager-pair --max-batch 4 --dynamic-stripe-n "$stripe" "$@"
}

for mode in rmsnorm-linear residual-three-path; do
  if [[ $mode == residual-three-path ]]; then
    options=(--residual-add --samples 36)
  else
    options=(--samples 35)
  fi
  bench "$llama2" qkv 128 "$results/$mode/l2-qkv.csv" "${options[@]}"
  bench "$llama2" gate_up 128 "$results/$mode/l2-gate.csv" "${options[@]}"
  bench "$llama31" qkv 64 "$results/$mode/l3-qkv.csv" "${options[@]}"
  bench "$llama31" gate_up 128 "$results/$mode/l3-gate.csv" "${options[@]}"
done
bench "$llama31" qkv 128 "$results/rmsnorm-linear/l3-qkv-bs4-s16.csv" \
  --samples 35 --batch 4 --dynamic-split-k 16
