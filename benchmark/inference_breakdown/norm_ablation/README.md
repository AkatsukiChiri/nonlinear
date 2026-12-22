# Graph Off end-to-end Norm and Quant ablation

RTX 3090, BS=1, 512 input and 256 output tokens, FP16 / W8A8 / W4A4.
CUDA Graph disabled throughout the reported experiments. Llama-3-8B and
OPT-6.7B use the same static-cache eager generation procedure, a fixed
768-token cache, an eager prompt prefill, 255 decode steps and greedy token
selection with EOS suppressed to fix the output length. The original
Llama FP16 dynamic-cache `generate()` result is separately labeled as
a historical Graph Off reference in the workbook.

The Llama baseline uses the existing Hugging Face elementary-operation
RMSNorm implementation. OPT uses the decomposed FP32 LayerNorm described
in [normalization.py](../normalization.py), preserving original weights,
bias and epsilon. Both have 65 normalization modules. The no-Norm modes
replace each of them with `nn.Identity`.

W8A8 uses vLLM CUTLASS INT8 with per-output-channel weights and per-token
activation quantization. W4A4 uses the existing QuaRot signed INT4 kernels
with group size 128, including GEMM scaling epilogue. Q/K/V share activation
quantization, and Llama Gate/Up also share it. In the Norm+Quant bypass,
each activation group uses fixed real integer activation codes and scales
collected from the first prefill and decode step of the no-Norm path before
timing. The corresponding GEMM, scaling epilogue, shapes, and biases
remain in operation. Embeddings and LM head are FP16.
The local QuaRot kernel changes are preserved in
[quarot-kernels.diff](../decomposed_norm/quarot-kernels.diff); the measured
W4A4 records include the source digest.

Each condition runs two warmups and five measured full requests with
rotating execution order. Timing synchronizes the device before and after
each request and includes prompt/result transfers, cache reset, prefill and
decode. Separate untimed runs verify finite logits. The ablation changes
generated token values, while lengths remain fixed.

The workbook contains one consolidated CUDA Graph Off sheet. Norm delta is
original P50 minus no-Norm P50. Quant delta is no-Norm P50 minus no-Norm
and no-online-Quant P50. Percentage shares use original P50 as denominator.

[Excel results](norm_ablation.xlsx)

## Saved measurements

- [Llama FP16 dynamic cache reference](results.json)
- [Llama FP16 static eager](results_static_eager.json)
- [Llama W8A8 static eager](results_w8a8_graph_off.json)
- [Llama W4A4 static eager](results_llama_w4a4_graph_off.json)
- [OPT FP16 static eager](results_opt_fp16_graph_off.json)
- [OPT W8A8 static eager](results_opt_w8a8_graph_off.json)
- [OPT W4A4 static eager](results_opt_w4a4_graph_off.json)

Llama W4A4 uses GPU 0. OPT precision comparisons are run sequentially on GPU 1,
also an RTX 3090. The Llama W4A4 and OPT experiments can run concurrently
on separate devices. The retained Llama FP16 and W8A8 were measured on GPU 0
in the earlier experiments.

## Reproduce new experiments

```bash
export HF_HUB_OFFLINE=1 TOKENIZERS_PARALLELISM=false
export CUDA_HOME="$HOME/local_envs/cuda-12.4" TORCH_CUDA_ARCH_LIST=8.6 MAX_JOBS=2
export CC="$HOME/local_envs/gcc-11/bin/gcc" CXX="$HOME/local_envs/gcc-11/bin/g++"
p=benchmark/inference_breakdown/norm_ablation
CUDA_VISIBLE_DEVICES=0 conda run -n nonl --no-capture-output python -m benchmark.inference_breakdown.norm_ablation.off_run \
  --model "$HOME/models/llama3-8b" --prompt-ids "$p/results.json" --precision W4A4 \
  --output "$p/results_llama_w4a4_graph_off.json"
opt=/dev/shm/nonl-opt-6.7b-20261214/verified/opt-6.7b
for precision in FP16 W8A8 W4A4; do
  CUDA_VISIBLE_DEVICES=1 conda run -n nonl --no-capture-output python -m benchmark.inference_breakdown.norm_ablation.off_run \
    --model "$opt" --prompt /tmp/nonl-wikitext2-test-first256.txt --precision "$precision" \
    --output "$p/results_opt_${precision,,}_graph_off.json"
done
conda run -n nonl --no-capture-output python -m benchmark.inference_breakdown.norm_ablation.report \
  --results "$p/results.json" --matched-eager "$p/results_static_eager.json" \
  --w8-off "$p/results_w8a8_graph_off.json" --w4-off "$p/results_llama_w4a4_graph_off.json" \
  --opt-fp16 "$p/results_opt_fp16_graph_off.json" --opt-w8 "$p/results_opt_w8a8_graph_off.json" \
  --opt-w4 "$p/results_opt_w4a4_graph_off.json" --output "$p/norm_ablation.xlsx"
```
