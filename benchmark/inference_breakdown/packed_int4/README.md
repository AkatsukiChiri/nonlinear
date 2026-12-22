# Llama 3 8B 和 OPT 6.7B 的端到端计时

[饼图](breakdown.png) · [实验表格](results.md) · [逐请求数据](results.json)

[OPT 使用基础张量运算 LayerNorm 的对照实验](../decomposed_norm/README.md)

## 模型和运行设置

- 单张 RTX 3090，PyTorch 2.6.0+cu124、Transformers 4.51.3、Nsight Systems 2023.4.4。两种精度共用 Hugging Face eager generation、eager attention 和同一种 Norm。每个配置预热 3 次，测量 10 次无追踪请求和 8 次有追踪请求。
- Batch size 1，128 个 WikiText-2 输入 token，32 个 greedy 输出 token。模型内配对使用相同输入 token IDs。完整请求包含 prefill、31 步 KV cache decode、选词及输出搬回主机。加载权重、权重打包和 tokenizer 在计时窗口外。Llama 使用本地 Meta Llama 3 8B 权重。 [Meta Llama 3 8B](https://huggingface.co/meta-llama/Meta-Llama-3-8B)
- OPT 使用 Facebook OPT-6.7B 仓库的等价 safetensors 转换分支 `refs/pr/31`。 [OPT 权重与转换记录](https://huggingface.co/facebook/opt-6.7b/discussions/31)
- W4A4 用 QuaRot 的 CUDA INT4 Tensor Core 投影。权重和激活均为有符号 INT4，两个整数打包为一个字节，沿输入通道每 128 个值使用一个 scale。权重在请求前打包，激活在请求中量化。Q/K/V 共用同一次激活量化，Llama 的 Gate/Up 也共用一次。Norm 保留 Hugging Face 原始实现、仿射参数和累加精度，Embedding 和 LM head 保持 FP16。 [QuaRot 源码](https://github.com/spcl/QuaRot)
- 实验使用宿主机已有的 QuaRot checkout，基础提交为 `5008669b08c1f11f9b64d52d16fddd47ca754c5a`，包含该 checkout 已有的 group-size 128 kernel 扩展。W4A4 记录附带本次编译的主要 CUDA 和 binding 源文件指纹。基准在 `nonl` 下 JIT 编译扩展，构建产物放在 `/tmp`。

## 归因

时间线以单个请求的 NVTX 区间为分母。GPU 活动关联到发起它的 CPU 区间，GPU 空闲期间采用当时的 CPU 标记。各类时间互斥，覆盖完整请求。剩余时间计入 Other，包括调度、未标记的算子、同步和数据搬运等。Quant/dequant 记录独立的在线激活量化。融合在整数 GEMM 内的反量化随该 kernel 计入 Linear，因此比较精度时也可合看 Linear 与 Quant/dequant。表格并列报告无追踪 p50、有追踪 p50 以及追踪开销。

Llama 的共享量化将每请求在线量化调用从 7,168 次减少到 4,096 次，复测的输出 token IDs 与独立量化路径一致。两种模型在 W4A4 下的 Linear 占比均下降。OPT 的 LayerNorm 平均归因为 51.48 ms（FP16）和 53.01 ms（W4A4），对应的请求总时间增加，因此占比从 5.60% 降至 4.20%。两种模型的 W4A4 无追踪端到端 p50 均高于各自的 FP16。

## 复现

设 `opt_path` 为 OPT-6.7B checkpoint 目录，目录名使用 `opt-6.7b`，并从仓库根目录执行。运行器从已保存的 JSON 恢复输入 token IDs。

```bash
trace_dir=$(mktemp -d /tmp/nonl-breakdown-packed.XXXXXX)
export CUDA_VISIBLE_DEVICES=0 HF_HUB_OFFLINE=1 TOKENIZERS_PARALLELISM=false
export CUDA_HOME="$HOME/local_envs/cuda-12.4" TORCH_CUDA_ARCH_LIST=8.6 MAX_JOBS=2
export CC="$HOME/local_envs/gcc-11/bin/gcc" CXX="$HOME/local_envs/gcc-11/bin/g++"
for model in "$HOME/models/llama3-8b" "$opt_path"; do
  for precision in FP16 W4A4; do
    target="$trace_dir/${model##*/}-$precision"
    nsys profile --trace=cuda,nvtx --sample=none --cpuctxsw=none \
      --capture-range=cudaProfilerApi --capture-range-end=stop --output="$target" \
      conda run -n nonl --no-capture-output python -m benchmark.inference_breakdown.run \
      --model "$model" --precision "$precision" \
      --quarot-source "$HOME/workspace/QuaRot" --reuse-packed-activation \
      --prompt-ids benchmark/inference_breakdown/packed_int4/results.json --output "$target.json"
    nsys export --type sqlite --output "$target.sqlite" "$target.nsys-rep"
  done
done
conda run -n nonl --no-capture-output python -m benchmark.inference_breakdown.report \
  --models llama3-8b opt-6.7b --traces "$trace_dir" \
  --output benchmark/inference_breakdown/packed_int4
```
