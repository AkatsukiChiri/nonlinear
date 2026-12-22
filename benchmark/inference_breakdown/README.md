# Llama 2 7B 和 OPT 2.7B 端到端耗时分解

[Llama 3 8B 和 OPT 6.7B 的 packed INT4 实验](packed_int4/README.md)

[2×2 饼图](breakdown.png) · [实验表格](results.md) · [逐请求数据](results.json)

## 实验设置

- 2026-12-14，单张 GeForce RTX 3090，PyTorch 2.6.0+cu124，Transformers 4.51.3，Nsight Systems 2023.4.4。
- 本地 Llama 2 7B 和 OPT 2.7B 权重。Batch size 1，每次从空 KV cache 开始，以 128 个 WikiText-2 prompt token 做 prefill，再走 31 个带 KV cache 的 decode step，共交付 32 个 greedy token。两个精度使用相同的模型权重来源和同一组模型内 prompt token IDs。
- Hugging Face/PyTorch eager 路径，使用独立的 RMSNorm 或 LayerNorm 和显式 Softmax。关闭 CUDA Graph，使用 eager attention，不调用项目融合或自定义 kernel。
- W4A4 将 decoder block 的 Linear 权重按输出通道离线量化，激活按 token 在线量化。两者使用 [-8, 7] 的整数码，存放于 INT8 张量，使用 PyTorch 自带的 INT8 GEMM 做 INT32 累加，再显式反量化。单 token decode 在 Linear 范围内补齐至 24 行以满足 CUDA `torch._int_mm` 的形状约束。Embedding、Norm 和 LM head 保持 FP16 路径，Norm 内部遵循原生实现的累加精度。表中 W4A4 耗时适用于这个 unfused 整数算术基线。

## 计时和归因

每种配置预热 3 个请求，同一进程记录 10 个无追踪墙钟样本和 8 个有 NVTX/CUDA 追踪样本。计时从 CPU token IDs 准备传入 GPU 开始，覆盖完整的 prefill、decode、greedy token 选择及将输出搬回 CPU。模型加载、权重量化和文本 tokenizer 在测量窗口外。所有重复样本验证生成长度和 token IDs 一致。

Nsight Systems 使用 CUDA runtime launch 的 correlation ID 将 GPU 活动映射到对应的 NVTX 区间。按请求内的统一时间线归因。GPU 忙碌的区间按其发起算子分类，GPU 空闲时采用当时的 CPU 算子标记。其余时间计入 Other，例如未标记的框架调度、KV cache 操作、attention matmul、残差与激活函数、token 选择和同步。重叠的 CPU/GPU 时间只计一次。Linear 包含 LM head，Softmax 范围覆盖 eager attention 的显式 softmax 调用，Norm 包含 block 内及模型末尾的归一化。

各占比为该类的平均毫秒数除以有追踪请求的平均墙钟时间。表格并列给出两类请求的 p50，用于衡量追踪开销。图中占比适用于有追踪的时间线，无追踪请求用于报告端到端延迟。JSON 保留逐请求的各类墙钟归因、GPU 活动时间和未标记的 GPU 空闲时间。

## 复现

在有可用 CUDA 设备且安装 Nsight Systems 的环境里，从仓库根目录运行。命令从已记录的 JSON 恢复相同的 prompt token IDs。原始 trace 和临时文件放在 `/tmp`。

```bash
trace_dir=$(mktemp -d /tmp/nonl-breakdown.XXXXXX)
export CUDA_VISIBLE_DEVICES=0 HF_HUB_OFFLINE=1 TOKENIZERS_PARALLELISM=false
for model_name in llama2-7b-hf opt-2.7b; do
  for precision in FP16 W4A4; do
    target="$trace_dir/$model_name-$precision"
    nsys profile --trace=cuda,nvtx --sample=none --cpuctxsw=none \
      --capture-range=cudaProfilerApi --capture-range-end=stop --output="$target" \
      conda run -n nonl --no-capture-output python -m benchmark.inference_breakdown.run \
      --model "$HOME/models/$model_name" --precision "$precision" \
      --prompt-ids benchmark/inference_breakdown/results.json --output "$target.json"
    nsys export --type sqlite --output "$target.sqlite" "$target.nsys-rep"
  done
done
conda run -n nonl --no-capture-output python -m benchmark.inference_breakdown.report \
  --traces "$trace_dir" --output benchmark/inference_breakdown
```
