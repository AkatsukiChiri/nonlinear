# OPT‑2.7B LayerNorm 量化精度

单张 RTX 3090，OPT‑2.7B，FP16 模型状态和 KV cache。语料使用 WikiText‑2
raw test 前 256 个文本条目，从 token 序列等距抽取 64 个互不重叠的
160-token 窗口，BS=4。每个窗口用 128 token 做 prefill，随后用真实
续写做 teacher forcing。PPL 和 logits 统计覆盖每窗口 31 个 decode
位置，共 1,984 个位置。

- **FP16** 是原始 Hugging Face OPT 与 PyTorch SDPA。
- **Norm → Quant** 对 LayerNorm 的输出做动态 per-token QDQ，再线性投影。
- **Quant → Dequant → Norm** 先对 residual sum 做动态 per-token QDQ，
  再以 FP32 做 LayerNorm 和 Linear。
- **融合 kernel** 把同规则的前置激活量化、整数 LayerNorm 统计和
  Linear 合在 CUDA kernel 内。

每种精度的三条量化路径共用端到端性能测试导出的 checkpoint、
同一个 prefill KV cache，以及相同的 FP16 residual 和 attention。
三路只在 decode 的 QKV 和 FC1 改变量化与归一化的顺序或实现。
O projection 和 FC2 一律走相同的 PyTorch QDQ + Linear。参考线性
投影禁用 TF32，使用 FP32，输出转 FP16。W4A4 和 W8A8 各自使用相同的
权重码、scale、gamma 折叠与 beta/bias；跨精度的权重来自同一份 OPT 权重。

每种精度取首组 4 个窗口的首个 decode step 做额外同输入审计。对
32 层的 QKV 和 FC1 分别校验 residual sum、整数 dot、激活码的和与
平方和，并比较 FP16 投影输出。

## 正式结果

| 精度 | 原始 FP16 PPL | Norm → Quant PPL | Quant → Dequant → Norm PPL | 融合 kernel PPL |
|---|---:|---:|---:|---:|
| W8A8 | 18.1077 | 18.5877 | 18.4421 | 18.5132 |
| W4A4 | 18.1077 | 33,657.7319 | 13,145.6766 | 13,119.1669 |

| 精度 | 同历史 logits 对照 | MAE | RMSE | Top‑1 一致率 |
|---|---|---:|---:|---:|
| W8A8 | Norm → Quant 对 FP16 | 0.3717 | 0.4861 | 86.24% |
| W8A8 | 前置 fake 对 FP16 | 0.3643 | 0.4746 | 87.50% |
| W8A8 | 融合 kernel 对 FP16 | 0.3628 | 0.4733 | 87.45% |
| W8A8 | 前置 fake 对 Norm → Quant | 0.1598 | 0.2338 | 92.99% |
| W8A8 | 融合 kernel 对前置 fake | 0.1262 | 0.1744 | 94.10% |
| W4A4 | Norm → Quant 对 FP16 | 2.8227 | 3.5797 | 0.86% |
| W4A4 | 前置 fake 对 FP16 | 3.1930 | 3.9370 | 6.30% |
| W4A4 | 融合 kernel 对 FP16 | 3.1967 | 3.9407 | 6.25% |
| W4A4 | 前置 fake 对 Norm → Quant | 1.8595 | 2.3259 | 7.31% |
| W4A4 | 融合 kernel 对前置 fake | 0.0641 | 0.1672 | 98.24% |

W8A8 融合相对前置 fake 增加 0.0711 PPL（0.386%）。W4A4 当前逐通道
权重与动态 per-token absmax 配方在正常顺序下已出现大幅质量下降。
前置量化降低了该配方的 PPL，融合与前置 fake 的相对差为 −0.202%。

两个精度在正式实验首步审计中均通过了所有整数项的逐位检查。每种精度
比较 2,293,760 个投影元素，W8A8 的最大绝对误差为 0.0078125，W4A4
为 0.00390625。

## 完整 decode 同输入审计

另取一组 BS=4 的窗口，把审计扩到全部 31 个 decode step。每种精度
检查 1,984 个投影调用和 71,106,560 个 FP16 投影元素。Residual sum、
整数 dot、激活码的和与平方和全部逐位一致。

| 精度 | FP16 输出存在差异的比例 | 最大绝对误差 | 投影 RMSE |
|---|---:|---:|---:|
| W8A8 | 0.150% | 0.0078125 | 0.00003104 |
| W4A4 | 0.184% | 0.0078125 | 0.00001853 |

用下述命令加 `--groups 1 --audit-steps 31` 和新的输出文件可复现。

## W4A4 常规顺序精度消融

取正式实验前 16 个窗口的 496 个 decode 位置。FP16 和 W4A4 常规顺序
的逐 token NLL 与正式实验的对应位置逐位一致。消融开关同时作用于
prefill 与 decode。单独测试 A4 投影时，其余激活保留浮点，权重使用
浮点；仅折叠的参考在 FP32 中执行 LayerNorm 和投影。

| Norm → Quant 对照 | PPL |
|---|---:|
| 原始 FP16 | 19.64 |
| 仅折叠仿射参数，浮点参考 | 19.65 |
| 仅 W4 | 27.92 |
| 仅 A4 | 19,568.18 |
| W4A4 | 39,285.42 |
| 仅 QKV 用 A4 | 769.29 |
| 仅 FC1 用 A4 | 16,328.86 |
| 仅 O projection 用 A4 | 19.65 |
| 仅 FC2 用 A4 | 20.16 |
| W4 权重全部保留，QKV 和 FC1 用 A8，其余 A4 | 562.31 |
| W4 权重全部保留，所有投影用 A8 | 805.47 |

在另外记录的真实 FP16 decode 激活上，按实验的折叠方式对 QKV 和
FC1 使用无仿射 LayerNorm。32 层内，QKV 与 FC1 的平均
`absmax / p99(abs(x))` 分别为 32.88 和 33.29。A4 将原本非零的
激活分别有 83.81% 和 85.42% 舍入成零。A4 的步长为
`2 * absmax / 15`，因此通常低于 `absmax / 15` 的值会舍入成零。
FC1 的第 3 层（从 0 计）的比值为 100.92，新增零值占原非零值的
99.87%。在相同权重码下提高 QKV 和 FC1 的激活位宽大幅降低了 PPL，
但仍有明显精度差距。

## 复现

先按 [OPT 端到端实验](../README.md) 生成两份量化 checkpoint。以下
`checkpoint_dir` 指向包含 `checkpoint-4` 与 `checkpoint-8` 的目录。

```bash
export CUDA_VISIBLE_DEVICES=0 HF_HUB_OFFLINE=1
export CUDA_HOME=/home/mashaobo/local_envs/cuda-12.4
export CC=/home/mashaobo/local_envs/gcc-11/bin/gcc
export CXX=/home/mashaobo/local_envs/gcc-11/bin/g++
export TORCH_CUDA_ARCH_LIST=8.6 MAX_JOBS=2 OMP_NUM_THREADS=4
conda run -n nonl --no-capture-output python -m \
  benchmark.fused_layernorm_linear.quality_experiment.evaluate \
  --fp16 /home/mashaobo/models/opt-2.7b \
  --w4a4 "$checkpoint_dir/checkpoint-4" --w8a8 "$checkpoint_dir/checkpoint-8" \
  --corpus-text /tmp/nonl-wikitext2-test-first256.txt \
  --output /tmp/nonlinear-opt-layernorm-quality.json
```

消融使用上一步正式实验输出的 JSON 固定窗口和语料。

```bash
conda run -n nonl --no-capture-output python -m \
  benchmark.fused_layernorm_linear.quality_experiment.diagnose_w4a4 \
  --model /home/mashaobo/models/opt-2.7b --w4a4 "$checkpoint_dir/checkpoint-4" \
  --protocol /tmp/nonlinear-opt-layernorm-quality.json \
  --corpus-text /tmp/nonl-wikitext2-test-first256.txt \
  --output /tmp/nonlinear-opt-w4a4-ablation.json
```
