# PrefixQuant W4A4 在线量化顺序实验

实验用 Llama‑3‑8B 和本地 PrefixQuant checkout。按原项目配方使用
Hadamard 旋转、RMSNorm gamma 折叠、固定前缀、W4A4KV4 和无微调
的 block-wise MSE 初始化。三个分支共享校准后的模型，权重、KV4
和其他激活量化点保持固定。

| 路径 | QKV 和 Gate/Up 前的 64 个激活量化点 |
|---|---|
| 静态对照 | PrefixQuant 原始 RMSNorm → 静态 QDQ |
| 在线基线 | RMSNorm → 对称 per-token INT4 QDQ |
| 交换顺序 | 对称 per-token INT4 QDQ → RMSNorm |

在线分支调用 PrefixQuant 的动态 fake quant，使用 FP32 求 scale、
舍入和反量化，按完整 token 的 absmax 定标。码值范围为
`[-8, 7]`，scale 为 `clamp(2 * absmax / 15, 1e-4, 1e4)`。
本轮采用 absmax，未启用可学习动态裁剪。交换后的 RMSNorm 以 FP32
计算，并使用模型原始 epsilon。结果转换回模型 dtype，再送入原投影。

完整 PPL 沿用上游 WikiText‑2 2048-token 分段协议。Decode 对照
另外使用 64 个互不重叠的 160-token 窗口，每个窗口以同一条原生
静态路径 prefill 128 token，接着用真实语料作 teacher forcing。
评分排除 prefill 预测的首个续写 token，共 1,984 个 decode 位置。
结果 JSON 包含各位置 NLL、汇总 PPL、在线两条路径的 logits 差和
top‑1 一致数。沿用规划中的 1% 相对 PPL 增幅作为初筛门槛。

静态复现的 checkpoint 是本地 `llama3-8b`，固定前缀检测得到
BOS 128000。完整 WikiText‑2 共评测 141 个 2,048-token 分段。
论文中同模型、无微调的 PrefixQuant‑O2 W4A4KV4 参考 PPL 为 7.93。
[论文表 5](https://arxiv.org/pdf/2410.05265#page=8)

## 实测结果

硬件为 RTX 3090，PyTorch 2.6.0+cu124，Transformers 4.45.0，
PrefixQuant revision `60b74237cf2cf20e3354569d998ab708ff598ce3`。
本地静态 PPL 与论文参考相差 −0.00926。

| 路径 | 完整 WikiText‑2 PPL | 固定 prefill 的 decode PPL |
|---|---:|---:|
| 静态 PrefixQuant | 7.920744 | 10.138728 |
| 在线 RMSNorm → QDQ | 8.189254 | 10.332496 |
| 在线 QDQ → RMSNorm | 8.177088 | 10.254728 |
| 交换顺序的差值 | −0.012166（−0.149%） | −0.077768（−0.753%） |

两种口径均通过相对在线基线的 1% PPL 增幅筛选线。交换后的完整
PPL 相对静态配方仍高 3.24%。固定 prefill 的 decode 对照中，
交换使平均 NLL 降低 0.007555 nats/token，logits RMSE 为 0.89461，
top‑1 一致为 1,565 / 1,984（78.88%）。

[完整结果与逐 token NLL](results.json)

## 复现

使用 `nonl` 的 Torch 和现有 Python 3.10 依赖。以下 overlay
复用 `duquant` 已安装的包，避免修改环境。若当前环境已具备
PrefixQuant 所需依赖，可直接运行第二段命令。无可用的 Hadamard
扩展时，runner 使用 PrefixQuant 自带的 PyTorch Hadamard 参考运算。

```bash
mkdir -p /tmp/nonlinear-prefixquant-deps
deps=/home/mashaobo/miniconda3/envs/duquant/lib/python3.10/site-packages
for package in datasets pyarrow pyarrow_hotfix dill multiprocess xxhash pandas pytz \
  dateutil python_dateutil six tzdata accelerate transformers tokenizers termcolor \
  fsspec aiohttp aiohappyeyeballs aiosignal attrs frozenlist multidict propcache yarl numpy; do
  for item in "$deps/$package" "$deps/$package.py" "$deps/$package"-*.dist-info "$deps/$package.libs"; do
    if test -e "$item"; then ln -sfn "$item" /tmp/nonlinear-prefixquant-deps/; fi
  done
done
export PYTHONPATH=/tmp/nonlinear-prefixquant-deps
```

```bash
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 HF_DATASETS_OFFLINE=1
export CUDA_VISIBLE_DEVICES=0,1
conda run -n nonl --no-capture-output python -m \
  benchmark.norm_quantization.w4a4_experiment.evaluate \
  --checkout third_party/PrefixQuant --dataset-cache /home/mashaobo/.cache/huggingface/datasets \
  --groups 16 --batch 4 --output /tmp/prefixquant-w4a4-repeat.json -- \
  --model_path /home/mashaobo/models/llama3-8b --model_name Llama-3-8b \
  --cache_dir /tmp/prefixquant-w4a4-cache --output_dir /tmp/prefixquant-w4a4-run \
  --wbits 4 --input_bits 4 --input_mode static --input_sym \
  --v_bits 4 --k_bits 4 --kv_group_size 128 --kv_mode static \
  --mse_init --pre_rotate --down_online_had --qk_online_had --set_prefixed_tokens \
  --eval_ppl --max_memory 19GiB
```
