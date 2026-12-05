# OPT‑2.7B PrefixQuant W4A4KV4 精度对照

单张 RTX 3090。沿用原 OPT 实验的 WikiText‑2 raw test 窗口和真实续写，
每个窗口先 prefill 128 个语料 token，再计算 31 个 decode 位置的
逐 token NLL。64 个窗口共 1,984 个评分位置。

## 校准与比较口径

- 使用 PrefixQuant 的归一化仿射折叠、Hadamard 旋转、固定前缀选择准则、
  权重输出 MSE 和静态张量 MSE。残差流旋转保持全 1 方向，使旋转和
  LayerNorm 的中心化可交换。Q/K 在 OPT 的每个 attention head 内使用
  相同的离线旋转。FC2 的激活使用在线 Hadamard。
- 用 64 条 Pile 序列统计 FC2 输入中的离群 token，阈值为序列中位数的
  64 倍。按 PrefixQuant 的规则加入高频离群 token 和 BOS，并为固定前缀
  预生成 FP16 KV。
- 取另一组 8 条 1,024-token Pile 序列，每 4 个位置采一个样本，用于 W4
  对称逐输出通道校准以及 A4、KV4 的 MSE 初始化。对静态 scale 在每个
  OPT block 的前 2 条、各 256 个位置上用 block 输出 MSE 做粗搜和细搜。
  该适配保留 LayerNorm，静态 A4 为逐张量，KV4 模拟为逐 head 对称
  QDQ 后写入 FP16 cache。
- 量化路径共用 W4 权重码、静态 A4 prefill、固定前缀、KV4 规则和
  O projection／FC2 的静态 A4。全静态路径保留校准后的 decode scale。
  另外三路仅替换 decode 的 QKV 和 FC1，分别使用在线逐 token
  LayerNorm → QDQ、QDQ → LayerNorm，以及整数融合 CUDA kernel。
- 原始 FP16 使用 Hugging Face OPT。另测旋转后的 FP16 加同一个固定
  前缀，观察前缀和位置偏移的影响。首组首步做 32 层 × 2 个投影的
  同输入审计，要求 residual sum、整数 dot、激活码的和与平方和逐位一致。

## 正式结果

| 路径 | NLL | PPL | 对原始 FP16 的 logits RMSE | 对原始 FP16 的 top‑1 一致率 |
|---|---:|---:|---:|---:|
| 原始 FP16 | 2.89634 | 18.1077 | — | — |
| 旋转后 FP16 + 固定前缀 | 2.87408 | 17.7091 | — | — |
| PrefixQuant 全静态 | 8.31095 | 4,068.17 | 3.2658 | 6.00% |
| PrefixQuant + LayerNorm → 在线 Quant | 8.32220 | 4,114.21 | 3.3833 | 5.19% |
| PrefixQuant + 在线 Quant → Dequant → LayerNorm | 8.29741 | 4,013.48 | 3.3694 | 5.70% |
| PrefixQuant + 前置量化融合 CUDA kernel | 8.31862 | 4,099.50 | 3.3749 | 5.44% |

| 同历史 logits 对照 | MAE | RMSE | Top‑1 一致率 |
|---|---:|---:|---:|
| 前置 fake 对常规顺序 | 0.6585 | 0.9285 | 40.07% |
| 融合 kernel 对常规顺序 | 0.6704 | 0.9489 | 38.51% |
| 融合 kernel 对前置 fake | 0.5959 | 0.8409 | 45.31% |

常规顺序的 PPL 从原 W4A4 配方的 33,657.73 降至 4,114.21。
全静态路径仍为 4,068.17，整体 W4A4KV4 质量仍远低于 FP16。
原始 FP16 的逐 token NLL 与原实验逐位一致。旋转前后的 FP16
在 512 个位置的 top‑1 一致率为 100%，logits RMSE 为 0.00638。
固定前缀仅包含 `</s>`（token ID 2）。

前置 fake 的 PPL 比常规顺序低 2.45%，融合比前置 fake 高 2.14%。
同输入审计的 64 次投影均通过整数逐位校验。2,293,760 个 FP16
投影元素上的 RMSE 为 0.00002677，最大绝对误差为 0.015625。
完整模型的融合与 fake 路径在这批输入上存在明显 logits 分歧。

现有 LayerNorm 低比特回归测试 20 项通过。

## FC2 消融与适配

取正式评测的前 16 个窗口，共 496 个 decode 位置。各组从同一份
带固定前缀的旋转权重出发。每组的量化配置同时应用于 prefill 和 decode，
固定前缀本身沿用 FP16 KV。

| 消融 | PPL |
|---|---:|
| 旋转后 FP16，经实验 adapter | 19.58 |
| 仅 W4 | 20.88 |
| 仅 KV4 | 19.96 |
| W4A16KV4 | 21.79 |
| 仅静态 A4 | 1,997.13 |
| 仅 QKV 使用静态 A4 | 19.86 |
| 仅 FC1 使用静态 A4 | 21.32 |
| 仅 attention 输出投影使用静态 A4 | 20.07 |
| 仅 FC2 使用静态 A4 | 2,484.69 |

第一层 FC2 的校准输入经过 Hadamard 后，逐 token 的 absmax 中位数为
0.2576，最大值为 6.9453。原静态步长为 0.1852，典型 token 的最大
分量也只有约 1.4 个量化步长。FC2 相对 MSE 校准把该层步长降到
0.0258。它保持一个离线 scale，以每个 token 的未量化投影能量归一化
QDQ 带来的投影误差，并在 Pile 上选择步长。

另测了移除 K 常量偏置、把 V 常量偏置折叠进输出投影。该变换沿用
静态 A4 时，在同一 496 位置的 W4A4KV4 PPL 为 2,294.52，原静态
配方为 1,705.00。FC2 静态 A4 仍是主要瓶颈。

### 完整复测

同一批 1,984 个位置，原始 FP16 的逐 token NLL 与初次实验逐位一致。
下表每组内三条在线路径共用 W4 码、prefill、KV4 和其他投影。只在
decode 的 QKV 和 FC1 改变量化顺序或实现。

| W4A4KV4 配方 | 校准配方直接推理 | 常规顺序在线 A4 | 前置 fake | 前置融合 |
|---|---:|---:|---:|---:|
| 原全静态配方 | 4,068.17 | 4,114.21 | 4,013.48 | 4,099.50 |
| 静态 FC2，按 token 相对投影误差校准 | 9,347.85 | 9,248.61 | 9,140.31 | 8,948.75 |
| 仅 FC2 用动态 A4，其余仍静态 | 29.87 | 28.83 | 29.00 | 28.42 |
| 全部激活与 KV 动态量化 | — | 27.93 | 27.47 | 28.12 |
| FC2 随机符号 Hadamard，全静态校准 | **19.63** | **19.77** | **19.71** | **19.89** |

随机符号方案使用固定的对角符号矩阵 `D`。在 FC2 的 Hadamard
之前，把同一组符号施加到 ReLU 输出与 FC2 权重的输入列。两个操作数
使用相同的正交变换，浮点内积数学上保持不变。保留离线静态 A4 和
KV4 的正常计算顺序时，PPL 比原始 FP16 的 18.11 高 8.41%。

另取同一组 Pile 校准输入，用原始 OPT 的 FP16 ReLU 输出对比两种
Hadamard。对逐 token 的 `absmax / RMS` 先按层取中位数，再对 32
层求平均，由 10.33 降到 3.71。第一层的中位数由 7.33 降到 3.64。

| 随机符号方案的同历史对照 | logits RMSE | Top‑1 一致率 |
|---|---:|---:|
| 全静态对原始 FP16 | 0.7616 | 78.33% |
| 前置 fake 对常规顺序 | 0.5347 | 84.17% |
| 融合对原始 FP16 | 0.7900 | 77.42% |
| 融合对前置 fake | 0.5349 | 84.98% |

随机符号方案中，前置 fake 的 PPL 比常规在线顺序低 0.30%，融合比
fake 高 0.95%。64 次首步同输入投影的 residual sum、整数 dot、
激活码的和与平方和逐位一致，FP16 投影 RMSE 为 0.00003242。
旋转前后的 FP16 在 512 个位置的 top‑1 一致率为 100%，logits
RMSE 为 0.00640。KV4 仍以 QDQ 模拟，融合 kernel 使用原有
LayerNorm W4A4 CUDA 路径。

## 复现

使用已有的 `nonl` 环境、PrefixQuant 源码
`60b74237cf2cf20e3354569d998ab708ff598ce3` 和本地 Pile Arrow 缓存。
本次使用 `PYTHONPATH=/tmp/nonlinear-opt-pq-deps` 提供 PrefixQuant 依赖。
该目录从原 Llama 实验的依赖目录链接所需包，保留 `nonl` 自带的
Transformers 和 Tokenizers。以下命令中 `protocol` 指向原 OPT
实验 JSON 或此实验的原始结果 JSON，`corpus` 指向相同的纯文本语料，
`output` 指向新的 JSON 文件。

```bash
export PYTHONPATH=/tmp/nonlinear-opt-pq-deps
export CUDA_VISIBLE_DEVICES=0 HF_HUB_OFFLINE=1
export CUDA_HOME=/home/mashaobo/local_envs/cuda-12.4
export CC=/home/mashaobo/local_envs/gcc-11/bin/gcc
export CXX=/home/mashaobo/local_envs/gcc-11/bin/g++
export TORCH_CUDA_ARCH_LIST=8.6 MAX_JOBS=2 OMP_NUM_THREADS=4
conda run -n nonl --no-capture-output python -m \
  benchmark.fused_layernorm_linear.opt_prefixquant_experiment.evaluate \
  --model /home/mashaobo/models/opt-2.7b \
  --dataset-cache ~/.cache/huggingface/datasets \
  --protocol "$protocol" --corpus-text "$corpus" --output "$output"
```

在同一命令上添加以下选项复现后续实验，每组使用独立的输出文件。

| 实验 | 选项 |
|---|---|
| 496 位置的精度消融 | `--groups 4 --diagnostic-only` |
| K/V 偏置折叠及动态校准对照 | `--groups 4 --diagnostic-only --diagnostic-dynamic --center-kv-bias` |
| 动态激活与 KV | `--dynamic-context --block-tokens 0` |
| 仅 FC2 改用动态 A4 | `--dynamic-fc2` |
| 静态 FC2 相对 MSE | `--fc2-relative-mse` |
| FC2 随机符号 Hadamard | `--randomize-fc2-hadamard` |

## 校准模型的端到端生成

使用 FC2 随机符号方案重新校准并导出 OPT‑2.7B。RTX 3090 单卡，
vLLM 0.26.0+cu129，CUDA Graph 和 prefix caching 关闭。每条请求使用
128 个输入 token 加一个固定前缀 token，生成 32 个 token。每种路径
预热一次，交错测量五轮。

两路使用同一份 W4 权重码、静态 A4 prefill、输出投影与 FC2 的静态
A4、FP16 固定前缀及静态逐 head KV4。KV4 通过 QDQ 模拟，vLLM 的
paged cache 实际存储 FP16。decode 的 QKV 和 FC1 分别使用
vLLM Humming 的 LayerNorm 后动态量化，以及 LayerNorm 前动态量化的
CUDA 融合实现。FC2 旋转和 KV4 模拟的耗时均计入两路。

| BS | vLLM decode p50（ms/步） | 融合 decode p50（ms/步） | Decode 加速 | vLLM 请求 p50（ms） | 融合请求 p50（ms） | 请求加速 |
|---:|---:|---:|---:|---:|---:|---:|
| 1 | 45.58 | 32.03 | 1.423× | 1463.72 | 1044.10 | 1.402× |
| 2 | 45.58 | 32.16 | 1.417× | 1468.99 | 1045.75 | 1.405× |
| 3 | 45.72 | 32.26 | 1.417× | 1474.66 | 1050.61 | 1.404× |
| 4 | 45.85 | 32.69 | 1.403× | 1474.75 | 1056.50 | 1.396× |

BS=4 的批次聚合 decode 吞吐为 86.86 → 120.61 token/s，按 31 个
缓存解码步骤的总输出数除以总用时计算。所有配对样本首 token 一致。
每轮均验证实际融合层调用次数以及 32-token 的完整输出长度。

另外用实际导出的 checkpoint 在 vLLM 中运行全静态 prefill，通过
prompt logprobs 对同一批 1,984 个位置评分，PPL 为 19.55。此前显式
QDQ 路径以逐步 decode 评得 19.63。该精度检查在基准计时结束后单独运行。

```bash
conda run -n nonl --no-capture-output python -m \
  benchmark.fused_layernorm_linear.opt_prefixquant_experiment.export \
  --model /home/mashaobo/models/opt-2.7b --dataset-cache ~/.cache/huggingface/datasets \
  --output "$checkpoint"

export VLLM_ENABLE_V1_MULTIPROCESSING=0 VLLM_USE_FLASHINFER_SAMPLER=0
conda run -n nonlinear-vllm-026 --no-capture-output python -m \
  benchmark.fused_layernorm_linear.opt_prefixquant_experiment.bench \
  --model "$checkpoint" --corpus-text "$corpus" --output "$output"
```
