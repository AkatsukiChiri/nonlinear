# 静态激活量化与 RMSNorm 顺序实验

本目录包含 W8A8 Quark + QuaRot 和 W4A4 PrefixQuant‑O2 的配对 runner。
先调用上游的常规校准和评测，再在**同一份量化模型**上交换 decoder
各层 RMSNorm 与其 Q/K/V、Gate/Up 激活量化的顺序。运行时使用 fake quant。

## 实验口径

- 上游阶段负责折叠 gamma、旋转、量化权重、校准原激活量化点和评测。
- 交换阶段复用这些权重和其他量化点，重新观察 RMSNorm 前的激活。
  首遍关闭目标量化点以取得初值，后续至少一遍固定上一遍的 scale，
  在交换后的模型上重新收集范围。校准结束后冻结 scale。
- 交换路径先计算整数码 `q`，再用 FP32 反量化得到 `x_hat = scale * q`。
  RMSNorm 在 `x_hat` 上计算均方值并保留模型原始的 `epsilon`，归一化
  后转回模型 dtype。多个投影共用同一份归一化激活，投影前直接使用该结果。
- 两边使用相同上游 PPL 评测函数。JSON 记录原始和交换后的 PPL、ΔPPL、
  ΔNLL、上游源码版本，以及每个交换点的原始 scale、重校准 scale 和
  RMSNorm 的原始 epsilon。若一组投影的原始 scale 不同，组内共享 scale 也会影响
  对照结果。
- 当前交换路径使用对称 min/max 重新标定。PrefixQuant 的原版可做
  block-wise MSE 搜索和微调，当前交换路径仅重算激活 scale。该对照衡量
  固定权重下交换顺序并采用 min/max 校准的效果。

两套上游配方的依赖版本不同。W8A8 使用专用环境
`nonlinear-quark-w8a8`，Quark 源码位于 `third_party/Quark`。

## W8A8

从项目根目录运行。两次评测使用 Quark 的 WikiText‑2 PPL 实现。
官方 Llama‑3‑8B 参考值为 FP16 6.1391、W8A8 6.6984。FP16 入口
仍会经过上游的数据准备步骤，下面为该步骤指定一条 WikiText‑2 训练样本。
当前 checkout 的 Llama 通用 rotation 配置默认只开 R1。配对 runner
默认显式开启 QuaRot 的 R1–R4，并在 JSON 中记录配置。
为适配单张 RTX 3090，runner 分块调用上游 FP64 权重旋转，在 CPU
折叠大型 lm_head 的 gamma，并复用相同的 R4 导出缓冲区。

```bash
export CUDA_HOME=/home/mashaobo/local_envs/cuda-12.4
export CC=/home/mashaobo/local_envs/gcc-11/bin/gcc
export CXX=/home/mashaobo/local_envs/gcc-11/bin/g++
export TORCH_CUDA_ARCH_LIST=8.6
export TORCH_EXTENSIONS_DIR=/tmp/nonlinear-quark-w8a8-extensions
export MAX_JOBS=3

CUDA_VISIBLE_DEVICES=0 QUARK_DISABLE_COMPILE=1 \
conda run -n nonlinear-quark-w8a8 --no-capture-output \
  python -m benchmark.norm_quantization.run quark --fp16-only \
  --checkout third_party/Quark --output /tmp/llama3-quark-fp16.json \
  --public-wikitext2-ppl 6.13908052444458 -- \
  --model_dir /home/mashaobo/models/llama3-8b --dataset wikitext --num_calib_data 1 \
  --no_trust_remote_code --output_dir /tmp/quark-fp16-norm-order

CUDA_VISIBLE_DEVICES=0 QUARK_DISABLE_COMPILE=1 \
conda run -n nonlinear-quark-w8a8 --no-capture-output \
  python -m benchmark.norm_quantization.run quark \
  --checkout third_party/Quark --output /tmp/llama3-w8a8-norm-order.json \
  --public-wikitext2-ppl 6.6984167098999 -- \
  --model_dir /home/mashaobo/models/llama3-8b --data_type float16 \
  --quant_scheme int8 --quant_algo rotation \
  --no_trust_remote_code --output_dir /tmp/quark-w8a8-norm-order
```

[Quark 官方配方](https://quark.docs.amd.com/latest/pytorch/tutorial_rotation.html#quarot-application-in-amd-quark)

### Llama‑3‑8B 实测

单张 RTX 3090，Quark 0.13、Transformers 4.57.6、PyTorch 2.6.0+cu124。
上游默认的 512 个 Pile 校准批次用于两条路径。交换路径重校准两遍，
仅移动 32 层的 Q/K/V 和 Gate/Up 前的 64 个 RMSNorm 量化点。评测使用
完整 WikiText‑2 test，Quark 以 2048 token 为一段，共计算 141 段。

| 路径 | WikiText‑2 PPL |
|---|---:|
| Quark 公布的 W8A8 | 6.6984 |
| 本地 W8A8 `Norm → Quant` | 6.6857 |
| 本地 W8A8 `Quant → Dequant → RMSNorm`，原始 epsilon | 106.0264 |
| 上一轮整数域参考，使用 `epsilon / scale**2` | 106.1264 |

本地原版与公开值相差 −0.0127 PPL。显式 QDQ 相对本地原版增加
99.3407 PPL、2.7637 nats/token。两次运行的原版 PPL 一致，交换路径
重校准所得的 64 个激活 scale 也完全一致。显式 QDQ 比上一轮整数域
参考低 0.1000 PPL。
本次结果表明，在这份 checkpoint 和静态 min/max 校准配置下，交换顺序造成
明显的模型精度损失。整模型 PPL 对照无法定位损失主要来自哪些层或误差项。

### 动态 per-token 对照

给 W8A8 配对命令加 `--dynamic-per-token`，并省略
`--public-wikitext2-ppl`。两个分支都在相同的 64 个位置使用动态
对称量化，每个 token 根据 hidden 维上的 absmax 计算 scale。
全零 token 使用 scale 1。其余量化点继续使用上游 Pile 校准后的静态
scale。两条路径共享旋转和量化权重。动态量化点在评测时求 scale，
所以 JSON 中相应 `scale` 为 `null`，没有交换路径的离线重校准遍数。

原路径从模型正常输出的 RMSNorm 激活求 scale。交换路径从 RMSNorm
输入求 scale，以 FP32 反量化并使用原始 epsilon 完成归一化，再转回
模型 dtype。模型 dtype 的舍入发生在两条路径的不同位置。

在上述相同的 Llama‑3‑8B、环境和完整 WikiText‑2 协议下，动态
`Norm → Quant` 的 PPL 为 6.680728，动态
`Quant → Dequant → RMSNorm` 为 6.678785。交换产生的 ΔPPL
为 −0.001943，ΔNLL 为 −0.000291 nats/token。此前静态 per-tensor
在同样位置交换产生的 ΔPPL 为 +99.340729。

## W4A4

准备 PrefixQuant 官方 PyTorch fake-quant 环境和对应源码 checkout。以下
用于官方 README 中 Llama‑3‑8B 无微调配方的 PPL 对照，并保留该配方的
KV4 和固定前缀。使用与原报告相同的模型、校准数据、样本、上下文及微调
配置以后，再用 `--public-wikitext2-ppl` 录入相应的公开对照。
论文表 5 的无微调结果为 7.93 PPL。

```bash
conda run -n nonl --no-capture-output python -m benchmark.norm_quantization.run prefixquant \
  --checkout /path/to/PrefixQuant --output /tmp/llama3-w4a4-norm-order.json -- \
  --model_path /path/to/llama3-8b --model_name Llama-3-8b \
  --cache_dir /tmp/prefixquant-cache --output_dir /tmp/prefixquant-norm-order \
  --wbits 4 --input_bits 4 --input_mode static --input_sym \
  --v_bits 4 --k_bits 4 --kv_group_size 128 --kv_mode static \
  --mse_init --pre_rotate --down_online_had --qk_online_had \
  --set_prefixed_tokens --eval_ppl
```

[PrefixQuant 官方配方](https://github.com/ChenMnZ/PrefixQuant#quantization) ·
[论文表 5](https://arxiv.org/pdf/2410.05265)
