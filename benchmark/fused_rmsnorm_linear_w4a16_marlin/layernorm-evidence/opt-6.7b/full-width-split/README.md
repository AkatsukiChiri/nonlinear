# OPT-6.7B 满 N256 的 LayerNorm 融合

测试 RTX 3090、FP16、合成 group-128 AWQ W4、Linear bias，
K4096、QKV N12288、FC1 N16384、BS=1–4、seq=1。基线是
PyTorch LayerNorm 加 vLLM 0.8.5 AWQ-Marlin，关闭 CUDA Graph
的 eager p50 用于验收。Graph replay 用于消融。

## 统计量放在哪里

令逐行锚点为 `c=x[0]`，用 `z=(x-c)/2` 进入 FP16 Tensor Core。
模型加载时预计算 `gamma @ W` 和 `beta @ W + bias`。最后一个 CTA
按 `((z*gamma) @ W − mean(z) * (gamma @ W)) /
sqrt(var(z) + eps/4) + beta @ W + bias` 修正每个输出。

首先让每个 stripe 最后结束的 CTA 重读输入并计算整行双矩。
该候选分别保留原有的列布局和使用全部 256 个权重列。QKV
BS=1 节省约 0.77–1.02 µs eager，但随 batch 增大，重读和
归约的成本抵消了主循环收益。FC1 BS=3–4 的两个候选都慢。
[数据](epilogue-stats.csv) · [保留列候选](reserved.patch) ·
[满列候选](dense.patch)

随后在加载每个 K64 激活 tile 时用同一份输入累加 FP32 和、平方和。
每个 K 分片每行写两个 FP32 值，和投影 partial 由同一个完成计数器
发布。最后一个 CTA 读取当前 stripe 的 16 份统计量和投影 partial。
这一路径保留单次 kernel launch，N256 全部用于真实权重。值域与舍入
仍受 FP16 MMA 操作数限制，已有稳定统计入口适用于需要两遍中心化
方差的输入。

| BS | QKV eager 节省（µs） | FC1 eager 节省（µs） |
|---:|---:|---:|
| 1 | 1.09–2.05 | 1.02–1.25 |
| 2 | 1.06–2.05 | 3.07 |
| 3 | 1.02–1.18 | 1.02–1.23 |
| 4 | 0.24–1.02 | 1.02–2.05 |

这一表为同进程配对，单个进程的各 trial 都另测 Graph。之后关闭
Graph、独立启动三次进程进行配对，FC1 仍节省约 1.02–2.16 µs，
QKV 节省约 0.13–2.05 µs。各组先校验随机输入、非对齐视图和常量
行输出，再采集延迟。

[第一次配对](slice-stats.csv) · [纯 eager 1](pure-eager-1.csv) ·
[2](pure-eager-2.csv) · [3](pure-eager-3.csv) ·
[原型补丁](dense-slice-stats.patch) · [对照脚本](compare_last_cta.py)

将统计 workspace 从 `[stripe, split, batch, 2]` 换成
`[stripe, batch, split, 2]` 时，FC1 的 Graph 变化在
−0.15 至 +0.07 µs 内，eager 持平或回退，保留前者。
[统计布局配对](stat-layout.csv) · [候选补丁](stat-layout.patch)

## 通过项目入口启用

构造 `FusedLayerNormLinearW4A16Marlin` 时传入
`full_width=True, stripe_n=256, split_k=16`。然后使用
`layer.prepare_decode()` 或直接调用 `layer(x)`。两个入口都检查
满列打包和 FP32 workspace 容量。该模式支持 OPT-6.7B 的 QKV
与 FC1 形状及 BS=1–4。普通构造器继续默认稳定统计。

```bash
CUDA_VISIBLE_DEVICES=0 conda run -n nonl --no-capture-output python -m \
  benchmark.fused_rmsnorm_linear_w4a16_marlin.bench_layernorm \
  --model opt-6.7b --stripes 256 --splits 16 --batches 1 2 3 4 \
  --prepared --pair split_vector --samples 250 --csv /tmp/opt-full-width.csv
```

## 三轮独立进程的项目入口复测

在 RTX 3090 上关闭 CUDA Graph，每条路径每次采 250 个样本。
使用同轮 vLLM 的 eager p50 计算加速比。

| BS | QKV p50（µs） | QKV 同轮加速 | FC1 p50（µs） | FC1 同轮加速 |
|---:|---:|---:|---:|---:|
| 1 | 48.94–49.15 | 1.860–1.875× | 61.82–62.24 | 1.903–1.914× |
| 2 | 51.81–52.29 | 2.123–2.138× | 61.97–63.31 | 1.957–2.005× |
| 3 | 52.58–52.80 | 2.096–2.118× | 62.61–63.33 | 1.935–1.958× |
| 4 | 53.65–54.02 | 2.064–2.076× | 62.86–65.15 | 1.875–1.908× |

QKV BS=2–4 三轮均超过 2×，FC1 BS=2 有一轮超过 2×。完整 GPU
回归为 247 项通过、5 项预期失败，其中新增两项测试验证不同 K
分片、投影最后一列、大均值小方差、非对齐输入，以及两个入口
的输出一致和锁复位。

[第 1 轮](full-width-1.csv) · [第 2 轮](full-width-2.csv) ·
[第 3 轮](full-width-3.csv) · [回归日志](full-width-tests.log) ·
[主线源码校验值](sources.txt)
