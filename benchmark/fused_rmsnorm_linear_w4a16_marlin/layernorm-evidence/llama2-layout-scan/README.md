# Llama 2 7B 投影的 LayerNorm split-K 扫描

RTX 3090，K=4096，QKV N=12288，Gate-Up N=22016，合成 AWQ
W4 权重与 FP16 激活，无 Linear bias。两组均使用固定 BS 预绑定。
分离基线用 PyTorch LayerNorm + vLLM AWQ-Marlin。QKV 测 Tensor
Core 统计列，Gate-Up 测 FP32 两遍统计量。每个配置采 80 次 eager，
再测 32 调用的 Graph replay，以及独立采集的 24 次 Kineto 样本。
表格列出每个 BS 的最低 fused eager p50 及该配置的配对加速比。

| BS | QKV N / split-K | QKV eager（µs） | 加速 | Gate-Up N / split-K | Gate-Up eager（µs） | 加速 |
|---:|---:|---:|---:|---:|---:|---:|
| 1 | 64 / 16 | 55.12 | 1.873× | 128 / 4 | 83.84 | 1.494× |
| 2 | 64 / 16 | 56.08 | 1.848× | 128 / 4 | 86.50 | 1.442× |
| 3 | 64 / 16 | 56.96 | 1.830× | 256 / 4 | 87.12 | 1.438× |
| 4 | 128 / 8 | 59.10 | 1.768× | 256 / 4 | 88.59 | 1.413× |

按 Graph p50 选型，QKV BS=3 转为 N64/K8，Gate-Up BS=2 转为
N256/K4。四个 BS 的 Gate-Up 最低 Graph 时间为 78.23–82.06 µs，
这几组分离基线对应 71.70–72.58 µs。扫描来自一轮进程，支持后续
调优选点。固定形状和统计模式使用各自的选型。
[QKV 完整扫描](qkv.csv) · [Gate-Up 完整扫描](gate.csv)

```bash
CUDA_VISIBLE_DEVICES=0 conda run -n nonl --no-capture-output python -m \
  benchmark.fused_rmsnorm_linear_w4a16_marlin.bench_layernorm \
  --model llama2 --projection qkv --stripes 64 128 --batches 1 2 3 4 \
  --splits 4 8 16 --pair tensor_core --samples 80 --profile-samples 24 \
  --graph-repeats 32 --prepared --csv /tmp/ln-llama2-qkv-new.csv
```

Gate-Up 使用 `--projection gate-up --stripes 128 256 --splits 1 2 4
--pair stable`，并更换 CSV 文件名。

## N64/K16 的专用归并扩到 Llama 2 QKV

按 N64/K16 的相同配置对比，将已有的双 half-warp 统计归并、两路部分和
及固定 K 循环用于 N=12288。下面每一列各自对应独立基准进程。
BS=4 在初次扫描中另有 N128/K8 的更优 eager 选点。

| BS | 通用 → 专用 Graph（µs） | 通用 → 专用 eager（µs） | 专用纯 eager 两轮（µs） | 专用纯 eager 加速 |
|---:|---:|---:|---:|---:|
| 1 | 45.73 → 42.75 | 55.12 → 54.27 | 54.10–54.27 | 1.641–1.666× |
| 2 | 47.77 → 45.21 | 56.08 → 54.00 | 58.11–58.34 | 1.798–1.820× |
| 3 | 50.17 → 48.03 | 56.96 → 55.30 | 60.13–60.22 | 1.761–1.764× |
| 4 | 53.62 → 51.32 | 59.81 → 58.56 | 63.26–63.84 | 1.666–1.686× |

Graph 中专用归并缩短 2.14–2.97 µs。纯 eager 两轮只有专用版，
当前证据主要支持设备侧优化。BS=1 的基线在扫描与独立复测间的
差距约 13–14 µs，表中各加速比均按各轮配对基线计算。全量 GPU
回归 188 passed、5 xfailed，新增验证覆盖 N=12288，BS 1/4 的大均值
小方差输入、两次连续 MatMul 调用以及 workspace 锁复位。
[专用 Graph](specialized-graph.csv) · [纯 eager 第 1 轮](specialized-eager-1.csv) ·
[纯 eager 第 2 轮](specialized-eager-2.csv) · [回归](correctness.txt)

专用纯 eager 复跑使用 `--stripes 64 --splits 16 --samples 120
--profile-samples 40`，省略 `--graph-repeats`。

[归并派发补丁](qkv-warp-merge-12288.patch) · [环境与保留源码校验值](environment-and-sources.txt)
