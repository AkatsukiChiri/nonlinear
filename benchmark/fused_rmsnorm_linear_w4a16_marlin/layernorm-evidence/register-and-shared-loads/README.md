# LayerNorm 主循环的量化参数和共享内存读取试验

RTX 3090，单层 decode，合成 group-128 AWQ W4，FP16 激活，无
Linear bias。候选与当前扩展在同一进程配对，验证数值后交替采 160
次 eager，再测 100 组各 32 次调用的 CUDA Graph。BS=1–4 各三轮。

## Gate-Up 复用相邻两个 K64 的量化参数

在每组 K128 开始时读一次 scale 和 zero，放在寄存器中供相邻
两轮 K64 用。权重布局、流水和归约保持相同。N256 的两个模型
均通过输出对照。相对原版的变化如下，正值表示更慢。

| 配置 | eager p50 Δ（µs） | Graph p50 Δ（µs） |
|---|---:|---:|
| Llama 3.1 N256/K2 | +0.67 ～ +1.89 | +1.09 ～ +1.51 |
| Llama 2 N256/K4 | 0 ～ +1.02 | +0.35 ～ +0.67 |

保留原量化参数读取。
[Llama 3.1](meta-llama31.csv) · [Llama 2](meta-llama2.csv) · [候选补丁](meta-reuse.patch)

## Gate-Up 每个 lane 一次读取 32 位 W4

离线把同一 lane 原来分开的两条 16 位权重记录放到一个 32 位字。
在 shared 中用一次读取后分别做 byte permute 与 Marlin 反量化。
该布局下，原版可跳过的部分尾列随其他有效权重一起搬运。
AWQ 码、scale/zero 与计算结果保持一致。

| 配置 | 同进程 eager p50 Δ（µs） | 同进程 Graph p50 Δ（µs） |
|---|---:|---:|
| Llama 3.1 N256/K2 | −1.98 ～ −0.82 | −1.85 ～ −1.15 |
| Llama 2 N256/K4 | −0.96 ～ +1.02 | −0.61 ～ −0.13 |

候选只在隔离副本中运行。两组的 BS=1–4 都通过已打包权重的配对数值
对照，Llama 3.1 正式基准还核对了稳定和 Tensor Core 两种统计相对
分离基线的输出。若合入需保证旧 checkpoint 的原权重布局和新运行时
布局之间可转换，避免在形状相同的情况下静默读错列。
[Llama 3.1 同进程](paired-llama31.csv) · [Llama 2 同进程](paired-llama2.csv) ·
[配对脚本](compare_paired.py) · [候选补丁](paired-b.patch)

Llama 3.1 N256/K2 候选三轮纯 eager，基线为 PyTorch LayerNorm
+ vLLM AWQ-Marlin。每个 BS 采 120 次，另采 40 次 Kineto。

| BS | 候选 p50（µs） | 纯 eager 配对加速 |
|---:|---:|---:|
| 1 | 95.23–95.39 | 1.345–1.355× |
| 2 | 98.74–99.10 | 1.462–1.471× |
| 3 | 99.26–100.06 | 1.465–1.472× |
| 4 | 95.62–97.52 | 1.483–1.511× |

[第 1 轮](paired-eager-1.csv) · [第 2 轮](paired-eager-2.csv) · [第 3 轮](paired-eager-3.csv)

## Llama 2 QKV 固定 K 循环次数与展开

在已特化的 QKV 内核中按 split-K 在编译期确定循环次数。
N128/K4 两轮一组展开，N256/K16 展开四轮。用相同 packed
权重验证输出后，N128/K4 的 Graph p50 增加 4.85–5.42 µs，
N256/K16 增加 1.54–2.05 µs，eager 同样变慢。保留原循环。

[N128/K4](qkv-n128-k4.csv) · [N256/K16](qkv-n256-k16.csv) ·
[候选补丁](qkv-loop-unroll.patch) · [QKV 配对脚本](../weight-cache/compare_qkv.py)

## Nsight Compute 共享内存读计数

Llama 3.1 N256/K2、BS=4 的单个 Graph 节点，两个进程分别
加载原版与候选扩展，缓存和时钟沿用运行时默认设置。

| 指标 | 原版 | 成对读取 |
|---|---:|---:|
| GPU 节点时间（µs） | 94.976 | 93.664 |
| DRAM 读（MB） | 62.435 | 63.347 |
| 共享内存 load wavefront | 1,945,012 | 1,474,010 |
| 共享内存 load bank conflicts | 471,040 | 471,040 |
| SM 子分区执行指令总数 | 19,212,784 | 17,990,104 |
| 寄存器 / 线程 | 66 | 66 |

共享内存读 wavefront 少约 24%，总指令少约 6.4%。由于尾列
同有效数据一起搬运，DRAM 读多约 0.91 MB。当前收益主要体现
为减少读指令及其 wavefront，bank conflict 计数相同。
[原版 NCU](ncu-control.csv) · [候选 NCU](ncu-paired.csv) ·
[Graph 节点脚本](../tile-and-activation/profile_gate_tile.py)

在成对布局中把每个 stripe 的最后一个 N16 块恢复为原排布，使
原有尾列跳跃继续可用。四个 BS 的输出对照通过。相对原版，
三轮配对的 eager p50 增加 1.02–3.07 µs，Graph p50 增加
1.04–2.18 µs。当前实现的尾块分支抵消了原成对布局的收益。
[保留原尾块的数据](gate-tail.csv) · [对照脚本](compare_paired_tail.py) ·
[候选补丁](paired-tail.patch)
