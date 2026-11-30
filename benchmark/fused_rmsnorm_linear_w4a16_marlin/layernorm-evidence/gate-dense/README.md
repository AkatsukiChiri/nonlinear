# Gate-Up 满列稳定 LayerNorm 试验

RTX 3090、合成 AWQ W4、K=4096、N=28672、无 Linear bias。
两条路径使用相同输入和两遍 FP32 归约。候选仅用于稳定归约，把原来
预留的 BS+1 个统计槽用于真实输出列，省掉不再使用的均值修正缓冲区。
单层基线为 PyTorch LayerNorm + vLLM AWQ-Marlin。记录 100 次 eager
CUDA-event 延迟、30 次 Kineto kernel 测量，以及每 graph 32 次调用的
replay 延迟。用相同随机种子分别运行保留列和满列，每次只交替测基线及一个候选。
满列版全量回归为 187 项通过、5 项既有溢出预期失败。

N128 与 N256 各扫 BS 1–4、split-K 1/2/4。满列版的 eager 中位数
分别增加 **1.73 µs** 和 **0.93 µs**，Graph 中位数分别增加 **1.90 µs**
和 **2.84 µs**。N256/K2 是 Gate-Up 既有调度的重点配置。

| BS | 保留列 → 满列 eager | 保留列 → 满列 Graph |
|---:|---:|---:|
| 1 | 105.94 → 106.99 µs | 90.99 → 93.15 µs |
| 2 | 106.96 → 108.19 µs | 92.37 → 94.79 µs |
| 3 | 108.02 → 108.96 µs | 93.58 → 96.37 µs |
| 4 | 108.26 → 109.98 µs | 94.93 → 98.47 µs |

在 BS4 N256/K2 的 Nsight Compute Graph 节点 replay 中，满列让 CTA
从 230 减到 224，DRAM 读 **62.41 → 61.72 MB**、写 **2.80 → 1.40 MB**，
节点时长 **96.06 → 96.00 µs**，active warps 指标 **42.55% → 40.75%**。
实际 W4 数据流量减少，但多个采样口径均没有显示可保留的净收益。已撤回满列候选。
[保留列](reserved.csv) · [满列](full.csv) · [Graph 节点计数器](graph-node.csv)

[候选补丁](full-width-trial.patch)适用于试验前源码。先应用补丁，再用
`bench_layernorm --projection gate-up --stripes 128 256 --batches 1 2 3 4
--splits 1 2 4 --pair stable --samples 100 --profile-samples 30 --graph-repeats 32`，
指定新 CSV。满列增加 `--stable-only`。[Graph profiling 入口](profile_dense_graph.py)
同样依赖候选补丁。

## N256/K2 的 metadata 预取

恢复保留列布局后，只打开稳定路径的 scale/zero 预取。同口径复测中，
BS1 eager **105.94 → 110.59 µs**，BS2/3 分别快 **2.86 / 2.66 µs**，
BS4 快 **0.29 µs**。BS2–4 的 Graph 时间则分别增加 **1.04、1.10、
1.98 µs**。没有发现与目标一致的稳定收益，已撤回候选。
[原始 CSV](metadata-prefetch.csv) · [候选补丁](metadata-prefetch-trial.patch)
