# Gate-Up N256/K2 三缓冲试验

RTX 3090，K=4096、N=28672，合成 AWQ W4，无 Linear bias。比较稳定
LayerNorm + Linear 原调度与候选。候选保留三块 W4 暂存和两块 A 暂存，
让下一次 W4 写入在 CTA barrier 前发起。第三块 W4 缓冲避免覆盖仍在
读取的前一个 tile。相邻 tile 的 CTA barrier 合并到下一次发布，
末尾复用现有的 split-K partial 发布。候选全量回归为 184 项通过、
5 项既有溢出预期失败。

| BS | eager p50 原版 → 三缓冲 | Graph 每调用原版 → 三缓冲 |
|---:|---:|---:|
| 1 | 114.69 → 109.04 µs | 88.86 → 89.60 µs |
| 2 | 106.51 → 108.35 µs | 90.85 → 92.42 µs |
| 3 | 106.11 → 108.64 µs | 91.98 → 93.05 µs |
| 4 | 108.38 → 111.18 µs | 93.58 → 95.78 µs |

每路径 100 次 eager 采样，Graph 每个 replay 含 32 次调用。四组 Graph
和独立 Kineto kernel 时间均退化，已恢复原先的两阶段搬运。
[对照 CSV](control.csv) · [三缓冲 CSV](candidate.csv) · [候选补丁](ring-trial.patch)

复测用 `bench_layernorm --projection gate-up --stripes 256 --batches 1 2 3 4
--splits 2 --pair stable --samples 100 --profile-samples 30 --graph-repeats 32`，
分别指定新 CSV。候选可在隔离副本应用补丁复测。

BS4 的 Nsight Compute Graph 节点 replay 中，共享内存从 **18.50 增至
28.74 KB/CTA**，寄存器从 **65 增至 80/线程**。虽然每个 K tile 少了一次
静态 barrier，barrier 等待/发射比却从 **2.78 升至 3.63**，节点时长
为 **96.86 → 97.12 µs**。这说明同步指令数量和实际等待时间需要分别测量。
[计数器](graph-node.csv) · [采集入口](profile_ring_graph.py)

## 两遍统计量的 16 字节载入

回到原搬运流水线后，仅将稳定归约的 half2 读取换为 16 字节读取，
限定 N256/K2 且输入按 16 字节对齐。未对齐时保留原逻辑。候选全量
GPU 回归同样为 184 项通过、5 项既有溢出预期失败。大尺寸 benchmark
也通过投影误差检查。

| BS | eager p50 原版 → 新载入 | Graph 每调用原版 → 新载入 |
|---:|---:|---:|
| 1 | 114.69 → 110.10 µs | 88.86 → 90.11 µs |
| 2 | 106.51 → 105.65 µs | 90.85 → 91.92 µs |
| 3 | 106.11 → 105.95 µs | 91.98 → 92.51 µs |
| 4 | 108.38 → 108.40 µs | 93.58 → 94.66 µs |

部分 eager 测量略低，四组 Graph 都慢了约 0.53–1.25 µs，BS4 的
独立 Kineto kernel 时间也从 88.13 增至 94.34 µs。已撤回试验。
[原始 CSV](vector.csv) · [候选补丁](vector-load-trial.patch)
