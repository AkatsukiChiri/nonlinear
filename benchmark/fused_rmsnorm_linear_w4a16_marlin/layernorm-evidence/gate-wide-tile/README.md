# LayerNorm Gate-Up 的 N256 tile

RTX 3090、K=4096、N=28672、合成 AWQ W4，无 Linear bias。每个配置
和 PyTorch LayerNorm + vLLM AWQ-Marlin 交替计时，并单独测量含 32 次调用
的 CUDA Graph。扫描 BS 1–4、split-K 1/2/4/8。

N256/512 线程把 N tile 加宽，每个 warp 仍计算 N16。N256/256 线程
让一个 warp 计算两组 N16 输出，复用 A fragment，各自保留 B metadata
与累加器。W4 加载和输出发布同样按两组列分工。两版均通过 GPU 回归，
各为 184 项通过和 5 项既有溢出预期失败。测试覆盖 N256 单分片与多分片
以及 beta、bias、大均值和非对齐激活。

BS=4 的 LayerNorm 统计槽使 N128 需要 234 个 stripe，N256 需要 115 个。
W4 物理列数由 29952 降到 29440，未重编码权重。减少约 1 MiB W4 数据
本身无法保证缩短延迟。N256/512 线程在稳定路径的所有 BS 均慢于 N128，
N256/256 线程则需要通过 split-K 补充并行度。稳定路径 BS4 的 N256
从单分片的 **139.17 µs** 降到 2 分片的 **108.40 µs**，对应 Graph 从
**128.48 降到 96.81 µs**。

- 512 线程扫描。[稳定](wide-stable.csv) · [Tensor Core](wide-tensor_core.csv)
- 256 线程扫描。[稳定](half-stable.csv) · [Tensor Core](half-tensor_core.csv)

## 复现

```bash
CUDA_VISIBLE_DEVICES=0 conda run -n nonl --no-capture-output python -m \
  benchmark.fused_rmsnorm_linear_w4a16_marlin.bench_layernorm \
  --projection gate-up --stripes 128 256 --batches 1 2 3 4 --splits 1 2 4 8 \
  --pair stable --samples 80 --profile-samples 30 --graph-repeats 32 \
  --csv /tmp/layernorm-wide-new.csv
```

独立 eager 复测省略 `--graph-repeats`，使用 100 次 eager 采样、
24 次 profiler 采样和 split-K 1/2。Graph 节点采集使用
[同输入形状的单调用 replay 脚本](profile_wide_graph.py)。

## 保留调度与独立 eager 复测

保留 256 线程的 N256 作为 LayerNorm 的可选 tile。基于下列三轮结果，
宽 Gate-Up 的稳定路径在 BS 1–2 可显式配置 `stripe_n=256, split_k=2`。
BS 3–4 时，N128/K1 与 N256/K2 接近。表格为三个独立进程关闭 Graph
后的配对测量范围，单位 µs。

| BS | N128/K1 | N256/K2 | N256/K2 相对分离基线 |
|---:|---:|---:|---:|
| 1 | 112.64–113.55 | 105.07–105.65 | 1.38–1.39× |
| 2 | 117.33–117.63 | 105.58–106.37 | 1.38–1.39× |
| 3 | 105.36–106.78 | 105.82–106.10 | 1.38–1.39× |
| 4 | 106.66–108.16 | 106.59–107.44 | 1.37–1.38× |

[第 1 轮](eager-1.csv) · [第 2 轮](eager-2.csv) · [第 3 轮](eager-3.csv)

BS=4 稳定路径的 Nsight Compute Graph 节点显示，N128/K1 → N256/K2
耗时 **98.08 → 93.50 µs**，寄存器 **73 → 65 / 线程**，DRAM 读
**62.52 → 62.43 MB**、写 **2.42 → 1.04 MB**。barrier 等待/发射比
**2.46 → 2.62**。这些是两个完整调度的差异，分别变更了 tile、分片
和 warp 输出映射。节点时长使用独立 kernel replay。目标 2× 的 eager
预算在当前配对基线下约 74 µs，仍低于 Graph replay 的时长。
[Graph 计数器](graph-node-counters.csv)

如需复测未保留的 512 线程版，可在隔离副本应用
[该候选补丁](512-thread-candidate.patch)，再运行相同命令。

保留版的四个 N256 affine 用例经过 Compute Sanitizer racecheck，
报告 0 错误、0 警告。QKV N64/K16 复测 Graph 为 25.31–27.62 µs，
与上一轮相差不到 0.1 µs；eager p50 高约 0.75–1.22 µs。样本来自
不同进程，尚无法将这项差异归因于源代码。[QKV 复测](qkv-check.csv)
