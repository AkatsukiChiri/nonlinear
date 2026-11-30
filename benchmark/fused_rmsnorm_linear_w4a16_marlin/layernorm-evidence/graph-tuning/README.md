# LayerNorm CUDA Graph 调优

RTX 3090，使用 Llama 3.1 尺寸与合成 AWQ W4 权重，关闭 Linear bias。
配对基线为独立 PyTorch LayerNorm + vLLM AWQ-Marlin。每组先测 eager，再测
包含 32 次串行调用的 Graph replay，最后单独用 Kineto 采集 GPU kernel
时间。表中 Graph 为每次 replay 的 CUDA-event p50 除以 32。它用于找出
GPU 侧的最佳调度，2× 目标按关闭 Graph 的 eager 同轮配对验收。

## QKV 调度

N64 下 split-K=16 在 BS 1–4 的 Graph 扫描均为最快。BS=2 的 eager
测量中，4 分片与 16 分片相差约 0.13 µs。N32 的 BS=1、4 分片
eager 为 48.21 µs，与 N64、16 分片的 48.35 µs 接近，但 Graph 较慢
（27.18 对 24.78 µs）。BS 2–4 下，N32 的最佳结果也慢于 N64。

| QKV N64/K16 | 基线 → 融合 Graph | 基线 → 融合 eager | eager 加速 |
|---|---:|---:|---:|
| BS 1 | 30.75 → 24.78 µs | 91.39 → 48.35 µs | 1.89× |
| BS 2 | 30.82 → 25.66 µs | 91.71 → 49.04 µs | 1.87× |
| BS 3 | 30.93 → 27.03 µs | 91.62 → 49.23 µs | 1.86× |
| BS 4 | 30.76 → 28.32 µs | 91.78 → 50.86 µs | 1.80× |

[N64 扫描](qkv.csv) · [N32 扫描](qkv-n32.csv)

## Gate-Up

多 warp 协同计算 FP32 两遍统计量虽然分摊了行读取，但增加了 CTA barrier。
BS=4、N128/K1 的 Graph 时间 99.13 → 106.82 µs，eager 107.79 →
117.52 µs。这个改动已撤回。[原归约](gate-control.csv) · [多 warp 候选](gate-candidate.csv)

Nsight Compute 在原归约的 Graph 节点上采集指标。BS4、N128/K1 的
融合 kernel 读 **62.52 MB**，独立 Marlin 为 **61.61 MB**。融合 kernel
的 barrier 等待/发射比为 **2.13**，Marlin 为 **0.59**，长延迟
scoreboard 等待/发射比分别为 **1.33** 和 **0.64**。节点 replay
的绝对时长与批量 Graph event 时间分开解读。[计数器](gate-graph-ncu.csv)

## 复现基准

```bash
CUDA_VISIBLE_DEVICES=0 conda run -n nonl --no-capture-output python -m \
  benchmark.fused_rmsnorm_linear_w4a16_marlin.bench_layernorm \
  --projection qkv --stripes 64 --batches 1 2 3 4 --splits 4 8 16 \
  --pair tensor_core --samples 80 --profile-samples 30 --graph-repeats 32 \
  --csv /tmp/layernorm-graph-qkv-new.csv
```

使用 `--projection gate-up --stripes 128 --splits 1 4 8 --pair stable`
可评估宽投影稳定路径。将 `--graph-repeats` 设为 0 时只测 eager 和
单独的 Kineto kernel 时间。

Nsight Compute 复现命令如下。脚本捕获每条路径各一次调用，只采 Graph
replay 节点。报告中的三行筛选了 LayerNorm、Marlin 和融合核，排除了
捕获运行时的 fill 节点。

```bash
CUDA_VISIBLE_DEVICES=0 PYTHONPATH=. ncu --target-processes all \
  --profile-from-start off --graph-profiling node --cache-control none --clock-control none \
  --metrics gpu__time_duration.sum,dram__bytes_read.sum,dram__bytes_write.sum,dram__throughput.avg.pct_of_peak_sustained_elapsed,smsp__average_warps_issue_stalled_long_scoreboard_per_issue_active.ratio,smsp__average_warps_issue_stalled_barrier_per_issue_active.ratio \
  --export /tmp/layernorm-gate-graph-new conda run -n nonl --no-capture-output python \
  benchmark/fused_rmsnorm_linear_w4a16_marlin/layernorm-evidence/graph-tuning/profile_gate_graph.py
```

## 双缓冲复测与保留调度

按 Graph 节点计数尝试给 A 和 gamma 加双缓冲，每个 K64 tile
省一次 CTA barrier。初版在 barrier 前发起 W4 预取，可能覆盖其他 warp
尚在读取的前一块 B，大尺寸正确性检查失败。将预取移到 barrier 后修正了
该问题，随后完整 Gate-Up 扫描通过输出校验。修正后，稳定路径 BS 1–4
的单分片 Graph 时间全部退化（约 4.10–7.58 µs）；BS=4 eager 从
107.79 升到 115.20 µs。Tensor Core 在 8 分片的少量收益约 1 µs 或
更小，缺少可重复的整体收益。已恢复此前的 kernel。
[修正后的稳定双缓冲](fixed-buffer-stable.csv) ·
[修正后的 Tensor Core 双缓冲](fixed-buffer-tensor_core.csv) ·
[原 Tensor Core](gate-tc-control.csv)

Gate-Up N128 以本轮 eager 时间选型，BS=1 可用 Tensor Core 8 分片
（109.68 µs，1.34×），BS=2–4 用稳定单分片（105.74–107.79 µs，
1.36–1.38×）。Graph 显示 BS=1 稳定 4 分片的设备路径更短，eager
仍由同轮实测决定。相对无 bias 基线全面 2× 的目标仍未达到。
CUDA 回归为 162 通过，5 个既有溢出预期失败。

恢复后独立启动三个会话，关闭 CUDA Graph，每个 BS 采样 80 次。
N64/K16 的 eager 配对加速比如下。

| BS | 第 1 轮 | 第 2 轮 | 第 3 轮 |
|---:|---:|---:|---:|
| 1 | 1.63× | 1.57× | 1.57× |
| 2 | 1.76× | 1.78× | 1.77× |
| 3 | 1.72× | 1.76× | 1.74× |
| 4 | 1.67× | 1.69× | 1.70× |
