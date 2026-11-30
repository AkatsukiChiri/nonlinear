# LayerNorm QKV 16 分片归并

RTX 3090，使用 K=4096、N=6144 的 QKV 尺寸和合成 AWQ W4，无
Linear bias。基线是 PyTorch LayerNorm + vLLM AWQ-Marlin。候选只为
Tensor Core 统计量、N64、split-K=16 分派专用 kernel。调用方仍显式选
`split_k=16`，其他调度继续使用原有分派。

- 第一版固定 K 和分片数，每行用一个 warp 在两个 half-warp 中分别并行
  归并和、平方和，并展开每个输出的 16 项累加。
- 保留版把投影部分和并为两条独立 FP32 累加链。最后一个 K tile 完成后，
  各线程直接写互不重叠的全局 partial，复用发布 partial 时的 CTA barrier
  等待最后的 MMA 读操作结束。中间 tile 的同步与 L2 权重策略沿用旧版。

测试新增了 BS 1 与 BS 4 下的大均值、小方差输入，检查普通输出列和混合
MMA 尾部真实输出列，并用连续两次调用验证锁复位。全量 GPU 回归
**164 项通过、5 项既有溢出预期失败**。
两个新用例均通过 Compute Sanitizer racecheck，报告 0 错误、0 警告。

| BS | 融合 Graph，旧版 → 保留版 | 融合 eager，旧版 → 保留版 | GPU kernel，旧版 → 保留版 |
|---:|---:|---:|---:|
| 1 | 26.05 → 25.22 µs | 48.13 → 46.08 µs | 22.80 → 22.20 µs |
| 2 | 25.53 → 25.13 µs | 49.26 → 47.70 µs | 23.58 → 23.41 µs |
| 3 | 26.78 → 26.25 µs | 49.89 → 47.97 µs | 24.49 → 24.49 µs |
| 4 | 28.29 → 27.71 µs | 51.87 → 50.21 µs | 25.81 → 26.28 µs |

各版本按同样的随机种子和测量方法顺序采集。Eager 为 CUDA-event p50，
Graph 为 32 次调用的串行 replay p50 除以 32。GPU kernel 时间是独立
Kineto 测量的均值。BS 4 的 GPU kernel 均值略微退化，Graph 和 eager 的
p50 下降，因此保留该版本并另做无 Graph 的独立复测。
[旧版](control.csv) · [仅 warp 归并](warp-stats.csv) · [保留版](dual-accumulator.csv)

## 无 Graph 三轮独立复测

| BS | 融合 eager 范围 | 同轮基线加速范围 |
|---:|---:|---:|
| 1 | 46.08 µs | 1.62–1.71× |
| 2 | 50.06–50.59 µs | 1.80–1.86× |
| 3 | 51.01–51.47 µs | 1.77–1.83× |
| 4 | 52.77–53.41 µs | 1.72–1.77× |

这组性能未达到稳定 2×。上面的前后对照与独立复测采用不同进程，
保留各自的配对基线和实际延迟。
[第 1 轮](eager-1.csv) · [第 2 轮](eager-2.csv) · [第 3 轮](eager-3.csv)

## 复现

```bash
CUDA_VISIBLE_DEVICES=0 conda run -n nonl --no-capture-output python -m \
  benchmark.fused_rmsnorm_linear_w4a16_marlin.bench_layernorm \
  --projection qkv --stripes 64 --batches 1 2 3 4 --splits 16 \
  --pair tensor_core --samples 120 --profile-samples 40 --graph-repeats 32 \
  --csv /tmp/layernorm-qkv-k16-new.csv
```

独立 eager 复测省略 `--graph-repeats`。可在隔离的源码副本中应用
[回到旧 kernel 的补丁](control-kernel.patch)做对照。
