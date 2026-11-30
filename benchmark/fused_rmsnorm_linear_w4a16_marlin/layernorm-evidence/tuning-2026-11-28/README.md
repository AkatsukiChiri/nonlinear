# LayerNorm 第二轮调优

RTX 3090、CUDA 12.4、PyTorch 2.6.0+cu124、vLLM 0.8.5。保持合成 W4
权重和 Llama 3.1 尺寸。基线为独立 PyTorch LayerNorm + vLLM AWQ-Marlin。
每个配置重置到同一随机种子，每次只交替计时基线与一种融合路径，没有
CUDA Graph。Eager 使用 72 次 CUDA-event 采样的 p50，GPU kernel 时间
另用 Kineto 采 24 次取均值。源代码和控制补丁见目录内清单。

## 改动和旧版对照

复用 RMSNorm 的 half2 激活加载、部分形状的 L2 evict-first 权重搬运和
宽层单分片的 scale/zero 预取。Tensor Core 路径在半锚点可精确表示时用
half2 FMA 形成平移输入，否则用 FP32 平移后转换。稳定路径把两遍归约向量化，
并和首块权重异步搬运重叠。非对齐地址仍有标量路径。没有更改 LayerNorm 的
稳定默认模式。122 项 GPU 测试通过，5 项先前记录的 FP16 溢出仍为预期失败。

同一 RTX 3090 顺序复测旧、新 kernel，前端和 benchmark 一致。各形状对
BS 1–4 和 split-K 1/4/8/16 共 16 组取中位数。结果是延迟减少量，单位 µs。

| 形状 | 统计模式 | Eager p50 减少 | GPU kernel 均值减少 |
|---|---|---:|---:|
| QKV N64 | Tensor Core | 6.76 | 3.46 |
| QKV N64 | 稳定 | 5.90 | 5.86 |
| Gate-Up N128 | Tensor Core | 7.78 | 3.76 |
| Gate-Up N128 | 稳定 | 4.60 | 5.35 |

两个会话的 Tensor Core 配对基线存在主机计时漂移，QKV 中位约 16.44 µs，
Gate-Up 约 12.36 µs。基线 GPU kernel 均值变化均在 0.06 µs 以内。
因此上表使用融合自身延迟的变化，跨会话加速比只作参考。原始记录为
[旧版 Tensor Core](control-tensor_core.csv)、[新版 Tensor Core](default-tensor_core.csv)、
[旧版稳定归约](control-stable.csv)和[新版稳定归约](default-stable.csv)。

## 无 Linear bias 的扫描结果

下表为各 BS 在已测配置里的最小 eager p50。Tensor Core 扫描 N64/128
和 split-K 1/2/4/8/16，稳定路径使用其常用 N，扫描 split-K 1/4/8/16。
基线和融合来自同一组配对。

| 形状 | BS | 统计模式 | N / split-K | 基线 → 融合 eager | 加速 |
|---|---:|---|---|---:|---:|
| QKV | 1 | Tensor Core | 64 / 16 | 91.12 → 50.22 µs | 1.81× |
| QKV | 2 | Tensor Core | 64 / 16 | 91.65 → 50.75 µs | 1.81× |
| QKV | 3 | Tensor Core | 64 / 16 | 91.06 → 51.58 µs | 1.77× |
| QKV | 4 | Tensor Core | 128 / 16 | 90.96 → 52.93 µs | 1.72× |
| Gate-Up | 1 | Tensor Core | 128 / 8 | 146.75 → 109.65 µs | 1.34× |
| Gate-Up | 2 | 稳定 | 128 / 1 | 147.07 → 108.26 µs | 1.36× |
| Gate-Up | 3 | 稳定 | 128 / 1 | 151.09 → 107.28 µs | 1.41× |
| Gate-Up | 4 | 稳定 | 128 / 1 | 148.32 → 108.64 µs | 1.37× |

当前自动分片策略保持原样，表中最优候选通过 `stripe_n` 和 `split_k`
显式配置。两个统计模式的可用范围见[上一阶段的数值报告](../README.md)。
计时只覆盖单层，不能换算成模型端到端加速。

带 Linear bias 时，QKV N64/split-K 16 的 BS 1–4 为 **2.18–2.31×**。
该基线另外启动一个 bias Add，融合把 bias 并入离线 C 项。无 bias
及 Gate-Up 的 2× 目标仍未达成。
[QKV 调度扫描](qkv.csv) · [Gate-Up 调度扫描](gate-up.csv) · [带 bias](with-bias-tensor_core.csv)

## Nsight Systems

独立 trace 交替运行 40 次，按 NVTX 调用与关联的 CUDA launch 统计中位数。
QKV 为 BS1 N64/K16，Gate-Up 为 BS4 N128/K1。下表是 trace 内的时间，
单位 µs，受采集扰动，不用于计算上表的 eager 加速比。

| 配置 | 基线 → 融合 launch API | 基线 → 融合 GPU kernel 总时间 | 基线 → 融合 kernel 间隔 |
|---|---:|---:|---:|
| QKV Tensor Core | 29.98 → 15.22 | 31.04 → 26.98 | 115.63 → 0 |
| Gate-Up 稳定 | 12.26 → 6.34 | 89.52 → 98.38 | 39.44 → 0 |

Gate-Up BS4 配对基线的 2× 预算约 74 µs，当前融合 GPU kernel 均值已需
85.05 µs。当前布局下继续压低提交开销单独不足以达到目标。
[时间线摘要](stages.csv)

## 复现扫描

在非并发的单 GPU 环境，从仓库根目录运行，按需设置 `CUDA_HOME`。

```bash
CUDA_VISIBLE_DEVICES=0 conda run -n nonl --no-capture-output python -m \
  benchmark.fused_rmsnorm_linear_w4a16_marlin.bench_layernorm \
  --projection qkv --stripes 64 128 --batches 1 2 3 4 --splits 1 2 4 8 16 \
  --pair tensor_core --samples 72 --profile-samples 24 --csv /tmp/ln-qkv-scan-new.csv
```

Gate-Up 改用 `--projection gate-up`，稳定路径改用 `--pair stable`。
去掉 `--projection` 和 `--stripes` 使用默认 N，带 bias 加
`--linear-bias`。旧版对照在单独的源码副本上应用
[control-kernel.patch](control-kernel.patch) 后使用同一命令。
