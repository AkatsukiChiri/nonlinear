# LayerNorm 的 W4 零点与统计量试验

RTX 3090，W4 group-128 AWQ，FP16 激活，无 Linear bias。两套
基准为 Llama 3.1 Gate-Up K4096/N28672、N256/K2、稳定统计，以及
QKV K4096/N6144、N64/K16、Tensor Core 统计。融合使用预绑定调用，
分离基线使用 PyTorch LayerNorm + vLLM AWQ-Marlin。每组各采样
120 次 eager 和串行 32 次调用的 Graph replay，另采 40 次 Kineto。

## 将 AWQ 零点合入反量化

Marlin 指令先构造 half2 里的 `1024+q` 与 `1024+16q`。
候选在原有 half2 减法与 FMA 中直接使用 `1024+zp` 和
`-(64+zp)`，得到 `q-zp`，再用原 scale。对 16 种 q 与 16 种 zp
的 256 个组合验证了位模式和整数结果。权重布局保持原样，两种统计
模式均通过基准的数值对照。候选只在 LayerNorm 路径启用，已根据
下列性能结果撤回。

| BS | Gate-Up 原版 → 合零点 Graph（µs） | QKV 原版 → 合零点 Graph（µs） |
|---:|---:|---:|
| 1 | 88.80 → 90.51 | 25.31 → 25.40 |
| 2 | 90.93 → 91.76 | 25.13 → 25.18 |
| 3 | 92.10 → 92.93 | 26.32 → 26.54 |
| 4 | 93.27 → 95.74 | 27.70 → 27.87 |

Gate-Up N256/K2、BS=4 单 Graph 节点的 Nsight Compute 计数如下。
该 replay 计时和上表批量 Graph event 来自独立采集。指令总数下降
3.45%，short scoreboard 比率上升。每次 replay 的 DRAM 流量
相近，指令数量下降未转化为延迟下降。

| 指标 | 原版 | 合零点 |
|---|---:|---:|
| GPU 节点时长（µs） | 93.792 | 95.968 |
| 寄存器 / 线程 | 65 | 64 |
| SM 子分区执行指令总数 | 19,256,024 | 18,590,864 |
| DRAM 读（MB） | 62.413 | 62.446 |
| DRAM 写（MB） | 2.522 | 2.519 |
| barrier 等待 / 发射 | 2.80 | 2.46 |
| short scoreboard 等待 / 发射 | 0.10 | 0.86 |

[原 Gate-Up](control-gate-up.csv) · [候选 Gate-Up](folded-gate-up.csv) ·
[原 QKV](control-qkv.csv) · [候选 QKV](folded-qkv.csv) ·
[原 NCU](ncu-control.csv) · [候选 NCU](ncu-folded.csv) ·
[候选补丁](fold-zero-point.patch)

在仓库根目录采集 Graph 节点，GPU 时钟与缓存保持采集时的状态。

```bash
CUDA_VISIBLE_DEVICES=0 PYTHONPATH=. ncu --target-processes all \
  --profile-from-start off --graph-profiling node --cache-control none \
  --clock-control none --kernel-name regex:w4a16_marlin_sentinel_direct_kernel \
  --launch-count 1 --csv --page raw --log-file /tmp/ln-gate-node-new.csv \
  --metrics launch__registers_per_thread,smsp__inst_executed.sum,gpu__time_duration.sum,dram__bytes_read.sum,dram__bytes_write.sum,smsp__average_warps_issue_stalled_barrier_per_issue_active.ratio,smsp__average_warps_issue_stalled_short_scoreboard_per_issue_active.ratio \
  conda run -n nonl --no-capture-output python \
  benchmark/fused_rmsnorm_linear_w4a16_marlin/layernorm-evidence/zero-point-and-statistics/profile_gate.py
```

## 稳定路径的向量单遍统计

对 16 字节对齐、K4096 的输入，每个 lane 每次读 8 个 FP16 值，
在 4 条累加链上同时计算平移后的一阶与二阶矩。只在
`variance > second_moment / 8` 时接受单遍结果；常量行、非对齐行
及相减可能丢精度的行沿用两遍 FP32 中心化。较早的 half2 单遍
试验没有稳定缩短 Graph 时间，保留 16 字节向量读取版。
[half2 扫描](one-pass-gate-up.csv) · [16 字节扫描](one-pass-vector-gate-up.csv) ·
[改动补丁](vector-statistics.patch)

用同一个进程加载原版和候选扩展，复用同一个输入、打包权重与 workspace。
每次试验交替测 160 次 eager，并另测 100 组 32 次串行调用的 Graph。
下表为三轮配对的延迟减少量，正值表示候选更快。

| BS | eager 减少（µs） | Graph 减少（µs） |
|---:|---:|---:|
| 1 | 0.096–0.880 | 0.688–0.752 |
| 2 | 1.024 | 0.978–1.024 |
| 3 | 1.024 | 1.264–1.344 |
| 4 | 1.024–1.824 | 1.440–1.516 |

单 Graph 节点的 Nsight Compute 数据从 93.792 降至 93.472 µs，
执行指令约 19.26M → 19.21M，DRAM 读约 62.4 MB，寄存器 65 → 66。
不同进程的两轮纯 eager 有较大波动，因此用同进程实验判断该改动的
边际收益。新增正确性用例覆盖普通随机行、常量行、离群锚点、非对齐
激活和两分片锁复位。
[同进程 CSV](statistics-paired.csv) · [对照脚本](compare_statistics.py) ·
[NCU](ncu-vector.csv) · [纯 eager 1](vector-eager-1.csv) · [纯 eager 2](vector-eager-2.csv)

## 准备阶段校验固定权重

预绑定 API 在构造调用器时校验固定权重和 scratch，解析 split-K，
并持有独立的 tensor 元数据视图。调用时校验新的输入，正常分配输出，
从当前 CUDA stream 发起同一个 kernel。在同进程、同一输入和 scratch
下对两种实现各采 200 个 eager 样本，重复三轮，QKV BS 1/3/4 的
p50 减少 0.86–1.02 µs，BS=2 在 0–0.03 µs 之间。Gate-Up 的差异
为 0.06–1.02 µs。两种入口对 2D、3D 及取负输入逐元素一致。
[原始探针](compare_dispatch.py) · [原始 CSV](static-dispatch.csv) ·
[用于探针的双入口补丁](static-dispatch.patch)

## 保留版的纯 eager 复测

以下测试关闭 CUDA Graph。RTX 3090，合成 AWQ W4、FP16 激活、
无 Linear bias。QKV 每个 BS 独立复跑三次，Gate-Up 为一轮。

| BS | Llama 3.1 QKV N64/K16 p50（µs） | QKV 加速 | Llama 3.1 Gate-Up N256/K2 p50（µs） | Gate-Up 加速 |
|---:|---:|---:|---:|---:|
| 1 | 34.82–36.94 | 2.059–2.301× | 97.07 | 1.329× |
| 2 | 38.34–40.83 | 2.278–2.572× | 100.43 | 1.439× |
| 3 | 39.44–41.81 | 2.216–2.520× | 94.99 | 1.526× |
| 4 | 41.14–43.52 | 2.153–2.435× | 94.00 | 1.525× |

每组按当轮各 BS 的独立基线计算。QKV 的第三轮 BS 1 在 2.059×，
每轮都高于 2×。Gate-Up 仍低于目标。

[QKV 1](final-qkv-1.csv) · [QKV 2](final-qkv-2.csv) ·
[QKV 3](final-qkv-3.csv) · [Gate-Up](final-gate-up-1.csv) ·
[保留的预绑定改动](prepared-dispatch.patch)

全量 GPU 回归 193 passed、5 xfailed。预绑定回归覆盖自动 split-K、
显式 1/2 分片、二维和三维输入、输入形状不匹配、非连续输入以及错误 dtype。
[测试日志](correctness.txt)

```bash
CUDA_VISIBLE_DEVICES=0 conda run -n nonl --no-capture-output python -m \
  benchmark.fused_rmsnorm_linear_w4a16_marlin.bench_layernorm \
  --projection qkv --stripes 64 --splits 16 --batches 1 2 3 4 \
  --pair tensor_core --samples 120 --profile-samples 40 \
  --prepared --csv /tmp/ln-vector-prepared-qkv.csv
```

Gate-Up 设置 `--projection gate-up --stripes 256 --splits 2 --pair stable`，
并使用不同的输出文件。

用 [此前扫描选出的 Llama 2 调度](../llama2-layout-scan/README.md)
复测当前版本。每个投影按 tile 分两次启动进程，以下均为纯 eager，
每个 BS 采样 120 次并使用本轮基线。

| BS | QKV tile / split-K | QKV p50（µs） | 加速 | Gate-Up tile / split-K | Gate-Up p50（µs） | 加速 |
|---:|---:|---:|---:|---:|---:|---:|
| 1 | 64 / 16 | 52.74 | 1.689× | 128 / 4 | 83.92 | 1.342× |
| 2 | 64 / 16 | 56.61 | 1.855× | 128 / 4 | 88.70 | 1.435× |
| 3 | 64 / 16 | 58.78 | 1.820× | 256 / 4 | 86.53 | 1.302× |
| 4 | 128 / 8 | 58.37 | 1.509× | 256 / 4 | 90.34 | 1.425× |

[QKV BS1–3](llama2-final-qkv-narrow.csv) · [QKV BS4](llama2-final-qkv-wide.csv) ·
[Gate-Up BS1–2](llama2-final-gate-up-narrow.csv) ·
[Gate-Up BS3–4](llama2-final-gate-up-wide.csv)
