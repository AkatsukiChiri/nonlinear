# LayerNorm 权重缓存与 CTA 布局试验

RTX 3090，Llama 3.1 Gate-Up K4096/N28672，N256/K2、稳定
LayerNorm 统计，合成 AWQ W4 / FP16、无 Linear bias。原版和候选分别
从独立编译的扩展加载，同进程使用相同激活、gamma、scale、zero 和
scratch。每轮交替采 160 次 eager，另测 100 组每组 32 次调用的
CUDA Graph。表中为候选减原版的 p50，负值表示更快。

| BS | evict-first eager（µs） | evict-first Graph（µs） | K tile 聚拢 eager（µs） | K tile 聚拢 Graph（µs） |
|---:|---:|---:|---:|---:|
| 1 | +0.85 ～ +1.02 | −4.06 ～ −3.59 | +0.43 ～ +0.94 | +0.39 ～ +0.47 |
| 2 | −1.02 ～ +0.10 | −3.04 ～ −3.00 | +0.06 ～ +0.86 | +0.42 ～ +0.61 |
| 3 | −0.02 ～ +0.03 | −2.75 ～ −2.74 | +0.13 ～ +1.02 | +0.64 ～ +0.67 |
| 4 | −1.02 ～ 0.00 | −1.70 ～ −1.57 | +0.19 ～ +1.02 | +0.05 ～ +0.10 |

`evict-first` 复用主线已有的 L2 权重提示。另一候选将 8 个 K64 tile
按 stripe 相邻放置，权重在加载阶段转置，单个 tile 的内容保持相同。
两者均通过同一输入的数值比较。evict-first 主要改善了批量 Graph
replay，单层 eager 无稳定收益。两项均留在隔离副本。
[缓存策略](evict-paired.csv) · [缓存策略补丁](evict-first.patch) ·
[布局对照](grouped-paired.csv) · [布局脚本](compare_layout.py) ·
[布局补丁](grouped-weight.patch)

同一 BS=4 CUDA Graph 节点的 Nsight Compute 采集数据显示权重读取量
基本持平。该采集只有一个 Graph 节点，缓存状态与上面的 32 调用
连续 replay 有别。

| 指标 | 原版 | evict-first |
|---|---:|---:|
| GPU 节点时间（µs） | 93.024 | 93.504 |
| DRAM 读（MB） | 62.410 | 62.381 |
| DRAM 写（MB） | 2.499 | 0.849 |
| DRAM 峰值吞吐占比 | 76.60% | 74.22% |
| L2 sector 命中率 | 9.74% | 10.16% |
| long scoreboard 等待 / 发射 | 2.53 | 2.10 |
| barrier 等待 / 发射 | 2.67 | 2.43 |

[原版 NCU](ncu-control.csv) · [候选 NCU](ncu-evict.csv) ·
[Graph 节点脚本](../zero-point-and-statistics/profile_gate.py)

## Llama 2 QKV 的 tile 与 split-K

补扫 Llama 2 QKV K4096/N12288 的 N32/256、split-K 4/8/16。
在原版中，补扫的最低 eager p50 为 55.97–59.23 µs，未优于此前
N64/128 的选型。另在 N64/K16 比较 CTA 顺序，将相同 K 分片的 stripe
排到一起后，Graph 上升 0.29–0.77 µs，保留拆分优先的原顺序。
[补充扫描](llama2-qkv-extra.csv) · [CTA 顺序](qkv-stripe-major.csv) ·
[CTA 顺序补丁](qkv-stripe-major.patch)

合入的优化将 N64/K16 的专用归并推广到 Llama 2 QKV 的 N128/256、
split-K 8/16。每个 warp 并行归并一行的和与平方和，投影部分和拆到
两条累加链，最后一块 MMA 复用 partial 发布同步，继续使用已有的
W4 evict-first 搬运。每组在同进程使用同一组输入、权重和 workspace，
先比对输出，再各测三轮。下列区间覆盖 BS=1–4 及全部轮次。

| tile / split-K | eager p50 减少（µs） | Graph p50 减少（µs） |
|---:|---:|---:|
| N128/K8 | 4.00–7.04 | 5.60–7.55 |
| N128/K16 | 1.18–3.07 | 2.30–2.82 |
| N256/K8 | 1.02–3.94 | 3.14–5.69 |
| N256/K16 | 6.14–9.12 | 8.15–9.57 |

[N128/K8](qkv-n128-k8.csv) · [N128/K16](qkv-n128-k16.csv) ·
[N256/K8](qkv-n256-k8.csv) · [N256/K16](qkv-n256-k16.csv) ·
[对照脚本](compare_qkv.py) · [保留的归并补丁](qkv-reduction.patch)

## 保留版的 Llama 2 QKV 纯 eager 验证

RTX 3090，分离基线为 PyTorch LayerNorm + vLLM AWQ-Marlin，
关闭 CUDA Graph，每个配置各三轮独立进程。每轮采 120 个 eager
样本和 40 个 Kineto 样本。加速比用同轮同 BS 的配对基线计算。

| BS | N128/K8 p50（µs） | N128/K8 加速 | N256/K16 p50（µs） | N256/K16 加速 |
|---:|---:|---:|---:|---:|
| 1 | 51.20–51.68 | 1.684–1.720× | 51.04–51.20 | 1.707–1.759× |
| 2 | 54.78–55.12 | 1.855–1.893× | 54.24–54.88 | 1.919–1.927× |
| 3 | 54.85–55.12 | 1.870–1.892× | 55.01–55.76 | 1.886–1.912× |
| 4 | 55.57–56.10 | 1.849–1.884× | 55.89–56.50 | 1.872–1.902× |

N256/K16 在 BS 1–2 的 p50 较低，N128/K8 在 BS 3–4 的 p50 范围
略低。全量 GPU 回归 201 项通过，5 项预期失败。新增用例覆盖
N128/256、split-K 8/16、BS 1/4 的大均值小方差、连续调用和锁复位。

- N128/K8。[第 1 轮](eager-n128-k8-1.csv) · [第 2 轮](eager-n128-k8-2.csv) · [第 3 轮](eager-n128-k8-3.csv)
- N256/K16。[第 1 轮](eager-n256-k16-1.csv) · [第 2 轮](eager-n256-k16-2.csv) · [第 3 轮](eager-n256-k16-3.csv)
- [回归日志](correctness.txt) · [源码校验值](sources.txt)

```bash
CUDA_VISIBLE_DEVICES=0 conda run -n nonl --no-capture-output python -m \
  benchmark.fused_rmsnorm_linear_w4a16_marlin.bench_layernorm \
  --model llama2 --projection qkv --stripes 128 --splits 8 --batches 1 2 3 4 \
  --pair tensor_core --prepared --samples 120 --profile-samples 40 \
  --csv /tmp/ln-qkv-n128-k8-eager.csv
```

N256/K16 使用 `--stripes 256 --splits 16` 并替换 CSV 文件名。
