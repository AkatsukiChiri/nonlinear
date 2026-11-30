# LayerNorm 的 split-K 与共享内存流水试验

RTX 3090，单层 decode、合成 AWQ W4、FP16 激活、无 Linear bias。
两套扩展在同一进程复用输入、权重和 workspace，验证输出后交替
测量 160 个 eager 样本，另测 100 组每组 32 次调用的 Graph。
每个 BS 有三轮配对结果。

## N256 Gate-Up 分开安排 A 和 B 的 K tile

稳定统计路径一次发布 K128 的激活，整组复用 scale 和 zero。
权重仍在两个 K64 的 stage 之间流水。第一半完成后发布第二半，
同时预取下一组的第一半。保持现有 W4 布局。编译结果的静态共享内存
从双 K128 权重候选的 36,932 B 降到 20,548 B。

以主线 N256 的 K64 内循环为对照，下表为候选减主线的延迟，负值更快。

| 模型及 split-K | BS | eager Δ（µs） | Graph Δ（µs） |
|---|---:|---:|---:|
| Llama 3.1 / 2 | 1 | +2.05 | +1.94 ～ +1.95 |
| | 2 | +1.12 ～ +2.05 | +1.70 ～ +1.76 |
| | 3 | 0.00 | +0.22 ～ +0.34 |
| | 4 | +1.02 ～ +1.18 | +1.41 ～ +1.45 |
| Llama 2 / 4 | 1 | −0.91 ～ −0.06 | +0.58 ～ +0.70 |
| | 2 | +1.02 ～ +1.15 | +1.15 ～ +1.54 |
| | 3 | −0.05 ～ +0.50 | +0.51 ～ +0.61 |
| | 4 | +0.02 ～ +1.02 | +1.68 ～ +2.24 |

两组候选的 BS 1–4 均通过数值对照。Llama 3.1 相比此前双 K128 权重
方案收回了大部分损失。对照主线，Llama 3.1 的 eager 未改善，Llama 2
只在 BS 1 略快且 Graph 较慢。试验留在隔离副本。
[Llama 3.1](gate-28672.csv) · [Llama 2](gate-22016.csv) ·
[候选补丁](k128-a-k64-b.patch) ·
[配对命令与脚本](../tile-and-activation/README.md)

## Llama 2 QKV 的较少分片归并

将原来 N128/N256 的 K8/K16 归并与 L2 权重策略用于 N64/K8，再
检验 N128 与 N256 的 K4。在固定 tile 和 split-K 下，候选对照
原通用归并。下列范围覆盖 BS 1–4 和三轮，负值表示候选快。

| CTA N / split-K | eager Δ（µs） | Graph Δ（µs） |
|---|---:|---:|
| N64/K8 | −6.96 ～ −2.05 | −5.50 ～ −4.06 |
| N128/K4 | −10.29 ～ −8.19 | −11.42 ～ −10.24 |
| N256/K4 | −1.02 ～ 0.00 | +1.82 ～ +2.40 |

保留 N64/K8 和 N128/K4。两者仍通过一行一 warp 的统计归并，
分别处理和、平方和。投影部分和分为两条累加链。N256/K4 的
Graph 退化，仍使用原版。
[N64/K8](qkv-n64-k8.csv) · [N128/K4](qkv-n128-k4.csv) ·
[N256/K4](qkv-n256-k4.csv) · [试验补丁](qkv-split-trial.patch) ·
[保留补丁](qkv-split-retained.patch)

在 `sm_86` cubin 中，N128/K4 专用 kernel 每线程占 48 个寄存器，
通用 kernel 占 64 个，静态共享内存均为 10,436 B。这个差异与固定
分片编译和缓存策略同时引入，不能单独归因于缓存提示。

### 三轮纯 eager 复测

RTX 3090，关闭 CUDA Graph。每轮独立启动并交替配置先后顺序，
基线是 PyTorch LayerNorm + vLLM AWQ-Marlin。每组采 120 次
CUDA event 以及另行采集的 40 个 Kineto 样本。

| BS | N64/K8 p50（µs） | 加速 | N128/K4 p50（µs） | 加速 |
|---:|---:|---:|---:|---:|
| 1 | 51.20–52.22 | 1.700–1.718× | 52.22 | 1.676–1.706× |
| 2 | 54.50–55.46 | 1.859–1.876× | 55.28–55.94 | 1.840–1.860× |
| 3 | 56.00–56.75 | 1.825–1.853× | 55.30–55.82 | 1.843–1.866× |
| 4 | 61.28–62.13 | 1.686–1.710× | 55.76–56.40 | 1.828–1.853× |

新调度补上较少分片时的性能损失。与 [现有 N128/K8、N256/K16](../weight-cache/README.md)
相比，本轮复测没有确认更高的最快档位。GPU 全量回归
207 项通过、5 项预期失败。新增用例覆盖 Llama 2 QKV 的
N64/K8 和 N128/K4、BS 1/4 的大均值小方差、连续调用与锁复位。
[回归日志](correctness.txt)

- N64/K8。[第 1 轮](main-qkv-n64-k8-eager-1.csv) · [第 2 轮](main-qkv-n64-k8-eager-2.csv) · [第 3 轮](main-qkv-n64-k8-eager-3.csv)
- N128/K4。[第 1 轮](main-qkv-n128-k4-eager-1.csv) · [第 2 轮](main-qkv-n128-k4-eager-2.csv) · [第 3 轮](main-qkv-n128-k4-eager-3.csv)

```bash
CUDA_VISIBLE_DEVICES=0 conda run -n nonl --no-capture-output python -m \
  benchmark.fused_rmsnorm_linear_w4a16_marlin.bench_layernorm \
  --model llama2 --projection qkv --stripes 128 --splits 4 --batches 1 2 3 4 \
  --pair tensor_core --prepared --samples 120 --profile-samples 40 \
  --csv /tmp/ln-llama2-qkv-n128-k4-eager.csv
```

N64/K8 使用 `--stripes 64 --splits 8` 并更换 CSV 文件名。

### K2 对照及缓存消融

在 N128/K4 保留专用归并，仅关闭 `evict-first`，Graph p50
上升 0.85–1.50 µs，纯 eager 的变化为 0–1.02 µs。
N128/K2 专用归并每组节省 0.14–2.05 µs eager，但候选
Graph 仍需 52.25–54.85 µs。N256/K2 的 eager 和 Graph
均比通用 K2 更慢，其中 Graph 慢 4.70–5.28 µs。
两组 K2 都未优于已保留的 K4/K8/K16 选点。
[缓存消融](qkv-n128-k4-no-eviction.csv) · [N128/K2](qkv-n128-k2.csv) ·
[N256/K2](qkv-n256-k2.csv) · [候选补丁](qkv-low-k-and-cache-ablation.patch)

同进程 QKV 对照复用 [配对脚本](../weight-cache/compare_qkv.py)。
