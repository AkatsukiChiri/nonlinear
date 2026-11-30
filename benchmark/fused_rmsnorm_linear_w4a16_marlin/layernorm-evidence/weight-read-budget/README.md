# Gate-Up 的显存读取预算

RTX 3090，K4096、N256，合成 group-128 AWQ W4 与 FP16 激活，
无 Linear bias。Llama 3.1 Gate-Up 输出宽度 28672、split-K=2，
Llama 2 Gate-Up 输出宽度 22016、split-K=4。

两个只读探针遍历融合路径实际使用的已打包权重。它们使用相同的
CTA 数和 16 字节读取，一种将连续 K64/stripe 记录交给同一个 CTA，
另一种沿融合 kernel 的 stripe/split 寻址。两种均消耗每个字节
并按 warp 写入 XOR 校验值。计时前，与 PyTorch 对原始权重计算
的 XOR 校验值比较。同时比对融合与 PyTorch LayerNorm +
vLLM AWQ-Marlin 的输出。

每组单层交替测量四条路径的 120 个 eager 样本。Graph 单独测
100 个 replay，每次包含 32 次串行调用。三轮在独立进程运行。
下表范围跨 BS=1–4 和三轮，2× 预算为**同轮同 BS 的基线 eager
p50 除以二**。各行仅比较同一测量方法。

| 测量 | Llama 3.1 Gate-Up（µs） | Llama 2 Gate-Up（µs） |
|---|---:|---:|
| 2× 对应的 eager 上限 | 67.01–69.12 | 57.86–58.88 |
| 融合 eager | 91.09–98.13 | 80.77–82.94 |
| 融合 Graph | 84.91–90.05 | 74.19–77.34 |
| 只读权重，连续，eager | 77.84–80.90 | 62.93–64.51 |
| 只读权重，连续，Graph | 68.45–69.82 | 54.08–54.82 |
| 只读权重，stripe/split，eager | 78.85–81.70 | 63.49–64.51 |
| 只读权重，stripe/split，Graph | 68.54–69.78 | 53.38–54.46 |

两种只读实现的 eager 已高于本次 2× 上限。Llama 3.1 在
Graph 中的只读时间也与该上限重叠；Llama 2 剩约 3–6 µs。
这个实验是当前硬件和缓存条件下的实测带宽参照。探针包含
XOR、少量写回和提交开销，因此它的延迟并非理论下界。
完整融合和只读的差值也包含不同程度的带宽重叠与调度。

[N256 三轮，第 1 轮](read-budget-1.csv) · [第 2 轮](read-budget-2.csv) ·
[第 3 轮](read-budget-3.csv)

Nsight Compute 独立采集 Llama 3.1 BS=1 的两个只读 Graph 节点。
输入物理包为 59.24 MB。两种遍历的 DRAM 读为 59.25 和 58.95 MB，
报告带宽为采集时峰值的 92.83% 和 94.29%。两个节点时长分别为
72.86、68.83 µs。它们受 replay 的独立采集条件影响，与上表的
批量 Graph p50 分开解读。
[原始计数器](ncu-weight-read.csv)

```bash
CUDA_VISIBLE_DEVICES=0 PYTHONPATH=. conda run -n nonl --no-capture-output python \
  benchmark/fused_rmsnorm_linear_w4a16_marlin/layernorm-evidence/weight-read-budget/bench_read_weights.py \
  --csv /tmp/ln-weight-read-new.csv
```

采集两个只读 Graph 节点时，为同一脚本添加 `--profile`，
并使用 `ncu --target-processes all --profile-from-start off
--graph-profiling node --cache-control none --clock-control none
--kernel-name regex:read_packed_weights --launch-count 2`。

## N256/K2 稳定 LayerNorm 的满列成对布局

在隔离副本组合两种变动。AWQ 权重的两个 16 位记录按 lane 成对
装入 32 位字；稳定 FP32 统计路径不依赖补列，所以恢复每个 CTA 的
全部 256 个真实输出列。Llama 3.1 的 packed 物理宽度缩至 28672，
旧保留列物理宽度随 BS 为 28928、29184 或 29440。没有重编码 AWQ
数值，候选只提供稳定统计。两套扩展复用同一输入和原始权重。
BS=1–4 的输出通过对照。

相对当前保留列主线，候选在同进程、三轮测试中的 eager p50
缩短 **0.11–2.99 µs**，Graph p50 缩短 **1.12–2.40 µs**。
两项改动同时存在，不能只归因于省掉预留列。
[原始对照](dense-vs-main.csv) · [候选代码](full-width-paired.patch) ·
[配对脚本](compare_dense.py)

与同样使用成对布局、但保留统计列的扩展直接配对时，满列的
Graph 变化为 −1.02 至 +0.14 µs，eager 变化为 −2.05 至 +0.13 µs。
BS 4 的三轮 eager 都快至少 1.02 µs，BS 1 的三轮在测量精度内相同。
满列候选还需要额外布局格式，当前保存在隔离副本。
[仅改变是否保留列的对照](dense-vs-reserved.csv)

## Llama 2 QKV 的带宽参照

同一 harness 以 N256/K16、Tensor Core 统计测 K4096/N12288。
三轮独立进程，BS=1–4。使用四路径交替，2× 的 eager 预算为
46.59–47.62 µs。只读 Graph p50 为 31.04–31.30 µs，
只读 eager p50 为 41.98–43.90 µs。完整融合的 Graph 为
38.96–44.78 µs，eager 为 48.72–51.20 µs。相比 Gate-Up，
QKV 的实测带宽参照和 2× 预算之间还有可用空间。

以相同命令添加 `--projection qkv` 并更换 CSV 文件名。
[第 1 轮](read-qkv-1.csv) · [第 2 轮](read-qkv-2.csv) · [第 3 轮](read-qkv-3.csv)

对 Llama 2 QKV 的 N256/K8 和 K16 试验相同的 32 位成对权重
布局。两者的 BS=1–4 都通过同进程输出对照。在 K8 上，Graph
均快 0.40–2.26 µs，eager 快 0–2.05 µs，只有一组 BS1
慢约 0.05 µs。K16 的 Graph 变化为 −0.99 至 +0.32 µs，
eager 变化为 −1.02 至 +1.02 µs。没有确认超过目前最佳调度
的稳定收益，候选保存在隔离副本。
[成对 K8](qkv-paired-k8.csv) · [成对 K16](qkv-paired-k16.csv) ·
[对照脚本](compare_paired_qkv.py) · [候选代码](qkv-paired-b.patch)

## QKV CTA warp 数

Llama 2 K4096/N12288，保持 tile、split-K、W4 布局及 Tensor Core
统计量不变，将每 CTA 的线程数从 256 减至 128。每 warp 负责的
N16 panel 数加倍。相同输入、权重和 workspace 在同进程比对后，
每个 BS 交替测三轮 eager 和 Graph。

| 配置 | BS | eager p50 变化（µs） | Graph p50 变化（µs） |
|---|---:|---:|---:|
| N128/K4 | 1–3 | −1.06 ～ −1.01 | −1.25 ～ −0.90 |
| N128/K4 | 4 | 0 ～ +0.18 | +0.26 ～ +0.32 |
| N128/K8 | 1–4 | 0 ～ +4.00 | +0.10 ～ +2.21 |
| N256/K8 | 1–4 | +2.05 ～ +6.03 | +0.64 ～ +2.66 |
| N256/K16 | 1–4 | +1.54 ～ +4.10 | +2.12 ～ +3.68 |

[N128/K4](cta128-qkv-n128-k4.csv) · [N128/K8](cta128-qkv-n128-k8.csv) ·
[N256/K8](cta128-qkv-n256-k8.csv) · [N256/K16](cta128-qkv-n256-k16.csv) ·
[候选代码](qkv-four-warp.patch)

N128/K4 的两 warp 候选仅启用于 BS 1–2，以覆盖每行的统计归并，
但 Graph p50 增加 4.06–5.28 µs，eager 增加 4.10–6.02 µs。
四 warp 只在 N128/K4 的 BS=1–3 启用。sm_86 下，该配置静态共享
内存仍为每 CTA 10,436 B。寄存器从每线程 48 增至 72，对应每 CTA
共分配的逻辑寄存器数从 12,288 降到 9,216。
[两 warp 数据](cta64-qkv-n128-k4.csv) · [两 warp 补丁](qkv-two-warp.patch) ·
[保留派发补丁](qkv-four-warp-retained.patch)
