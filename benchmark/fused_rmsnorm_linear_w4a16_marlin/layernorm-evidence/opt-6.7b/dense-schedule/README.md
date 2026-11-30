# OPT-6.7B 满列 LayerNorm 的 CTA 调度

RTX 3090、FP16 激活、合成 AWQ W4、启用 Linear bias，K4096、
QKV N12288、FC1 N16384，BS=1–4、seq=1。同一进程按同一组原始
权重和激活交替测量候选、满 N256/K16 和 vLLM；vLLM 基线为
PyTorch LayerNorm 加 AWQ-Marlin。Graph replay 用于设备诊断。

## QKV 启用满 N128、4 分片

QKV 的 CTA 数量由 768 降到 384。FP32 projection partial 从每
行 16 份降到 4 份，仍有每行、每分片的两个 FP32 统计量。同一
进程的第一次对照中，满 N128/K4 节省 1.02–3.07 µs eager。
随后关闭 CUDA Graph，在 GPU 1 独立启动三次，每进程各做三组
交替采样。QKV 四种 BS 均比满 N256/K16 快，且每组都达到当轮
vLLM 基线的 2×，包含 BS=1 的一次 2.000×。

[首轮 QKV 与 FC1 对照](n128-k4.csv) · [纯 eager 1](n128-pure-1.csv) ·
[2](n128-pure-2.csv) · [3](n128-pure-3.csv)

构造 `FusedLayerNormLinearW4A16Marlin` 时指定
`full_width=True, stripe_n=128, split_k=4` 即可启用此 QKV
配置。FC1 的小 batch 继续使用满 N256/K16。

```bash
CUDA_VISIBLE_DEVICES=0 conda run -n nonl --no-capture-output python -m \
  benchmark.fused_rmsnorm_linear_w4a16_marlin.bench_layernorm \
  --model opt-6.7b --projection qkv --stripes 128 --splits 4 --batches 1 2 3 4 \
  --prepared --pair split_vector --samples 250 --csv /tmp/opt-qkv-n128-k4.csv
```

正式入口在 GPU 0 独立运行三次，关闭 CUDA Graph，每组采 250 次。
BS=1 的绝对时间比此前项目入口的 N256/K16 低，三轮速度比仍
低于 2×。此前四路径交替的 GPU 1 配对与这里的双路径验收分别报告。

| BS | N128/K4 eager p50（µs） | 同轮 vLLM 加速 |
|---:|---:|---:|
| 1 | 47.60–48.13 | 1.893–1.913× |
| 2 | 50.62–50.91 | 2.138–2.150× |
| 3 | 51.17–51.74 | 2.115–2.131× |
| 4 | 52.38–52.75 | 2.071–2.073× |

GPU 回归 249 项通过、5 项预期失败。两个新增测试覆盖 N128/K4
的 BS=1、4，分别经过 128、256 线程派发，并核对非对齐输入、
大均值小方差、准备入口、普通入口与锁复位。
[验收 1](n128-final-1.csv) · [2](n128-final-2.csv) · [3](n128-final-3.csv) ·
[回归日志](n128-tests.log) · [源码校验值](sources.txt)

## 其他调度与归并试验

- 满 N256 改用 4、8、12 分片时，第一次配对的 eager 都回退。
  12 分片按 AWQ group 划分为长度 256 或 384，输出通过数值
  对照。[K4](schedule-k4.csv) · [K8](schedule-k8.csv) · [K12](schedule-k12.csv)
- N256/K8 在 FC1 BS=3 的 Graph 对照中快约 3.3 µs。经 NVTX
  标记的 30 次 eager 采样显示，K16 与 K8 的 GPU kernel
  中位数分别为 53.97 与 54.75 µs，观测到的提交间隔相近。
  [原始区间](fc1-bs3-nsys.csv) · [提取脚本](summarize_nsys.py)
- N256/K8 采用两个 K64 合成一次 K128 staging 后，QKV 与 FC1
  部分 Graph 数据变快，eager 仍慢于日常使用的 N256/K16。
  [K128 试验](wide-k8.csv)
- 满列成对读取 FP32 partial 与 half2 写回基本持平。把所有
  partial 读取移到行统计屏障之前也没有稳定收益。
  [成对读写](paired-epilogue.csv) · [提前归并](prefetch-epilogue.csv)
- FC1 的 N128/K8 在第一组配对中改善 BS=3–4，追加三轮纯 eager
  试验中 BS=3 变慢、BS=4 持平或最多快约 0.83 µs。保留满 N256/K16。
  [初次扫描](n128-k8.csv) · [纯 eager 1](fc1-n128-pure-1.csv) ·
  [2](fc1-n128-pure-2.csv) · [3](fc1-n128-pure-3.csv)

[对照脚本](compare_last_cta.py)

## FC1 BS=4 的无跨 CTA 归并路径

满 N128、K128 staging、split-K=1 时，CTA 本地完成 FP32 统计
和投影归并。计算经过 shared memory，workspace 和锁的容量均为 0。
初次扫描中，BS=1–2 明显变慢，BS=4 三组 eager 节省 1.02–3.06 µs。
两张卡各用三个进程复测 BS=4，关闭 CUDA Graph，GPU 0 节省
0–3.97 µs，GPU 2 节省 0.21–2.27 µs。

正式入口独立复测时，FC1 BS=4 的 N128/K1 为 64.45–64.51 µs，
相对同轮 vLLM 为 1.620–1.635×。它在隔离对照中的小幅收益未
转化为正式入口的稳定优势，恢复到 FC1 全部 batch 使用满
N256/K16。单分片实现保留在试验补丁。

[首轮扫描](n128-direct.csv) · [GPU 0 轮次 1](fc1-direct-gpu0-1.csv) ·
[2](fc1-direct-gpu0-2.csv) · [3](fc1-direct-gpu0-3.csv) ·
[GPU 2 轮次 1](fc1-direct-pure-1.csv) · [2](fc1-direct-pure-2.csv) ·
[3](fc1-direct-pure-3.csv) · [正式入口 1](fc1-direct-final-1.csv) ·
[2](fc1-direct-final-2.csv) · [3](fc1-direct-final-3.csv) ·
[候选补丁](dense-direct.patch)

## 恢复版复测

工作树恢复 QKV 满 N128/K4、FC1 满 N256/K16。RTX 3090 上
关闭 CUDA Graph，各投影运行三个独立进程，以每轮 vLLM eager
p50 除以融合 eager p50。独立 LayerNorm 另测一次，每组 350 个样本。

| BS | QKV p50（µs） | QKV 加速 | FC1 p50（µs） | FC1 加速 | 独立 LayerNorm 加速 |
|---:|---:|---:|---:|---:|---:|
| 1 | 48.13 | 1.894–1.915× | 59.39 | 1.742–1.759× | 2.057× |
| 2 | 50.78–50.94 | 2.135–2.157× | 62.85–63.14 | 1.968–1.970× | 2.165× |
| 3 | 51.33–51.74 | 2.125–2.133× | 63.73–64.19 | 1.933–1.948× | 2.153× |
| 4 | 52.38–52.86 | 2.082–2.090× | 65.38–65.50 | 1.897–1.901× | 2.139× |

- QKV 原始数据。[1](restored-qkv-1.csv) · [2](restored-qkv-2.csv) · [3](restored-qkv-3.csv)
- FC1 原始数据。[1](restored-fc1-1.csv) · [2](restored-fc1-2.csv) · [3](restored-fc1-3.csv)
- [独立 LayerNorm](restored-standalone.csv) · [完整回归](restored-tests.log)
