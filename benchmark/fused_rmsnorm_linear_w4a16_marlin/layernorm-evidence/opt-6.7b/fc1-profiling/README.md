# OPT-6.7B FC1 的设备端分析

RTX 3090，FP16 激活，合成 AWQ W4 权重，权重形状 K4096 × N16384。
下面的 profile 固定 BS=4、seq=1、CTA N256、split-K=16，启用
Linear bias。基线为 PyTorch LayerNorm 加 vLLM 0.8.5 AWQ-Marlin。

| Nsight Systems 时间中位数 | GPU 时间（µs） |
|---|---:|
| vLLM LayerNorm | 8.048 |
| vLLM Marlin | 51.840 |
| vLLM 独立 bias add | 3.872 |
| 融合单 kernel | 58.849 |

每种路径采集 24 次。融合相对 Marlin 单 kernel 多用约 7.01 µs，
抵消了 LayerNorm 和 bias add 节省的一部分 GPU 时间。
Nsight Compute 各取一次 Marlin 和一次融合 kernel，报告的 DRAM
吞吐分别约为 660.45 和 580.59 GB/s，约占各自峰值的 72.53% 和
63.75%。Compute throughput 分别为 31.92% 和 46.58%，mem pipes
busy 分别为 16.69% 和 42.73%。两份 profile 独立采集，验收延迟
取 profiler 关闭、CUDA Graph 关闭时的同轮 eager p50。

[Nsight Systems kernel 汇总](fc1-nsys-kernels.csv) ·
[Nsight Compute 指标](fc1-ncu-details.csv) ·
[采集脚本](profile_fc1.py)

追加的 Nsight Compute 调度采样中，Marlin 使用 82 个 CTA、每个
线程 154 个寄存器、每 SM 8 个活跃 warp。成对写入后的融合使用
1056 个 CTA、每个线程 64 个寄存器、每 SM 29.23 个活跃 warp。
融合的 achieved occupancy 为 60.89%，Marlin 为 16.66%。
结合前一次的吞吐采样，提高 occupancy 本身无法解释或解决差距。
[调度与占用率指标](fc1-ncu-warp.csv)

## 同输入、同权重配对试验

- N256 的 K128 流水复用相邻 K64 块的量化参数，但扩大了共享内存
  staging。split-K=8 时 eager 慢 3.07–6.53 µs，split-K=16 时慢
  7.17–11.26 µs。保留 K64。 [K8](wide-k8.csv) · [K16](wide-k16.csv)
- 对齐的临时缓冲区将相邻两个 FP32 partial 合为一次 `float2`
  写入。N256/split-K=16 的候选在配对测量中缩短 0.25–0.54 µs
  Graph 时间与 0–1.02 µs eager 时间。主线补充了四字节对齐视图
  的标量回退。 [K8](vector-store-k8.csv) · [K16](vector-store-k16.csv) ·
  [保留补丁](vector-store-alignment.patch)

更新前，同轮纯 eager 复测中 N256/split-K=16 的 QKV 为
1.987–2.007×，FC1 为 1.822–1.893×。 [QKV](control-qkv.csv) ·
[FC1](control-fc1.csv)

## 成对写入版本的三轮纯 eager 复测

每个投影独立启动三个进程，N256、split-K=16、FP16、关闭 CUDA
Graph，每条路径 250 次测量。全量 CUDA 回归 245 项通过、5 项
预期失败，包含未对齐的 contiguous workspace。

| BS | QKV p50（µs） | QKV 同轮加速 | FC1 p50（µs） | FC1 同轮加速 |
|---:|---:|---:|---:|---:|
| 1 | 51.20 | 1.780–1.849× | 60.42–61.44 | 1.712–1.732× |
| 2 | 55.01–55.81 | 2.024–2.097× | 64.96–65.70 | 1.890–1.943× |
| 3 | 55.47–55.78 | 2.022–2.093× | 66.08–67.36 | 1.857–1.909× |
| 4 | 56.13–56.51 | 2.008–2.029× | 66.53–69.10 | 1.837–1.864× |

QKV BS=1 的融合 p50 三轮都是 51.20 µs，低于更新前复测的
54.27 µs。该组的基线也从 107.84 µs 降到 91.14–94.69 µs，
因此加速比更低。跨进程延迟无法单独归因于 partial 写入，写入优化
的收益以同进程消融为准。

- QKV。[1](vector-store-qkv-1.csv) · [2](vector-store-qkv-2.csv) ·
  [3](vector-store-qkv-3.csv)
- FC1。[1](vector-store-fc1-1.csv) · [2](vector-store-fc1-2.csv) ·
  [3](vector-store-fc1-3.csv)
- [回归日志](vector-store-tests.log) · [源码校验值](sources.txt)

四级预取候选在 split-K=16 时把一整个 K 分片的四个 K64 权重
块各自发成一组异步复制，再按消费顺序等待。输出对照通过，三轮
配对中 eager 慢 21.50–24.58 µs，Graph 慢 21.56–25.60 µs。
主线保留两级 staging。 [配对数据](four-stage-k16.csv) ·
[候选补丁](four-stage-trial.patch)

从仓库根目录运行以下命令可重新采集。要复现第一组 profile，使用
成对写入补丁之前的 CUDA 源码。

```bash
evidence=benchmark/fused_rmsnorm_linear_w4a16_marlin/layernorm-evidence/opt-6.7b/fc1-profiling
export PYTHONPATH=. CUDA_VISIBLE_DEVICES=0
nsys profile --trace=cuda,nvtx --sample=none --cpuctxsw=none \
  --capture-range=cudaProfilerApi --capture-range-end=stop -o /tmp/opt-ln-fc1 \
  conda run -n nonl --no-capture-output python "$evidence/profile_fc1.py"
nsys stats --report cuda_gpu_kern_sum --format csv /tmp/opt-ln-fc1.nsys-rep
ncu --target-processes all --profile-from-start off \
  --kernel-name 'regex:.*(w4a16_marlin_sentinel_direct_kernel|Marlin).*' \
  --launch-count 2 --section SpeedOfLight --section MemoryWorkloadAnalysis \
  --export /tmp/opt-ln-fc1 conda run -n nonl --no-capture-output \
  python "$evidence/profile_fc1.py"
ncu --import /tmp/opt-ln-fc1.ncu-rep --page details --csv
```
