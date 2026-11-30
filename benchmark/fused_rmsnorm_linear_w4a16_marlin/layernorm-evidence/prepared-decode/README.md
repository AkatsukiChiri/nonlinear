# LayerNorm 固定 BS 的预绑定入口

目标是缩短无 CUDA Graph 时的 CPU 路径。RTX 3090 的 QKV、K=4096、
N=6144、N64/K16 实验中，在同一层、同一输入和 workspace 上，预绑定
扩展参数比常规 Python module 少约 8–11 µs eager p50，输出逐元素一致。
[参数绑定探针](measure_dispatch.py) · [原始结果](qkv-dispatch-probe.csv)

通过 `launch = layer.prepare_decode(statistics="tensor_core")` 在加载或
预热时创建可复用入口。推理时调用 `launch(x)`，输入仍需满足固定 BS、
原 K 维、连续 CUDA FP16，支持原先的二维和单 token 三维形状。该入口持有
原 buffer 引用，移动模型或替换 buffer 后重新创建。共享 scratch 的调用继续
按同一 stream 顺序提交。常规模块入口也可使用。该方法不改变 LayerNorm
统计量、规划的 split-K 或 GEMM kernel。

本轮还检查了 Gate-Up N256/K2 的 CTA 排列。将同一 K 分片的 stripe
排为相邻 CTA 后，Graph p50 在 BS 1–4 上增加 **0.16–0.92 µs**，eager
结果有快有慢，已恢复原排列。
[原排列](gate-split-first.csv) · [候选](gate-stripe-first.csv)

## 配对复测

RTX 3090，K=4096，合成 AWQ W4、FP16 输入，无 Linear bias。基线每次
调用独立 PyTorch LayerNorm 与 vLLM AWQ-Marlin。表中延迟是关闭 CUDA
Graph 时的 CUDA-event p50，范围来自三个独立进程；加速比使用每轮
本配置自己的基线。第三方基线也在每次启动时复测。

| QKV BS | 模块 eager（µs） | 预绑定 eager（µs） | 预绑定加速比 |
|---:|---:|---:|---:|
| 1 | 46.08–46.94 | 35.84–35.92 | 2.000–2.035× |
| 2 | 48.42–50.42 | 37.44–40.03 | 2.210–2.358× |
| 3 | 48.66–51.55 | 38.02–41.74 | 2.207–2.343× |
| 4 | 50.61–53.38 | 40.11–42.90 | 2.134–2.245× |

BS=1 第 2 轮处于阈值边缘；这些数据不足以证明 BS=1 稳定超过 2×。
首轮单独测量每次 32 调用的 Graph replay，模块与预绑定在 BS 2–4
每调用相差不到 0.04 µs，BS=1 的预绑定 Graph 慢约 1.14 µs。
预绑定的 eager 改善与缩短 host 调用路径一致。

- 第 1 轮。[模块](qkv-module-1.csv) · [预绑定](qkv-prepared-1.csv)
- 第 2 轮。[模块](qkv-module-2.csv) · [预绑定](qkv-prepared-2.csv)
- 第 3 轮。[模块](qkv-module-3.csv) · [预绑定](qkv-prepared-3.csv)

Gate-Up N256/K2 稳定路径单轮复测如下。基线与融合 Graph 为同一预绑定
进程中采集，单列时间已经除以每次 replay 的 32 次调用。

| Gate-Up BS | 模块 eager（µs） | 预绑定 eager（µs） | 预绑定加速比 | 基线 → 融合 Graph（µs） |
|---:|---:|---:|---:|---:|
| 1 | 109.57 | 99.33 | 1.309× | 88.64 → 89.41 |
| 2 | 106.06 | 95.52 | 1.498× | 89.70 → 91.39 |
| 3 | 105.78 | 95.41 | 1.522× | 90.58 → 92.16 |
| 4 | 107.74 | 96.80 | 1.496× | 90.51 → 93.78 |

该组基线给出的 2× eager 预算为 65.02–72.59 µs。预绑定减少了
约 10–11 µs eager 延迟，Graph 延迟仍有明显差距。
[模块](gate-module.csv) · [预绑定](gate-prepared.csv)

GPU 全量回归 186 passed、5 xfailed。新增用例要求同一固定 BS 的
模块和预绑定结果逐元素一致，并覆盖两种统计路径与 2D/3D 输入。
[回归日志](correctness.txt)

```bash
CUDA_VISIBLE_DEVICES=0 CUDA_HOME=/home/mashaobo/local_envs/cuda-12.4 \
  conda run -n nonl --no-capture-output python -m \
  benchmark.fused_rmsnorm_linear_w4a16_marlin.bench_layernorm \
  --projection qkv --stripes 64 --batches 1 2 3 4 --splits 16 \
  --pair tensor_core --samples 120 --profile-samples 40 --graph-repeats 32 \
  --prepared --csv /tmp/ln-qkv-prepared-new.csv
```

常规模块对照省略 `--prepared`。Gate-Up 用 `--projection gate-up
--stripes 256 --splits 2 --pair stable`。严格 eager 复测省略
`--graph-repeats`。

## Gate-Up 分片预暂存 A

N256/K2 的稳定路径原先在每个 K64 tile 写入归一化 A，再与其他
warp 同步。候选把该分片的 A 一次写入共享内存，让 K64 主循环少做
一次 A 发布同步。8 行暂存加双缓冲 B 超出 48 KiB 静态共享内存
限额，启动失败。随后改用 4 行并复用 MMA 未参与输出的行地址。

压缩版通过基准脚本的独立 LayerNorm + Marlin 数值对照及 Graph
replay 输出复查。相对同一预绑定入口，BS 1–4 的 Graph p50 分别增加
0.14、0.40、2.47、3.35 µs，eager p50 增加 1.65–4.24 µs（BS=1
增加 3.07 µs）。候选已撤回。它省去了循环内 A 发布同步，但每 CTA
为 A 多保留 14 KiB 共享内存，且将 A 的读取和转换前移到了主循环之前。
[候选数据](gate-staged-activation.csv) · [候选补丁](gate-staged-activation.patch)

在独立副本中还测了 warp 从输入直接构造寄存器 A fragment 的方案。
它省去共享内存 A 和主循环内的 A 发布同步，每个 warp 则各自读取输入和
gamma、做 FP32 中心化和缩放。数值对照通过。四个 BS 的 Graph p50
升为 119.60–127.55 µs，原调度为 89.41–93.78 µs。保留原调度。
[候选数据](gate-register-a.csv) · [候选补丁](gate-register-a.patch)

## Gate-Up 的显存时间预算

由 [Marlin 的 Nsight Compute 采样](../graph-tuning/gate-graph-ncu.csv)
中 83.36 µs、64.84 MB DRAM 读写和 85.38% 峰值吞吐率反推，
本次采集的峰值吞吐约为 0.911 TB/s。在权重每次都来自 DRAM 的条件下，
无 padding 的 K4096×N28672 W4 权重本身为 58.72 MB，对应约 64.5 µs。
[N256/K2 BS=4 的完整融合 kernel](../gate-wide-tile/graph-node-counters.csv)
实际采集到 63.47 MB 读写量，即使到了峰值吞吐也约需 69.7 µs。
这与本轮配对基线减半的 65.02–72.59 µs 已非常接近，且 eager 还有
提交和事件间隔。该估算取决于 DRAM 读写量、时钟和缓存命中情况。

## Gate-Up 的 W4 寄存器直读

N256/K2，加载时将每个 lane 的四个 K16 权重记录放到同一 64 位字。
运行时从全局内存读取，保留 Marlin 的 W4 fragment 解码，移除 B 的
共享内存双缓冲，并用双缓冲 A 合并 CTA barrier。第二个候选把同一 lane
的两组 B 记录一次读成 128 位。两个候选都通过基准的两种统计模式数值
对照，并复核了计时模式的 Graph 输出。

| BS | 原版 eager / Graph（µs） | 64 位直读 eager / Graph（µs） | 128 位直读 eager / Graph（µs） |
|---:|---:|---:|---:|
| 1 | 99.33 / 89.41 | 103.42 / 91.58 | 103.42 / 91.90 |
| 2 | 95.52 / 91.39 | 99.78 / 92.99 | 97.28 / 93.27 |
| 3 | 95.41 / 92.16 | 101.18 / 94.96 | 99.25 / 95.28 |
| 4 | 96.80 / 93.78 | 103.17 / 97.92 | 100.59 / 98.23 |

每种布局均在独立进程中复测，原版为上文的预绑定结果。128 位读取缩短
了 BS 2–4 的直读 eager 延迟，但所有配置的 eager 与 Graph 都比原版慢。
候选只在隔离副本里运行，主线仍使用原 Marlin 异步权重流水。
[64 位数据](gate-register-b.csv) · [64 位补丁](gate-register-b.patch) ·
[128 位数据](gate-register-b-128b.csv) · [128 位补丁](gate-register-b-128b.patch)
