# OPT-6.7B 独立 LayerNorm 的 FP32 归约试验

RTX 3090，FP16、hidden=4096、BS=1–4、seq=1。基线是本机
vLLM OPT 使用的 PyTorch nn.LayerNorm。每条候选还与当前
直接 Runtime 提交的同一算子同进程配对。每组交替测 250 次 eager，
另采集 64 次调用的 Graph 供设备侧诊断。测试还覆盖 BF16、
未对齐输入、极小方差和离群值。

每线程分两路累加和与平方和，保留 FP32 两遍中心化。三轮中
BS=1 eager 变化在 ±0.032 µs，Graph 增加约 0.015–0.016 µs。
[数据 1](two-chains-1.csv) · [数据 2](two-chains-2.csv) ·
[数据 3](two-chains-3.csv) · [补丁](two-chains.patch)

将 gamma/beta 与输入一起加载，跨统计计算保留在寄存器中。
Graph 延迟上升，纯 eager 也未观察到稳定收益。
[数据 1](affine-prefetch-1.csv) · [数据 2](affine-prefetch-2.csv) ·
[数据 3](affine-prefetch-3.csv) · [补丁](affine-prefetch.patch)

每个 warp 分别求均值并计算中心化平方和，之后跨 warp 带上
组间均值差修正并合并方差。CTA 屏障由两次降为一次。试验初版
遗漏 warp 内平方和归并，修正后通过 10 个单设备数值测试，
另有 1 个跨设备测试跳过。修正版 BS=1 的 eager 变化
为 −0.016 至 +0.032 µs，Graph 增加 0.035–0.049 µs。
其余 BS 的 eager 变化也只在 −0.160 至 +0.096 µs。
主线保留原 FP32 两遍 CTA 归约。
[数据 1](warp-moments-1.csv) · [数据 2](warp-moments-2.csv) ·
[数据 3](warp-moments-3.csv) · [数值回归](warp-moments-tests.txt) ·
[补丁](warp-moments.patch)

## CTA 线程数

保持原来的 FP32 两遍方差，比较 128/512 线程和主线的 256 线程。
两种候选均通过 10 项单 GPU 正确性测试。128 线程的 BS=1 三轮
eager 变化为 −0.032 至 +0.064 µs，Graph 增加 0.224–0.240 µs。
512 线程的 BS=1 eager 变化为 −0.016 至 +0.080 µs，Graph
缩短 0–0.016 µs。保留 256 线程。

- [128 线程 1](128-threads-1.csv) · [2](128-threads-2.csv) · [3](128-threads-3.csv) · [补丁](128-threads.patch)
- [512 线程 1](512-threads-1.csv) · [2](512-threads-2.csv) · [3](512-threads-3.csv) · [补丁](512-threads.patch)
