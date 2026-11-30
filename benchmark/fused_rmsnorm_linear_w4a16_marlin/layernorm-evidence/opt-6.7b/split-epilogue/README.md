# OPT-6.7B 的 split-K 归并与预绑定提交

RTX 3090，K4096，QKV N12288，FC1 N16384，BS=1–4，seq=1。
使用 FP16 激活、相同的合成 AWQ W4 权重和 Linear bias，基线是
PyTorch LayerNorm 加 vLLM 0.8.5 AWQ-Marlin。配对对照为 N256、
split-K=16。每个 BS 三轮，每轮每条路径测 250 次 eager。
设备端消融额外测每组 32 个串行调用的 CUDA Graph。提交消融与
独立进程验收均关闭 CUDA Graph。

## 设备端配对

- 将两个相邻 FP32 partial 合成一次读取，减少了读取指令，也减少了
  并行归并的线程数。QKV 的 eager 增加约 1.94–2.91 µs，FC1
  增加约 1.02–4.00 µs，撤回读取改动。[原始数据](device-candidates.csv) ·
  [候选补丁](vector-load.patch)
- FC1 让连续 CTA 读取同一 K 分片的相邻权重 stripe。两张卡的
  试验中，BS=1 eager 减少 0–1.90 µs，BS=2 减少 1.02–2.05 µs。
  BS=3–4 的 Graph 时间增加约 2.72–3.12 µs。主线仅为
  FC1 的 N256/split-K=16、BS=1–2 启用该排列。
  [第一张卡](device-candidates.csv) · [第二张卡](grouped-candidate.csv) ·
  [全 batch 候选补丁](stripe-first.patch)
- 每四个 stripe 分成一组交替调度，Graph 在两种投影均增加延迟，
  eager 没有稳定改善。[原始数据](grouped-candidate.csv) ·
  [候选补丁](stripe-group4.patch)
- 32 分片缩短 CTA 主循环，同时使 partial workspace 加倍。
  QKV BS=1 有一轮 eager 快约 1.02 µs，但三轮 Graph 均变慢。
  FC1 BS=1 基本持平，BS≥2 有明确回退。两个投影继续使用
  16 分片。[原始数据](split32-candidate.csv) · [候选补丁](split32.patch)
- 对齐的激活与 gamma 按 16 字节向量加载，每个线程计算 8 个值，
  将锚点的转换移出 K 循环。输出逐元素一致，QKV eager 增加
  4.10–6.14 µs，FC1 增加 4.10–9.22 µs。保留 half2 加载。
  [原始数据](vector-activation.csv) · [候选补丁](vector-activation.patch)

## 准备阶段绑定调用状态

将固定权重与 workspace 绑定到单输入 C 调用器。推理分配仍走
PyTorch CUDA 缓存分配器，每次返回独立的输出，提交到当前 CUDA
stream。三轮同进程对照中，QKV 的 eager 降低约 0.90–1.02 µs，
FC1 为 0–1.02 µs。逐元素对照通过，测试覆盖非默认 stream 及
连续两次调用的输出归属。

[配对数据](host-candidate.csv) · [对照脚本](compare_opt.py) ·
[保留补丁](retained.patch) · [源码校验值](sources.txt)

## 保留版的三轮纯 eager

每轮在 GPU 0 上独立启动进程，先测 QKV，再测 FC1。表中时延为
融合路径的 p50，倍数取当轮 vLLM 基线除以融合 p50。

| BS | QKV（µs） | QKV 同轮加速 | FC1（µs） | FC1 同轮加速 |
|---:|---:|---:|---:|---:|
| 1 | 50.27–51.20 | 1.787–1.820× | 62.82–65.23 | 1.876–2.040× |
| 2 | 53.79–57.20 | 2.052–2.469× | 63.33–66.50 | 1.911–2.067× |
| 3 | 54.18–56.54 | 2.051–2.281× | 64.54–67.87 | 1.891–2.029× |
| 4 | 54.94–57.28 | 2.037–2.223× | 66.05–69.63 | 1.858–1.989× |

QKV 的 BS=2–4 每轮达到 2×。FC1 的 BS=1–3 仅第三轮达到 2×，
该轮基线与融合延迟都高于前两轮。FC1 BS=4 三轮均低于 2×。
全量 GPU 回归 245 项通过，5 项预期失败。

[第 1 轮](retained-1.csv) · [第 2 轮](retained-2.csv) ·
[第 3 轮](retained-3.csv) · [回归日志](retained-tests.log)
