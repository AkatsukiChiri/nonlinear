# RMSNorm 边界误差与统计量消融

基于提交 `ddbc108`，消融实现及测试随本目录一起保存。设备为 RTX 3090，
使用 `nonl` 环境。Tensor Core 统计量保留为默认路径。
`layer(x, residual, vector_stats=True)` 选用消融对照，要求启用 N−BS。

## 逐元素正确性

BS 2、K 256、N tile 32，使用能精确表示为 AWQ 的单位矩阵权重来直接观察
归一化幅值。参考用 FP64 计算平方和、归一化及投影。Residual 场景先按接口语义
将加法结果舍入为 FP16，并精确检查写回值。两种统计量各测 split-K 1 和 2，下面
取四组结果的最大值。相对误差只统计参考绝对值至少为 1e−8 的有限元素。
[逐配置误差](edge-errors.csv)

| 场景 | 最大绝对误差 | 最大相对误差 | 非有限输出 / 参考 |
|---|---:|---:|---:|
| 零输入 | 0 | — | 0 / 0 |
| FP16 次正规数，幅值 ≤ 2⁻²⁰ | 6.19e−8 | 7.20e−4 | 0 / 0 |
| 大幅值，最大值 32768，gamma=1 | 4.84e−4 | 3.95e−4 | 0 / 0 |
| gamma 含负数、零及 ±32 | 2.75e−2 | 5.32e−4 | 0 / 0 |
| Residual 相消 | 1.72e−3 | 4.16e−4 | 0 / 0 |
| gamma 含 NaN 和 Inf | — | — | 512 / 512 |
| 大幅值叠加 gamma=4 | 1.93e−3（有限元素） | 3.73e−4（有限元素） | 416 / 0 |

有限且未触发溢出的场景均达到逐元素 `atol=rtol=1e-3`。
gamma 非有限时，测试用相同的稠密参考检查 NaN 传播。在大幅值叠加 gamma
场景，RMS 缩放前的 FP16 乘积溢出，即使最终参考输出有限。四种组合均
标记为严格预期失败，测试汇总为 **86 passed, 4 xfailed**。这个问题属于
未归一化乘积的动态范围，两种统计量都存在。

## 单层 eager 消融

使用合成 W4 权重及两款 Llama 的 QKV、Gate-Up 尺寸，BS 1 和 4，K=4096，
无 residual、无 CUDA Graph。固定 N tile 和离线打包。向量归约从已 staging
的原始激活读取数据，FP32 累加并用 warp shuffle 得到平方和，复用原来的
尾部槽位和 epilogue。Tensor Core 版用动态 B 尾列计算这些平方和。向量版
保留尾片 MMA、预留列和 gamma 放置，因此测到的是同布局下替换统计量的效果。
split-K 1 不写全局 partial 或锁，split-K 4 在同一个 kernel 内发布并归并
FP32 partial。split 变化还会触发行级别现有的配置特化，包括 Llama 3.1
QKV 的加载和缓存路径，以及 BS 4 Gate-Up 在 split-K 1 时的元数据预取。

100 次随机交替采样的 CUDA-event p50 衡量 eager 单层执行。独立的 PyTorch
Profiler（Kineto）运行 40 次，统计每次调用 GPU kernel duration 之和的均值；
融合一次调用为一个 kernel，vLLM 为 RMSNorm 和 Marlin 两个。两类指标的
采样、统计量和工具开销不同，差值不能直接解释为 CPU 时间。
[原始计时](ablation.csv)

- **统计量**。split-K 4 下，Tensor Core 比向量归约在全部 8 个 shape/BS
  组合中减少了 GPU kernel 时间，减少 **1.65–7.86 µs**，eager p50 减少
  **2.37–9.04 µs**。split-K 1 有一个 GPU 时间反例，Llama 2 Gate-Up BS 1
  的向量版为 89.40 µs，Tensor Core 为 94.47 µs；该组 eager 仍为
  Tensor Core 较快（110.66 对 113.84 µs）。
- **分片**。Llama 3.1 QKV BS 4 的 Tensor Core 版从 split-K 1 改为 4 后，
  GPU 从 **60.23 降至 23.03 µs**，eager 从 **76.18 降至 39.79 µs**。
  Llama 3.1 Gate-Up BS 4 则从 **84.34 升至 87.82 µs**，eager 从
  **102.16 升至 105.82 µs**。相应的 split-K 4 FP32 workspace 容量约
  0.40 MiB 和 1.81 MiB，容量与实际 DRAM 流量是两项不同指标。
- **GPU 执行与 eager 收益**。Llama 3.1 QKV BS 4（split-K 4）相对 vLLM
  是 GPU **25.30 → 23.03 µs（1.10×）**，eager **101.81 → 39.79 µs
  （2.56×）**。Llama 3.1 Gate-Up BS 4（split-K 1）是 GPU
  **82.82 → 84.34 µs（0.98×）**，eager **155.70 → 102.16 µs（1.52×）**。
  这组差异与历史 Nsight Systems trace 中少一次提交和消除 kernel 间隔
  的表现一致。这里的倍数适用于五路混测微基准，真实权重配对结果见主报告。

## 复现

从仓库根目录运行，按需设置 `CUDA_HOME` 和 `CUDA_VISIBLE_DEVICES`。

```bash
conda run -n nonl --no-capture-output pytest -q test/ \
  -o junit_family=xunit1 --junitxml=/tmp/rmsnorm-errors.xml
conda run -n nonl --no-capture-output python -m \
  benchmark.fused_rmsnorm_linear_w4a16_marlin.bench_rmsnorm_ablation \
  --csv /tmp/rmsnorm-ablation-new.csv
```
