# LayerNorm → W4A16 GEMM 统计列原型

`FusedLayerNormLinearW4A16Marlin` 接收固定 BS 1–4 的 FP16
`[Batch, HiddenDim]` 或 `[Batch, 1, HiddenDim]`，使用 group-128 AWQ。
默认 `statistics="stable"`，可选择 `statistics="tensor_core"` 查看
统计列的收益与数值边界。两条路径各启动一个 kernel，支持单分片和 split-K
归并。每个实例的 scratch 在单 stream 顺序复用。这个原型为独立 LayerNorm
投影，未接入具体模型。

## 映射

令 `z = FP16((x - x[0]) / 2)`。Tensor Core 路径在每个输出 stripe
预留 1 个求和槽和 BS 个平方和槽。尾片 B 填入 `[1, Zᵀ]`，从统计输出
取每行的和与平方和（对角线）。投影部分为 `P = (z * gamma) W`。
离线保存 FP32 `G = gamma W` 和 `C = beta W + Linear bias`。
计算 G 时，混合尾片的真实列沿用 kernel 中的 FP16 `W * gamma` 舍入。
AWQ 权重码和量化系数保持原值。

K 分片合并 P、S、Q 后，令 `m = S/K`，计算
`(P - m*G) * rsqrt(max(Q/K - m*m, 0) + eps/4) + C`。epsilon 除以
4 与 z 除以 2 对应。所有分片使用同一个行锚点。稳定路径使用 FP32
统计量。对齐的 K4096 输入在相减条件良好时走向量化单遍统计，其余输入用
两遍向量归约，先减均值再计算平方和。稳定路径在 MMA 前归一化，最后加 C。
它在各 CTA 重算同一行的完整统计量，因此 split-K 也会重复这项工作。
两条路径共享权重打包、CTA 划分及归并，统计量的取数和归一化位置不同。

## 数值证据

直接比较 FP64 两遍中心化参考，含非均匀 gamma、非零 beta、
有无 Linear bias、常量、大均值小方差；覆盖 BS 1、2、4 及
split-K 1、2、4。相对误差门槛为参考绝对值至少 1e−3。
[逐配置绝对误差、RMSE、相对误差及非有限计数](accuracy.csv)

- 输入 255 个 4096、1 个 4100 时，直接 FP32 `E[x²] - E[x]²` 得到
  **0**。平移后按原单位还原得到 **0.062255859375**，与 FP64 相同。
  两种 GPU 路径在单位矩阵投影上的最大绝对误差均为 **0.001313**，
  最大相对误差为 **8.22e−5**。
- 非零 gamma、beta 和 bias 的普通随机用例，两路径最大绝对误差为
  **9.48e−4**。无 bias 时，稳定路径最大绝对误差 **1.53e−4**，
  Tensor Core 为 **1.76e−4**。
- 离群首元素取 −60000、其余为 60000，gamma=4 时，稳定路径输出均有限，
  最大绝对误差 **1.22e−4**。统计列路径中的 FP16 `z*gamma` 会溢出，
  产生 **232/256** 个非有限输出。平移减少了统计量消减误差，对投影
  中间精度的限制依然存在。选择 Tensor Core 路径时不会自动切到稳定实现。

全量回归为 **116 passed, 5 xfailed**，新增的一个严格 xfail 对应最后的
Tensor Core 溢出用例，另外四个来自已有 RMSNorm 测试。

## 性能和复现

RTX 3090、vLLM 0.8.5 AWQ-Marlin、合成 W4 权重。形状使用 Llama 3.1
QKV 和 Gate-Up 的矩阵尺寸，BS 1 和 4，split-K 1 和 4。计时使用
单层 eager、关闭 CUDA Graph。各路径交替测 100 次 CUDA event，
另用 Kineto 采 40 次，GPU 列为每次调用 kernel 总时长的均值。
有 Linear bias 时分离基线会额外启动一次 Add，融合版将 bias 并入 C。
RMSNorm 只作同尺寸成本参照，输出语义及部分形状的调度特化有别。
[无 Linear bias](no-bias.csv) · [有 Linear bias](with-bias.csv)

```bash
CUDA_VISIBLE_DEVICES=0 conda run -n nonl --no-capture-output pytest -q test/ \
  -o junit_family=xunit1 --junitxml=/tmp/layernorm-errors.xml
CUDA_VISIBLE_DEVICES=0 conda run -n nonl --no-capture-output python -m \
  benchmark.fused_rmsnorm_linear_w4a16_marlin.bench_layernorm \
  --csv /tmp/layernorm-eager-new.csv
```

加 `--linear-bias` 可测带 bias 的路径，并为 CSV 指定新文件名。

### 结果解读

无 Linear bias、split-K=4。每个表格单元为 **eager p50 / GPU kernel 均值**，
单位 µs。

| 矩阵 / BS | PyTorch LayerNorm + AWQ-Marlin | 稳定融合 | Tensor Core 统计列 | RMSNorm 参照 |
|---|---:|---:|---:|---:|
| QKV / 1 | 94.35 / 31.55 | 49.54 / 29.62 | 49.02 / 28.96 | 41.33 / 23.90 |
| QKV / 4 | 94.64 / 31.39 | 61.82 / 42.08 | 58.02 / 38.17 | 43.86 / 26.39 |
| Gate-Up / 1 | 148.53 / 86.11 | 114.66 / 94.51 | 109.31 / 89.10 | 102.14 / 84.92 |
| Gate-Up / 4 | 149.47 / 86.98 | 125.07 / 103.53 | 120.83 / 98.08 | 106.75 / 87.81 |

- 在 split-K=4 下，Tensor Core 比稳定路径省 **0.52–5.35 µs eager**，
  省 **0.66–5.45 µs GPU 时间**。相比分离基线，eager 加速 **1.24–1.92×**，
  但四组里仅 QKV BS=1 的 GPU 时间短于基线。两种计时采用独立采样。
- 在 split-K=1 下，Tensor Core 比稳定路径慢 **9.38–26.13 µs eager**。
  例如 Gate-Up BS=4 的最佳 LayerNorm 组合为稳定单分片 **116.00 µs**；
  统计列四分片为 **120.83 µs**。统计列收益与形状及分片绑定。
- 同 split-K=4 的 RMSNorm 参照相比，LayerNorm 统计列全路径多花
  **7.17–14.16 µs eager**。这包含更多保留列、激活平移、affine 修正及
  调度差异。带 Linear bias 的结果也给出相同的分片趋势，其分离基线
  有三次 kernel launch。

[第二轮 LayerNorm 调优、配对扫描和 Nsight 分解](tuning-2026-11-28/README.md)

[CUDA Graph 诊断、split-K 复测与 barrier 实验](graph-tuning/README.md)

[QKV 16 分片归并优化与无 Graph 复测](qkv-k16-epilogue/README.md)

[Gate-Up N256 双 panel 调优与复测](gate-wide-tile/README.md)

[Gate-Up 满列与 metadata 预取试验](gate-dense/README.md)

[Gate-Up 三缓冲与归约读取试验](gate-buffer-ring/README.md)

[LayerNorm 固定 BS 预绑定入口与 QKV / Gate-Up 配对复测](prepared-decode/README.md)

[Llama 2 7B 投影尺寸的 tile 与 split-K 扫描](llama2-layout-scan/README.md)

[LayerNorm 的 W4 零点合并与统计量试验](zero-point-and-statistics/README.md)

[权重缓存策略和 K tile 布局试验](weight-cache/README.md)

[激活打包与 K tile 试验](tile-and-activation/README.md)

[split-K 与共享内存流水试验](split-and-staging/README.md)

[主循环量化参数与共享内存读取试验](register-and-shared-loads/README.md)

[打包权重读取与 Gate-Up 延迟预算](weight-read-budget/README.md)

[OPT-6.7B LayerNorm 单算子和融合投影基准](opt-6.7b/README.md)
