# LayerNorm 激活向量与 K tile 试验

RTX 3090，单层 decode，合成 AWQ W4 / FP16、无 Linear bias。
两套扩展在同进程复用相同的输入、权重和 workspace。每个配置先验
输出，再交替采 160 次 eager 并独立计时 100 组 32 次串行调用的
Graph replay。每个 BS 各测三轮。下文差值为候选减原版。

## Llama 2 QKV 的 16 字节激活打包

K4096/N12288，Tensor Core 统计量。候选将对齐的输入、gamma 和共享
内存写入按 8 个 FP16 一组打包，同时在 K 循环前读取行锚点。未对齐输入
沿用原路径；若锚点的缩放无法用 FP16 精确表示，则仍用 FP32
计算平移后的值再转换为 FP16。输出通过与原版的误差对照。

在 N128/K8 上，BS=1–4 的 Graph p50 增加 3.39–3.71 µs，
eager p50 增加 3.26–4.13 µs。N256/K16 的 Graph p50 增加
0.22–0.34 µs。该候选留在隔离副本。
[N128/K8](qkv-n128-k8-a16.csv) · [N256/K16](qkv-n256-k16-a16.csv) · [补丁](qkv-a16.patch)

将读取缩为 8 字节后，N128/K8 的 Graph 仍增加 3.41–3.82 µs，
N256/K16 增加 0.22–0.42 µs，eager 都未改善。
[N128/K8](qkv-n128-k8-a8.csv) · [N256/K16](qkv-n256-k16-a8.csv) ·
[8 字节补丁](qkv-a8.patch)

## Gate-Up 的 K128 主循环

稳定 LayerNorm 路径，K4096。将两个 K64 的 W4 记录加载至同一个
共享内存 stage，保留模型加载后的原始打包和 split-K。每轮计算
8 个 K16 MMA 子块并复用一次 group-128 的 scale/zero，主循环每
128 个 K 元素发布一次激活 tile 与异步权重加载。更大的 stage
增加了共享内存占用。

| 模型与配置 | 纯 eager p50 变化（µs） | Graph p50 变化（µs） |
|---|---:|---:|
| Llama 3.1 N128/K1 | −7.17 ～ −3.95 | −7.68 ～ −5.28 |
| Llama 3.1 N256/K2 | +4.30 ～ +11.42 | +4.51 ～ +10.39 |
| Llama 2 N128/K4 | −5.12 ～ +2.05 | −5.42 ～ −1.52 |
| Llama 2 N256/K4 | +3.09 ～ +9.25 | +3.78 ～ +9.25 |

保留 Llama 3.1 N128、split-K=1 的 BS 1–4，以及 Llama 2 N128、
split-K=4 的 BS 1、3。后者的 BS 2、4 eager 有快有慢。N256
继续用 K64。数值对照覆盖这四组的 BS 1–4。
[Llama 3.1 N128](gate-n28672-tile128-k1.csv) ·
[Llama 3.1 N256](gate-n28672-tile256-k2.csv) ·
[Llama 2 N128](gate-n22016-tile128-k4.csv) ·
[Llama 2 N256](gate-n22016-tile256-k4.csv) ·
[配对脚本](compare_gate.py) · [试验补丁](gate-k128-trial.patch) ·
[保留补丁](gate-k128-retained.patch)

## 保留版的纯 eager 复测

关闭 CUDA Graph，每组复测三轮独立进程。配对基线是 PyTorch LayerNorm
+ vLLM AWQ-Marlin。Llama 3.1 用 N128/K1，Llama 2 用 N128/K4。
Llama 2 的 BS 2、4 保持 K64 主循环。

| BS | Llama 3.1 p50（µs） | 加速 | Llama 2 p50（µs） | 加速 |
|---:|---:|---:|---:|---:|
| 1 | 96.26–97.07 | 1.340× | 80.90–81.92 | 1.375–1.392× |
| 2 | 98.93–99.23 | 1.461–1.478× | 88.90–89.17 | 1.431–1.436× |
| 3 | 92.58–99.47 | 1.458–1.561× | 87.84–88.35 | 1.459–1.481× |
| 4 | 94.66–95.26 | 1.503–1.520× | 84.45–91.94 | 1.391–1.496× |

全量 GPU 回归 203 项通过，5 项预期失败。新增用例在 K63、64 和
128 放不同权重，覆盖同一 K128 stage 的两个权重记录、跨量化组 scale
以及连续两次调用。核对结果采用 FP64 归一化与逐列参考。
[回归](correctness.txt)

- Llama 3.1。[第 1 轮](main-llama31-eager-1.csv) · [第 2 轮](main-llama31-eager-2.csv) · [第 3 轮](main-llama31-eager-3.csv)
- Llama 2。[第 1 轮](main-llama2-eager-1.csv) · [第 2 轮](main-llama2-eager-2.csv) · [第 3 轮](main-llama2-eager-3.csv)

```bash
CUDA_VISIBLE_DEVICES=0 conda run -n nonl --no-capture-output python -m \
  benchmark.fused_rmsnorm_linear_w4a16_marlin.bench_layernorm \
  --model llama31 --projection gate-up --stripes 128 --splits 1 \
  --batches 1 2 3 4 --pair stable --prepared --samples 120 \
  --profile-samples 40 --csv /tmp/ln-gate-n128-k1-eager.csv
```

Llama 2 使用 `--model llama2 --splits 4` 并更换输出 CSV。重测原版
与候选的同进程对照时，构建两个扩展并向 `compare_gate.py`
传递原版扩展目录、候选扩展目录、输出 CSV、N tile、split-K、逻辑 N。

## Nsight Compute 的共享内存与 barrier 对照

Llama 3.1 Gate-Up，BS=4，稳定路径，单 Graph 节点。保持默认时钟与
L2 缓存条件。CTA 上限为该项资源给出的每 SM 上限。

| 指标 | N128/K1 主循环 K64 → K128 | N256/K2 主循环 K64 → K128 |
|---|---:|---:|
| GPU 节点时间（µs） | 98.752 → 92.864 | 94.880 → 107.424 |
| DRAM 读（MB） | 62.524 → 62.530 | 62.444 → 62.573 |
| SM 子分区执行指令 | 24.49M → 21.48M | 19.21M → 16.15M |
| barrier 等待 / 发射 | 2.04 → 1.07 | 2.57 → 1.43 |
| 静态共享内存 / CTA（字节） | 10,308 → 20,548 | 18,500 → 36,932 |
| 共享内存对应的 CTA 上限 | 5 → 4 | 3 → 2 |
| 寄存器对应的 CTA 上限 | 3 → 4 | 3 → 3 |

两种 N tile 都减少了指令数和 barrier 等待。N256 同时缩减了
可驻留的 CTA 上限，设备时间反而上升。DRAM 读仍约 62.5 MB。
[N128 原版](ncu-n128-k1-control.csv) · [N128 K128](ncu-n128-k1-k128.csv) ·
[N256 原版](ncu-n256-k2-control.csv) · [N256 K128](ncu-n256-k2-k128.csv) ·
[采集脚本](profile_gate_tile.py)

将 N256/K2 候选的 A stage 缩为 4 个有效输出行，未使用的行复用
有效行的 ldmatrix 读地址。数值对照通过。相对原 K64 主循环，
该候选的 Graph p50 仍增加 4.00–9.09 µs，12 组 eager 均较慢。
因此保留原 N256/K2 主循环。
[数据](gate-n256-k128-compact.csv) · [候选补丁](gate-k128-compact.patch)
