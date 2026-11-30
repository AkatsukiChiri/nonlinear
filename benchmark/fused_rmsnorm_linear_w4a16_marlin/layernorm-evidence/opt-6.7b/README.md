# OPT-6.7B 的 LayerNorm 单层 decode

使用 OPT-6.7B 配置，隐藏宽度 4096，32 头，全宽融合 QKV
输出 12288，FC1 输出 16384，两个投影均启用 bias。独立 LayerNorm
使用 FP16 输入、affine gamma/beta、epsilon 1e−5，BS=1–4、seq=1。
融合投影使用同一维度的合成 AWQ W4 权重。只按模型配置构造单层输入，
未加载 OPT checkpoint 或计时整模型。
[OPT-6.7B 配置](https://huggingface.co/facebook/opt-6.7b/raw/main/config.json)

本机 vLLM 0.8.5 的 OPT 解码层使用 PyTorch nn.LayerNorm。独立算子的
分离基线就是该模块。融合实验的基线为 PyTorch LayerNorm + vLLM
AWQ-Marlin，带启用的输出 bias。以关闭 CUDA Graph 的 eager p50
进行验收，用 Graph replay 和 Kineto 诊断设备时间。

当前恢复版的融合配置为 QKV 满 N128/K4、FC1 满 N256/K16，两者
都通过 `full_width=True` 启用。独立 LayerNorm 使用预绑定 CUDA
kernel。[恢复复测记录](dense-schedule/README.md) ·
[独立 LayerNorm](bound-kernel/README.md)

## 初扫与 FC1 优化

使用当前最初代码扫描 CTA N=128/256、split-K 2/4/8/16、两种统计。
以融合绝对 p50 选点，QKV 的 Tensor Core 最快选点在初扫为
2.19–2.31×，FC1 的最快选点未达到 2×。同一配置的纯 eager 配对基线
在不同进程可能漂移，初扫用于选点。
[稳定统计初扫](opt-stable.csv) · [Tensor Core 初扫](opt-tensor_core.csv)

FC1 使用已验证的 K128 流水（N128/split-K=2、4），让两个 K64
块复用一组量化参数。Tensor Core 统计在 N256/split-K=8、16
使用固定 split-K 的 warp 归并与已有 L2 缓存策略。
同进程复用权重、输入和 workspace 的三个配对试次覆盖 BS=1–4。

- N128/K2 稳定路径减少约 13.31–17.41 µs eager，Graph 减少约 13.09–15.72 µs。[配对数据](fc1-stable-n128-k2.csv)
- N128/K4 稳定路径及 N256/K8、K16 Tensor Core 路径也通过输出对照并缩短延迟。[稳定 K4](fc1-stable-n128-k4.csv) · [Tensor Core K8](fc1-tensor_core-n256-k8.csv) · [Tensor Core K16](fc1-tensor_core-n256-k16.csv)

[保留派发补丁](fc1-retained.patch) · [配对脚本](compare_fc1.py)

## 独立 LayerNorm 首版

独立 kernel 采用 16 字节对齐读取和 FP32 两遍中心化方差，
在准备阶段绑定 gamma/beta。未对齐的连续输入走标量加载。
首轮 Graph 与额外两轮纯 eager 均在 RTX 3090。独立正确性测试
覆盖 FP16/BF16、BS 1–4、2D/3D、零行、极小值、离群点、非对齐。
[测试日志](standalone-correctness.txt)

- [第 1 轮](standalone-1.csv)
- [第 2 轮](standalone-2.csv)
- [第 3 轮](standalone-3.csv)

### 独立算子设备与提交消融

两遍 FP32 方差的首版在三轮 eager 约 1.80–1.92×。第一轮独立
Graph 诊断中，基线约 6.17–6.78 µs，融合统计约 2.32–2.44 µs。
改为 512 线程、单次同时归约平移后的两个矩时，保留了消减风险的
两遍回退，通过 9 个正确性用例。与首版同进程比较，Graph 时间
略增约 0.06 µs，未纳入实现。
[GPU 消融](standalone-512-one-pass.csv) · [候选补丁](standalone-one-pass.patch)

使用一个带胶囊上下文的 CPython 单参数调用直接进入 C++，设备 kernel
保持相同。同进程候选的 eager 缩短约 0.37–0.83 µs，Graph 基本
相同。在准备阶段校验并持有 gamma/beta。运行时检查输入、用当前
stream、每次分配新的输出。随后用已经设好的设备和 PyTorch CUDA
缓存分配器构造 inference 输出，减少重复的分配准备工作。
正式入口对启用 autograd 的梯度输入给出明确错误。
[调用消融](standalone-c-call.csv) · [分配试验 1](allocator-1.csv) ·
[试验 2](allocator-2.csv) · [试验 3](allocator-3.csv) ·
[保留补丁](standalone-host.patch)

## 融合验收与独立算子省略 guard 前的三轮纯 eager 复测

每组在独立进程中以同一权重和激活与当轮基线配对，所有验收
复测均关闭 CUDA Graph。全量 GPU 回归 **243 项通过、5 项预期失败**。
[回归日志](final-tests.log)

| BS | 独立 LayerNorm p50（µs） | 独立加速 | QKV N128/K4 加速 | QKV N256/K16 加速 | FC1 N128/K4 加速 | FC1 N256/K16 加速 |
|---:|---:|---:|---:|---:|---:|---:|
| 1 | 16.59–22.53 | 1.944–2.037× | 1.779–1.800× | 1.766–1.793× | 1.588–1.619× | 1.683–1.697× |
| 2 | 20.45–28.38 | 2.010–2.061× | 1.993–2.006× | 1.998–2.006× | 1.750–1.763× | 1.877–1.887× |
| 3 | 20.29–28.64 | 2.020–2.092× | 1.997–2.007× | 1.997–2.014× | 1.713–1.728× | 1.839–1.853× |
| 4 | 20.54–22.18 | 2.020–2.069× | 1.958–1.965× | 1.979–1.995× | 1.665–1.676× | 1.799–1.806× |

独立 BS=2–4 三轮均高于 2×，BS=1 只有一轮高于 2×。融合投影
使用合成 AWQ 权重与带 bias 的目标形状，QKV 的两个候选约
1.77–2.01×，FC1 的 N256/K16 为 1.68–1.89×。
单算子和融合投影使用各自基线。

- 独立算子。[1](standalone-final-1.csv) · [2](standalone-final-2.csv) · [3](standalone-final-3.csv)
- QKV N128/K4。[1](final-qkv-n128-k4-1.csv) · [2](final-qkv-n128-k4-2.csv) · [3](final-qkv-n128-k4-3.csv)
- QKV N256/K16。[1](final-qkv-n256-k16-1.csv) · [2](final-qkv-n256-k16-2.csv) · [3](final-qkv-n256-k16-3.csv)
- FC1 N128/K4。[1](final-fc1-n128-k4-1.csv) · [2](final-fc1-n128-k4-2.csv) · [3](final-fc1-n128-k4-3.csv)
- FC1 N256/K16。[1](final-fc1-n256-k16-1.csv) · [2](final-fc1-n256-k16-2.csv) · [3](final-fc1-n256-k16-3.csv)

```bash
CUDA_VISIBLE_DEVICES=0 conda run -n nonl --no-capture-output python -m \
  benchmark.bench_opt_layernorm --csv /tmp/opt67-layernorm-new.csv
CUDA_VISIBLE_DEVICES=0 conda run -n nonl --no-capture-output python -m \
  benchmark.fused_rmsnorm_linear_w4a16_marlin.bench_layernorm \
  --model opt-6.7b --projection fc1 --stripes 256 --splits 16 \
  --batches 1 2 3 4 --prepared --pair tensor_core --samples 120 \
  --profile-samples 40 --csv /tmp/opt67-fc1-new.csv
```

独立算子的调试可添加 `--graph-repeats 64`。复测融合 QKV 时
改用 `--projection qkv`。N128/K4 下 QKV 仍选择 Tensor Core，
FC1 选择 `--pair stable`。

跳过同设备的重复 guard 操作时，同进程 BS=2–4 的 eager 约
快 0.59–0.67 µs、BS=1 持平，Graph 基本相同。跨设备仍需
设置并恢复当前设备。另一候选为每行安排四个 CTA，每个 CTA
独立做完整统计并写四分之一输出。Graph 仅缩短 0.03–0.06 µs，
eager 在 BS 2–4 还略慢。保留单 CTA 每行与简化后的设备 guard。
[guard 消融](standalone-device-guard.csv) · [分块输出消融](standalone-row-tiles.csv) ·
[候选补丁](standalone-row-tiles.patch)

### 最终保留的独立 LayerNorm 调度

三轮均关闭 CUDA Graph，RTX 3090，以本机 vLLM OPT 同样使用的
PyTorch nn.LayerNorm 为基线。

| BS | 独立 LayerNorm p50（µs） | 同轮加速 |
|---:|---:|---:|
| 1 | 18.43–22.53 | 1.955–2.200× |
| 2 | 21.09–27.63 | 2.071–2.108× |
| 3 | 21.06–27.52 | 2.092–2.136× |
| 4 | 21.12–21.50 | 2.086–2.100× |

BS 2–4 的三次都超过 2×，BS 1 有一轮低于 2×。保留该实现。
单设备完整 GPU 回归 243 项通过、1 项跨设备测试跳过、5 项预期
失败。跨设备场景单独在可见的两张卡上通过，确认 CUDA 设备得到恢复。
[第 1 轮](guard-final-1.csv) · [第 2 轮](guard-final-2.csv) ·
[第 3 轮](guard-final-3.csv) · [完整回归](guard-final-tests.log) ·
[跨设备验证](guard-multigpu.log)

## BS=1 提交诊断与直接 Runtime 调用

256 线程的单次同步候选同时归约平移后的和与平方和，退回两遍中心化
处理风险行。通过 10 个本机正确性用例。三轮配对的 BS=1 eager 持平，
Graph 约慢 0.032 µs，保留两遍方差。
[单次同步 1](standalone-one-sync-1.csv) ·
[单次同步 2](standalone-one-sync-2.csv) ·
[单次同步 3](standalone-one-sync-3.csv)

Nsight Systems 在 BS=1 为两条路径各采 30 个 NVTX 测量区间。
从起始 event record API 返回到 launch API 进入的中位数为
74.78 µs（分离基线）和 13.36 µs（优化版）。GPU kernel 执行
中位数分别为 6.688 与 2.336 µs。采集的 CPU 开销受工具明显
放大，这些间隔用于定位，验收仍用 profiler 关闭时的独立 eager
测量。
[原始区间 CSV](nsys-samples.csv) · [采集脚本](profile_standalone.py) ·
[提取脚本](summarize_nsys.py)

直接通过 CUDA Runtime 提交同一 kernel，并检查 API 返回值。
保留当前 stream、设备 guard、dtype 分派以及输出分配。
同进程对照中，BS=1 的三轮 eager 分别缩短约 0.91、0、0.18 µs。
[配对 1](standalone-direct-launch-1.csv) · [配对 2](standalone-direct-launch-2.csv) ·
[配对 3](standalone-direct-launch-3.csv) · [保留补丁](standalone-direct-launch.patch)

从仓库根目录采集 BS=1 的 trace 并重建区间表：

```bash
evidence=benchmark/fused_rmsnorm_linear_w4a16_marlin/layernorm-evidence/opt-6.7b
CUDA_VISIBLE_DEVICES=0 PYTHONPATH=. nsys profile --trace=cuda,nvtx \
  --sample=none --cpuctxsw=none --capture-range=cudaProfilerApi \
  --capture-range-end=stop -o /tmp/opt-ln-bs1 \
  conda run -n nonl --no-capture-output python "$evidence/profile_standalone.py"
nsys export --type sqlite -o /tmp/opt-ln-bs1.sqlite /tmp/opt-ln-bs1.nsys-rep
conda run -n nonl --no-capture-output python "$evidence/summarize_nsys.py" \
  /tmp/opt-ln-bs1.sqlite /tmp/opt-ln-nsys-samples.csv
```

### 直接 Runtime 提交的五轮纯 eager 验收

同一 RTX 3090，FP16 OPT-6.7B 独立 LayerNorm，seq=1，关闭
CUDA Graph。五轮进程分别启动，每个 BS 使用同轮 vLLM OPT
采用的 PyTorch nn.LayerNorm 基线。

| BS | 优化版 eager p50（µs） | 同轮加速区间 | 达到 2× 的轮数 |
|---:|---:|---:|---:|
| 1 | 17.33–22.58 | 1.958–2.118× | 4/5 |
| 2 | 19.65–21.12 | 2.089–2.184× | 5/5 |
| 3 | 19.79–21.18 | 2.098–2.175× | 5/5 |
| 4 | 19.55–21.07 | 2.093–2.185× | 5/5 |

BS=1 第 4 轮是 33.92 → 17.33 µs，未达到 2×。
开启两张可见 GPU 的完整回归为 244 项通过、5 项预期失败。
融合投影本轮沿用此前测量。
[第 1 轮](direct-launch-final-1.csv) · [第 2 轮](direct-launch-final-2.csv) ·
[第 3 轮](direct-launch-final-3.csv) · [第 4 轮](direct-launch-final-4.csv) ·
[第 5 轮](direct-launch-final-5.csv) · [回归日志](direct-launch-final-tests.log) ·
[源码校验值](direct-launch-sources.txt)

[独立 LayerNorm 的双路、预取和 warp 归约试验](standalone-reduction/README.md)

## FC1 N32/N64 调度补扫

OPT-6.7B 的 FC1 启用 Linear bias。补扫 N32/N64、split-K 4/8/16、
BS=1–4、稳定和 Tensor Core 统计。每个配置采 100 次 eager，
另测 32 次串行调用的 Graph replay。稳定路径最快的窄 tile
选点为 N64/K4（约 65–70 µs eager）。Tensor Core 选点的 N64/K8
在 BS=1–3 为 1.90–1.93×，BS=4 的 Graph 仍更慢。扫描用于选点。
[稳定统计](fc1-narrow-scan-stable.csv) · [Tensor Core](fc1-narrow-scan-tensor_core.csv)

在 N64/K8 的 Tensor Core 统计上试验专用归并与原 L2 权重策略。
同进程复用同一输入、权重和 workspace，数值对照通过。
候选相对同配置通用归并，三轮测得 eager 缩短 2.99–7.28 µs，
Graph 缩短 2.85–5.28 µs。相对带 bias 的 PyTorch LayerNorm +
vLLM AWQ-Marlin，在三轮关闭 Graph 的独立进程中，BS=1–4 的
候选约 63.49–73.44 µs，1.64–1.79×，未超过现有 N256/K16。
保留主线派发，候选留在隔离副本。
[同进程](fc1-n64-k8.csv) · [纯 eager 第 1 轮](fc1-n64-k8-eager-1.csv) ·
[第 2 轮](fc1-n64-k8-eager-2.csv) · [第 3 轮](fc1-n64-k8-eager-3.csv) ·
[候选补丁](fc1-n64-k8-trial.patch)

[独立 LayerNorm 的 CUDA kernel 预绑定](bound-kernel/README.md)

[FC1 的 Nsight 对照与 split-K partial 写入优化](fc1-profiling/README.md)

[split-K 归并、CTA 排列与预绑定提交试验](split-epilogue/README.md)

[OPT-6.7B W4 主循环与 tile 布局消融](w4-tile-layout/README.md)

[满 N256 与分片 FP32 统计](full-width-split/README.md)

[满列路径的 N128/K4 QKV 与 split-K 消融](dense-schedule/README.md)
