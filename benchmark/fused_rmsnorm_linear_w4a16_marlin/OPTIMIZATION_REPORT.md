# W4A16 RMSNorm + Linear 单层 decode 优化回顾

最终版本是项目中的 N−BS Marlin 融合路径。范围为 RTX 3090 上的 Llama 2 7B 和 Llama 3.1 8B、各 32 个 decoder block 的合并 QKV 与合并 Gate-Up、BS 1–4。延迟按单层 eager CUDA events 的 p50 评估，全程关闭 CUDA Graph。这里的 2× 目标指每个配置均比 vLLM W4A16 快两倍以上。

## 实现如何演进

最初的 W8A8 评估区分了 PyTorch FP16、vLLM 和融合 vLLM，并用 Nsight Systems 拆分 GEMM、RMSNorm、Attention 等组件。局部融合加速并未同等传导到整模型延迟，后续实验收敛到 decode 的单层 RMSNorm + 投影，并以 vLLM W4A16 AWQ-Marlin 作为同精度基线。早期 W8A8、CUTLASS 两步法和单层 W4A16 的绝对数字不参与最终排名。

1. **离线预填 1 与单 kernel 融合。** 早期的两步实现可以在整个矩阵末尾追加一列并借用通用 GEMM，但后续还要启动一个 kernel，用平方和修正线性输出。单 kernel 方案在模型加载时为每个输出 stripe 预留一列并写入全 1，同时重排 AWQ 数据。CTA 在本地构造 `x * gamma` 和 `x²` 两组行，通过 FP16 Tensor Core 同时获得未归一化投影与平方和，epilogue 再乘 `rsqrt(sum_sq / K + eps)` 并加 bias。平方和跟随各 stripe 的计算，消除了归一化激活的独立全局读写和 launch。原始 W4 权重码与量化参数保留，gamma 在 CTA 内应用，避免为折叠 gamma 重新量化。早期实现和测量记录见 [历史基线](snapshots/2026-11-27/LEGACY_BASELINE.md)。
2. **按 MMA lane 离线打包 W4，并只构造有效行。** 按 `mma.m16n8k16` 的 B fragment 消费次序，把单 lane 对应的四个 W4 值存为 16 位记录，避免逐 nibble 寻址。恢复路径复用 Marlin U4 到 FP16 的位操作原语，按 AWQ zero 和 scale 用 half2 恢复 B fragment，FP32 累加。主循环只构造有效 M 行，epilogue 只写有效行，硬件 MMA 的固定 M tile 仍有填充。历史 Gate-Up、BS 1、N64 的 Nsight Compute 记录中，去掉无效行构造后 kernel 约从 89.63 µs 降到 66.98 µs。这是当时实现的 kernel 级数据。
3. **N−BS 替换平方行。** 对每条 stripe，前 `N−BS` 列是 W4，末尾 BS 列是依赖输入的 B 列。若 `X` 为 `[BS,K]`，数学上直接取 `X Xᵀ` 对角线就得到每行平方和。当前实现保留原始激活和乘 gamma 后的激活。常规 MMA 使用 `x*gamma`；尾部混合 MMA 改用原始 x，在线给同一 fragment 中的真实权重乘 gamma，动态 B 列直接读取原始 x。只有对角线参与归一化。打包时按固定配置的动态 batch 为尾列留位，保留正常列的 AWQ 编码。这样移除了额外的平方行和对应 A fragment 构造，代价是每个 stripe 多预留输出列，并在最后一个 B fragment 混装权重与激活。N 可选 32/64/128。全 1 实现仍可作为历史基线使用。
4. **复用数据搬运，并按 shape 选择 pipeline。** 用双缓冲 `cp.async` 搬运已打包的 W4 tile；将下一块搬运与当前 MMA 重叠。A 路径用 half2 处理成对的激活和 gamma，部分 Llama 3.1 QKV 配置使用 16 字节对齐加载。CTA 共享的 gamma 可供尾部混合 fragment 重用。宽 Gate-Up 的单分片路径预取下一组 AWQ scale/zero。对若干 QKV 和多分片 Gate-Up，给流式权重施加 L2 evict-first hint，减少它与归并及其他数据争用 L2。各项优化按尺寸、BS 和对齐条件启用，未把单一策略铺到所有 shape 上。这些是最终代码实际启用的组合，独立收益依赖 shape 与测量方式。
5. **按 shape 选 N 与 K 分片，缩短尾部归并。** 使用 N tile 与 K 分片共同匹配 CTA 并行度。每个生产 CTA 直接把有效行的 FP32 累加结果发布到紧凑 workspace，设备级原子计数器保证最后到达的 CTA 看见所有部分和。最后一个 CTA 在同一次 launch 内归并投影与平方和；单分片路径跳过全局归并。workspace 由层实例复用，同一 workspace 的调用按同一 stream 顺序执行。四个投影尺寸的实际配置见下表。
6. **压低 eager 主机路径开销。** 为层增加直接接收 `[BS,K]` 的入口，C++ 直接按输入秩分配输出，省去 Python 的升维、降维及重复包装。inference mode 下使用 CUDA 原生输出分配入口。权重、gamma、workspace 和 locks 由层持有，热路径复用显存及已加载的扩展。最终基准对两个路径都提交 `[BS,K]`，避免为了适配融合层而在计时中额外引入视图操作。

| 模型 / 投影 | 合并后的 K × 输出列数 | BS 1 | BS 2 | BS 3 | BS 4 |
|---|---:|---:|---:|---:|---:|
| Llama 2 7B QKV | 4096 × 12288 | N128/K8 | N128/K8 | N128/K16 | N128/K8 |
| Llama 2 7B Gate-Up | 4096 × 22016 | N128/K8 | N128/K8 | N128/K8 | N128/K8 |
| Llama 3.1 8B QKV | 4096 × 6144 | N64/K4 | N64/K4 | N64/K4 | N64/K4 |
| Llama 3.1 8B Gate-Up | 4096 × 28672 | N128/K8 | N128/K8 | N128/K1 | N128/K1 |

K8 等表示 K 维的分片数量。这些是该设备上比较过的配置；其他 GPU 的最优组合需要重新测量。N−BS 由 `FusedRMSNormLinearW4A16Marlin(..., dynamic_batch=bs, stripe_n=N, split_k=...)` 启用，构造函数未指定 `dynamic_batch` 时走预填 1 路径。

## 被比较过的实现与决策

- **归并实验记录更正。** 早先 warp 广播、按行重排以及第一次 float2 试跑时，补丁脚本的标准输入未传入 Python，实际使用原实现。三次数字作废。最后一轮只在确认 float2 源码已写入后复测。
- **有效的 float2 复测。** N128/K16 的线程成对读取相邻 FP32 列，保留每列的累加顺序。新版通过 58 项 GPU 测试。在 32 个 QKV block、BS 4 的同进程交替测试中，融合 p50 中位数为 40.96 µs，逐 block 加速比中位数为 1.92×。同跑 N64/K4 为 40.45 µs、1.93×。原 N128/K16 在历史同口径试跑中曾测得 40.42 µs、1.97×。float2 没有展示可复现的优势，已撤回。
- **Gate-Up 权重流量。** 合并存放权重与量化元数据后，63.19 MB 纯读从 76.80 µs 变为 77.68 µs，连续读对照为 75.78 µs。合成 W3 的定长读取和解包为 57.34 µs，但真实模型中完全能用 3-bit 表示的 128 元素组仅 0.02%–0.33%。真实 W4 数据按 512 个元素做 Huffman 分包后，加入索引、对齐和量化元数据的中位体积为 56.63 MB，按纯读实测带宽折算后，只有 13/32 个 block 的纯读预算可覆盖，仍需支付解码与计算成本。压缩没有进入最终实现。

## Nsight 诊断与边界

| 历史 trace，Llama 3.1 8B，BS 4 | 路径 | GPU kernel 时间 | CPU launch API | kernel 间隔 |
|---|---|---:|---:|---:|
| QKV | vLLM RMSNorm + AWQ-Marlin | 26.82 µs | 14.26 µs | 48.40 µs |
| QKV | 融合 N64/K4 | 26.82 µs | 7.36 µs | 0 |
| Gate-Up | vLLM RMSNorm + AWQ-Marlin | 84.90 µs | 14.80 µs | 54.18 µs |
| Gate-Up | 融合 N−BS | 87.26 µs | 7.46 µs | 0 |

这些时间分别来自 CPU API 和 GPU 时间线，可重叠，也受 profiling 开销影响。Nsight Systems 能分辨独立拷贝、launch 和 kernel 间隔；kernel 内部的 W4、scale、zero 读取没有独立的 CUDA memcpy 事件，因此使用 Nsight Compute 的 DRAM 流量及 stall 指标分析。QKV 的 N128/K16 相比 N64/K4 将 DRAM 写入从 0.44 MB 提高到 0.93 MB，同时增加可发射 warp 以及 barrier 与长延迟访存等待；这些是 kernel replay 的计数。Gate-Up BS 4 的历史 2× 预算约 67.6 µs，读取 61.82 MB 的独立 eager 对照为 73.73 µs。这解释了为何节省一个 launch 可以显著缩短层延迟，同时仍不足以在 Gate-Up 达到 2×。

## 复测口径

- 使用 `bench_llama_all_layers.py --dynamic-b --eager-pair --max-batch 4 --samples 35`，通过 `--projection`、`--dynamic-stripe-n` 选表中配置；单独测某个 BS 时加 `--batch` 和相应的 `--dynamic-split-k`。按每个 checkpoint 和配置选择新的 CSV 文件名。
- 首次编译、加载权重、打包以及十次预热在计时外。每条路径单次调用用 CUDA event 包围并等待结束，每个 sample 交替计时顺序。CUDA events 之间可能包含 CPU 提交不及时导致的 GPU 空档。PyTorch eager 用同一份 AWQ 权重离线反量化为 FP16 后做正确性参考；它在配对模式中不参与计时。vLLM 用独立 RMSNorm 与同权重的 AWQ-Marlin。
- 历史三路 benchmark 同时插入 PyTorch 和更多候选，改变了 vLLM 的计时分布。最终版本选择只使用同口径 eager 配对数据，表内汇报单层数据，不能直接转换成完整模型端到端加速比。

## 最终复测与版本选择

下表为恢复版本的正式配对复测。每行覆盖 32 个 block，延迟先按每个 block 的 35 次采样求 p50，再取 32 个 p50 的中位数。加速比和范围来自逐 block 的 vLLM p50 / fused p50，严格大于 2.0 才记为超过 2×。

| 模型 / 投影 | BS | vLLM 中位延迟 | 融合中位延迟 | 逐 block 中位加速比 | 逐 block 范围 | 超过 2× |
|---|---:|---:|---:|---:|---:|---:|
| Llama 2 QKV | 1 | 92.16 µs | 53.25 µs | 1.731× | 1.625–2.125× | 1/32 |
| Llama 2 QKV | 2 | 93.15 µs | 54.27 µs | 1.705× | 1.626–1.736× | 0/32 |
| Llama 2 QKV | 3 | 95.15 µs | 55.30 µs | 1.722× | 1.603–1.767× | 0/32 |
| Llama 2 QKV | 4 | 94.21 µs | 55.30 µs | 1.704× | 1.618–1.769× | 0/32 |
| Llama 2 Gate-Up | 1 | 130.00 µs | 82.72 µs | 1.569× | 1.498–1.588× | 0/32 |
| Llama 2 Gate-Up | 2 | 130.05 µs | 81.92 µs | 1.587× | 1.523–1.600× | 0/32 |
| Llama 2 Gate-Up | 3 | 131.07 µs | 83.97 µs | 1.561× | 1.477–1.593× | 0/32 |
| Llama 2 Gate-Up | 4 | 131.07 µs | 82.94 µs | 1.580× | 1.500–1.593× | 0/32 |
| Llama 3.1 QKV | 1 | 80.69 µs | 38.91 µs | 2.074× | 2.005–2.826× | 32/32 |
| Llama 3.1 QKV | 2 | 80.74 µs | 39.94 µs | 2.029× | 1.974–2.128× | 26/32 |
| Llama 3.1 QKV | 3 | 80.77 µs | 38.91 µs | 2.075× | 2.006–2.113× | 32/32 |
| Llama 3.1 QKV | 4 | 80.32 µs | 41.76 µs | 1.950× | 1.902–2.000× | 0/32 |
| Llama 3.1 Gate-Up | 1 | 135.17 µs | 94.21 µs | 1.435× | 1.361–1.589× | 0/32 |
| Llama 3.1 Gate-Up | 2 | 136.19 µs | 96.19 µs | 1.416× | 1.340–1.703× | 0/32 |
| Llama 3.1 Gate-Up | 3 | 134.98 µs | 98.24 µs | 1.376× | 1.316–1.426× | 0/32 |
| Llama 3.1 Gate-Up | 4 | 135.15 µs | 98.30 µs | 1.375× | 1.330–1.409× | 0/32 |

共 **91/512** 个正式复测配置超过 vLLM 2×。Llama 3.1 QKV 的 BS 1 和 BS 3 在全部 32 个 block 达标。Llama 3.1 Gate-Up 的逐 block 中位加速比为 1.38–1.43×，仍是主要差距。恢复版的 GPU 回归为 **58 项通过**。

Llama 3.1 QKV 的 BS 4 保留 N64/K4。历史同进程交替测量中，N128/K16 曾领先 0.49 µs；恢复后用同一协议复测，N64/K4 为 43.98 µs，N128/K16 为 44.03 µs，N128/K16 只在 2/32 个 block 上更快。这次交替测量的 vLLM 中位数升至 95.22 µs，与正式配对的 80.32 µs 存在会话差异，因此只用它比较两种融合调度，不用它替换表中的加速比。独立正式配对测量 N128/K16 的中位加速比为 1.925×，N64/K4 为 1.950×。综合这些测量保留 N64/K4，N128/K16 仍可显式选择。

本轮已完成最后一项归并实验、恢复与复测。后续优化已暂停。

### 历史超过 2× 的记录

| 历史记录 | 范围 | 中位加速比 | 计时口径 |
|---|---|---:|---|
| `nonl-current-eager-all-l3q.csv` | Llama 3.1 QKV，BS 1–4，各 32 block | 2.46–2.63× | 同一轮夹测 PyTorch、vLLM、预填 1 和 N−BS |
| `nonl-eager-resume-three-all.csv` | Llama 2 QKV，BS 1–4，N128/K8，各 32 block | 2.11–2.22× | 同一轮夹测多个候选 |
| `nonl-eager-empty-fast.csv` | Llama 3.1 QKV，BS 1–3，各 32 block | 2.05–2.06× | vLLM 和 N−BS 配对 |
| `nonl-qkv-restored-crossover-final.csv` | 恢复后的 Llama 3.1 QKV，BS 4，N64/K4，32 block | 2.17× | 同进程切换两种融合调度，vLLM 当轮中位数 95.22 µs |

历史超过 2× 的记录成立，但范围和基线延迟不同。例如 Llama 3.1 QKV BS 4 的历史三路以上夹测为 vLLM 103.42 µs、融合 41.98 µs，正式恢复版配对为 80.32 µs、41.76 µs。更高的历史加速比主要来自当轮 vLLM 延迟更高。也有部分历史配对的融合绝对延迟略低，例如 Llama 3.1 QKV BS 3 的平坦输入版本为 38.09 µs，恢复版为 38.91 µs；跨会话数据无法证明恢复版在每个配置都是绝对最快。版本选择的依据是当前可复现的统一配对结果及调度对照，未对所有历史源码做同会话重跑。

## Residual Add + RMSNorm + W4A16 Linear

此模式在同一 kernel 内计算 FP16 的 `z = x + residual`，在动态 B 列中使用 z，并返回投影和 z。每个 CTA 计算自己需要的 z，只有第一个 N stripe 写回，每个 K 分片写不同区间。两个输入保持原值。由于 MMA 输入为 FP16，平方和和投影使用舍入后的 z，投影存在与 vLLM 内部分步舍入不同的数值路径。

RTX 3090，关闭 CUDA Graph。每行对 32 个 block 分别做 35 次 eager 配对采样。vLLM 基线使用原地 fused add + RMSNorm，再调用 AWQ-Marlin。两条路径的输入在计时窗外重置。表中加速比为各 block 延迟比的中位数。两条路径的残差输出逐元素校验，与 PyTorch 参考投影的余弦相似度也逐项校验。

| 模型 / 投影 | BS | vLLM 中位延迟 | 单 kernel 中位延迟 | 中位加速比 | 超过 2× |
|---|---:|---:|---:|---:|---:|
| Llama 2 7B QKV | 1 | 94.21 µs | 57.34 µs | 1.643× | 0/32 |
| Llama 2 7B QKV | 2 | 94.64 µs | 58.27 µs | 1.632× | 0/32 |
| Llama 2 7B QKV | 3 | 97.10 µs | 59.33 µs | 1.638× | 0/32 |
| Llama 2 7B QKV | 4 | 96.26 µs | 58.37 µs | 1.632× | 0/32 |
| Llama 2 7B Gate-Up | 1 | 120.82 µs | 82.94 µs | 1.452× | 0/32 |
| Llama 2 7B Gate-Up | 2 | 121.71 µs | 82.69 µs | 1.472× | 0/32 |
| Llama 2 7B Gate-Up | 3 | 122.22 µs | 83.97 µs | 1.451× | 0/32 |
| Llama 2 7B Gate-Up | 4 | 122.88 µs | 83.97 µs | 1.463× | 0/32 |
| Llama 3.1 8B QKV | 1 | 79.87 µs | 40.96 µs | 1.950× | 0/32 |
| Llama 3.1 8B QKV | 2 | 79.87 µs | 41.94 µs | 1.917× | 0/32 |
| Llama 3.1 8B QKV | 3 | 79.87 µs | 42.98 µs | 1.875× | 0/32 |
| Llama 3.1 8B QKV | 4 | 79.87 µs | 45.06 µs | 1.773× | 0/32 |
| Llama 3.1 8B Gate-Up | 1 | 135.17 µs | 97.28 µs | 1.389× | 0/32 |
| Llama 3.1 8B Gate-Up | 2 | 136.19 µs | 99.33 µs | 1.371× | 0/32 |
| Llama 3.1 8B Gate-Up | 3 | 135.06 µs | 107.52 µs | 1.256× | 0/32 |
| Llama 3.1 8B Gate-Up | 4 | 135.04 µs | 107.95 µs | 1.247× | 0/32 |

0/512 个配置超过 2×。与 PyTorch 参考的最低余弦相似度为 0.99999964。

复测使用上表对应的 N tile 和自动 K 分片，在配对命令中加入 `--residual-add`。该开关用于比较有 residual 输入的子图，不包含模型首个 QKV 在无 residual 时的特殊路径。

### 同轮对照外置 Residual Add

RTX 3090，关闭 CUDA Graph。每个配置对三条路径各采 36 个样本，轮换六种执行顺序。vLLM 使用原地 fused add + RMSNorm 后接 AWQ-Marlin。外置路径使用 eager PyTorch `torch.add` 创建 FP16 残差和，再把它传给无 residual 的 N−BS kernel。单 kernel 路径直接接收两份输入。三条路径使用相同的权重与输入，计时窗口外统一恢复输入，并校验投影和 residual 输出。融合核没有变更。

每列延迟取各 block 的 p50 后再取中位数。节省时间与加速比分别按逐 block 的差值和比值取中位数。

| 模型 / 投影 | BS | vLLM | 外置 Add + N−BS | 三步融合 | 融合节省 | 相对外置 Add | 相对 vLLM |
|---|---:|---:|---:|---:|---:|---:|---:|
| Llama 2 7B QKV | 1 | 99.33 µs | 64.51 µs | 53.25 µs | 11.27 µs | 1.212× | 1.866× |
| Llama 2 7B QKV | 2 | 100.35 µs | 65.42 µs | 54.27 µs | 10.99 µs | 1.202× | 1.849× |
| Llama 2 7B QKV | 3 | 102.38 µs | 66.05 µs | 55.30 µs | 10.71 µs | 1.189× | 1.848× |
| Llama 2 7B QKV | 4 | 101.38 µs | 66.02 µs | 55.30 µs | 10.50 µs | 1.189× | 1.831× |
| Llama 2 7B Gate-Up | 1 | 124.92 µs | 89.62 µs | 77.82 µs | 11.78 µs | 1.151× | 1.599× |
| Llama 2 7B Gate-Up | 2 | 124.93 µs | 90.11 µs | 78.80 µs | 11.43 µs | 1.145× | 1.595× |
| Llama 2 7B Gate-Up | 3 | 126.88 µs | 93.00 µs | 82.86 µs | 10.17 µs | 1.123× | 1.531× |
| Llama 2 7B Gate-Up | 4 | 126.91 µs | 92.16 µs | 82.94 µs | 9.22 µs | 1.111× | 1.527× |
| Llama 3.1 8B QKV | 1 | 96.22 µs | 56.74 µs | 41.87 µs | 15.28 µs | 1.363× | 2.295× |
| Llama 3.1 8B QKV | 2 | 96.18 µs | 57.34 µs | 41.98 µs | 15.30 µs | 1.364× | 2.277× |
| Llama 3.1 8B QKV | 3 | 96.18 µs | 56.24 µs | 43.01 µs | 12.80 µs | 1.298× | 2.215× |
| Llama 3.1 8B QKV | 4 | 96.08 µs | 59.38 µs | 46.22 µs | 12.83 µs | 1.277× | 2.065× |
| Llama 3.1 8B Gate-Up | 1 | 140.29 µs | 104.96 µs | 93.18 µs | 11.79 µs | 1.126× | 1.505× |
| Llama 3.1 8B Gate-Up | 2 | 141.31 µs | 108.19 µs | 98.25 µs | 10.22 µs | 1.104× | 1.444× |
| Llama 3.1 8B Gate-Up | 3 | 139.26 µs | 110.05 µs | 106.56 µs | 3.07 µs | 1.029× | 1.305× |
| Llama 3.1 8B Gate-Up | 4 | 139.26 µs | 109.57 µs | 106.50 µs | 3.00 µs | 1.028× | 1.308× |

三步融合在 512/512 个配置中快于外置 Add。


[补充证据：RMSNorm 边界误差与统计量消融](rmsnorm-evidence/README.md)

[LayerNorm 参考、统计列实现和性能证据](layernorm-evidence/README.md)
