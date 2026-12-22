# Decode 单独计时

RTX 3090，BS=1，CUDA Graph 关闭，Llama-3-8B 与 OPT-6.7B。每次先建立长度为 512 的 KV cache 并取得起始 token，同步后开始计时。计时范围为 256 次单 token 前向、贪心选择和最终结果回传。写缓存位置从 512 到 767，每步读到当前位置。模型加载、权重打包、建立初始缓存均在计时范围外。

## 解读 decode.xlsx

- 串行实测在各段边界等待当前 CUDA stream 完成，使用 CPU 单调时钟，包含 Python 调用、CUDA 提交、等待和同步开销。每种精度预热一次，再测三轮。表中取总耗时中位数对应的完整一轮。分项占比的分母是该轮所有计时区间之和。外层计时另含首尾计时操作，差值小于 1 ms。
- 等成本模拟用上面三种精度各三轮的九个观测值，分别取 Norm、Softmax 和 Others 的中位数。Quant 取两种低比特六个观测值的中位数，FP16 为零。Linear 分精度各取三轮中位数。五项相加得到串行模拟总耗时。相同的分项是建模假设。该口径适合做等成本比较，包含同步开销。
- 异步实测只在 decode 计时窗口前后同步。一次预热后测五轮，报告墙钟中位数。判断实际加速请用这一组。CPU 和 GPU 工作可重叠，无法直接套用串行分项占比。
- 相对加速比均以同口径、同模型的 FP16 为基准。每个模型在每种调度模式下的三种精度使用同一张卡。不同调度模式使用不同的 RTX 3090。

## 算子边界

- Linear 包含合并的 QKV、attention 输出投影、MLP 两次投影，以及 FP16 输出头。Llama 合并 Gate 和 Up。低比特 GEMV 读取打包权重，INT4 拆包到字节后使用 DP4A，INT32 累加，融合输出反量化与可选 bias。权重逐输出通道对称量化。
- Quant 为在线逐 token 动态对称量化与打包，每层四次。两种低比特执行相同的最大绝对值归约，分别写入 INT8 和打包 INT4。
- Norm 包含每层两次和末尾一次，共 16,640 次。Llama 使用原始 eager RMSNorm，OPT 使用 FP32 基本算子分解的 LayerNorm。未融合 Norm。
- Softmax 使用 FP32 并转回 FP16。Others 包含嵌入、位置计算、缓存读写、注意力矩阵乘、激活、残差、采样和回传。
- 这是延迟实验。权重未经精度校准，不评估生成质量，低比特输出可能退化或重复。

## 复现

在仓库根目录运行 `bash benchmark/inference_breakdown/matched_off/run.sh`。该脚本用 nonl 环境和四张独立的 RTX 3090，先编译并验证投影，再分别测量。GPU 0、1 对应 Llama、OPT 异步，GPU 2、3 对应 Llama、OPT 串行。模型路径见 run.py，沿用 norm_ablation 中保存的两组输入 token。依赖本机 QuaRot 构建，源码摘要在 JSON 中。

`serial_*.json` 保存串行各轮计时和调用次数，其他 JSON 保存异步各轮计时。只重建 Excel 可在仓库根目录执行 `PYTHONPATH="$PWD" conda run -n nonl --no-capture-output python benchmark/inference_breakdown/matched_off/report.py`。
