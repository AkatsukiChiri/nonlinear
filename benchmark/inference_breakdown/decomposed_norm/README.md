# Llama 3 8B 和 OPT 6.7B 基础张量运算 Norm 基线

[论文用矢量 PDF](breakdown.pdf) · [原版 PNG](breakdown.png) · [实验表格](results.md) · [逐请求数据](results.json) · [原生 LayerNorm 对照](../packed_int4/results.md)

OPT 的 65 个 LayerNorm 都在 FP32 下依次完成均值、中心化、方差、倒平方根和仿射变换，输出转回输入 dtype。权重、偏置和 epsilon 来自原 checkpoint。基础张量运算各自通过 PyTorch CUDA 执行。Llama 3 的 Hugging Face RMSNorm 已按基础运算展开，图中沿用上一轮的 Llama FP16 和 W4A4 追踪。

OPT 两组使用相同的 OPT-6.7B checkpoint、RTX 3090 和输入 token IDs。Batch size 1，128 个输入 token，32 个输出 token，三次预热，十次无追踪请求和八次有追踪请求。W4A4 沿用 QuaRot packed INT4 和 Q/K/V 激活量化复用。Linear 包含融合在 GEMM 内的反量化。

两组 OPT 追踪分别记录了 16,640 次 Norm 调用和零次专用 LayerNorm kernel。每种精度的 32 个 greedy 输出 token 都与对应的原生 LayerNorm 对照一致。

饼图采用完整生成请求的墙钟开销。GPU 活跃时按发起活动的类别归因，GPU 空闲时采用 CPU 算子标记。表中单列无追踪请求 p50。 [完整计时口径与 QuaRot 设置](../packed_int4/README.md)

## 复现

使用原生 LayerNorm 对照实验的复现命令，在运行器参数中加入 `--decompose-opt-layer-norm`，在 `nsys profile` 参数中加入 `--cuda-flush-interval=60000`。把分析输出目录设为 `benchmark/inference_breakdown/decomposed_norm`。可以从本目录的 `results.json` 恢复测量使用的 token IDs。

本版的[推理计时](../run.py)、[基础算子 LayerNorm](../normalization.py)、[W4A4 接入](../packed.py)和[时间线归因](../report.py)保存在同一目录树。另存了[QuaRot kernel 源码改动](quarot-kernels.diff)。在 QuaRot 基础提交 `5008669b08c1f11f9b64d52d16fddd47ca754c5a` 的干净副本上初始化 CUTLASS 子模块（提交 `ffa34e70756b0bc744e1dfcc115b5a991a68f132`），再运行 `git apply /path/to/nonlinear/benchmark/inference_breakdown/decomposed_norm/quarot-kernels.diff`，即可恢复本次编译的源码。从仓库根目录运行 `sha256sum -c benchmark/inference_breakdown/decomposed_norm/SHA256SUMS` 可检验已保存的数据、代码与 PDF。

### 重新生成论文图

绘图脚本读取保存的 JSON。此次使用 Matplotlib 3.10.8 和 Arial，导出页面大小为 4.65 × 3.70 英寸，字体嵌入 PDF。

```bash
figure_dir=benchmark/inference_breakdown/decomposed_norm
MPLBACKEND=Agg conda run -n nonl --no-capture-output python -m \
  benchmark.inference_breakdown.decomposed_norm.plot_paper \
  "$figure_dir/results.json" "$figure_dir/breakdown.pdf"
```

本机的 `nonl` 从已安装的 Python 3.10 Matplotlib 路径读取依赖，绘图执行时设置了 `PYTHONPATH=$HOME/miniconda3/envs/bitdecode/lib/python3.10/site-packages`。
