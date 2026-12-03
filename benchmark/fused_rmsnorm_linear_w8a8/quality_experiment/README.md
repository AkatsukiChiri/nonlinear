# W8A8 decode 精度对照

单张 RTX 3090，Llama 3.1 8B Instruct W8A8，vLLM 0.8.5 V0，
FP16 激活与 KV cache，CUDA Graph 关闭。三路共用同一个 engine，
每个窗口的 prefill logits 均逐位相同。WikiText-2 raw test 前 256 个
文本条目共 16,938 个 token，从中等间距取 64 个互不重叠的窗口。
固定 BS=4，每个窗口含 128 token prompt 和 32 token 续写。
Teacher forcing 使用相同的语料续写，排除 prefill 预测的首个续写
token，共计 1,984 个 decode 评分位置。PPL 为所有位置平均 NLL
的指数。

| 路径 | Decode 实现 | 平均 NLL | PPL |
|---|---|---:|---:|
| ① 在线融合单 kernel | Residual Add、在线 Quant、INT8 点积及 RMS 平方和、尺度恢复 | 2.231901 | 9.317565 |
| ② 显式在线 QDQ | Residual Add、同规则在线 Quant、FP32 Dequant、FP32 RMSNorm 和 Linear | 2.231794 | 9.316567 |
| ③ 原生 vLLM W8A8 | 原始 checkpoint 的正常 Residual Add、RMSNorm、在线 Quant 和 CUTLASS Linear | 2.228011 | 9.281389 |

① 和 ② 的 QKV、Gate/Up 共用折叠 gamma 后的 INT8 权重码值和权重
scale。② 在显式反量化时使用 FP32，并以原始 epsilon 计算 RMSNorm，
Linear 的点积在 FP32 中完成，关闭 TF32，最终投影才转换成 FP16。
③ 使用原始 checkpoint 的权重和激活量化规则。因此 ② 对 ③ 的差
异包含量化顺序、gamma 折叠后的权重重数量化及激活量化细节。

| 同历史 logits 对照 | 平均绝对误差 | RMSE | 最大绝对误差 | Top-1 一致率 | PPL 差 |
|---|---:|---:|---:|---:|---:|
| ① − ② | 0.25410 | 0.32949 | 4.61298 | 92.09%（1,827 / 1,984） | +0.000998 |
| ② − ③ | 0.23326 | 0.30468 | 4.56348 | 93.60%（1,857 / 1,984） | +0.035177 |
| ① − ③ | 0.23252 | 0.30371 | 6.17969 | 93.90%（1,863 / 1,984） | +0.036176 |

① 相对②的 PPL 上升 0.0107%，相对③上升 0.3898%。末端 logits 和
top-1 显示逐位置差异，PPL 则反映语料目标 token 的平均负对数概率。
[正式结果与逐 token NLL](results.json)

## 真实激活同输入审计

另取 4 个相同协议的窗口，检查首个 decode 步的 32 层 × 2 个投影。
向①和②提供相同的输入和 residual 后，激活量化码值、scale、INT32
点积和平方和的差异数均为 0。4,456,448 个 FP16 投影元素中有 4,428
个出现舍入差异，最大绝对误差为 0.00390625，最大的单投影 RMSE
为 0.00003092。在各自独立传播的路径中，首层 QKV 输入完全相同，
末层 QKV 输入最大绝对差为 0.5078125。审计支持局部数学等效，同时
显示多层推理中的数值差异可以累积。[64 个投影的审计明细](projection_audit.json)

## 复现

从仓库根目录运行。语料是 WikiText-2 raw test 前 256 个文本条目，
以换行连接且不额外加末尾换行。SHA-256 为
`1b4b60048d742d019d082eca9ab320ba5aef0b849ee8f419eea95a2cf09abbda`。
结果文件使用新路径，避免覆盖现有测量。

```bash
export CUDA_VISIBLE_DEVICES=0 HF_HUB_OFFLINE=1
export CUDA_HOME=/home/mashaobo/local_envs/cuda-12.4
export CC=/home/mashaobo/local_envs/gcc-11/bin/gcc
export CXX=/home/mashaobo/local_envs/gcc-11/bin/g++
export TORCH_CUDA_ARCH_LIST=8.6 MAX_JOBS=2
conda run -n nonl --no-capture-output python -m \
  benchmark.fused_rmsnorm_linear_w8a8.quality_experiment.evaluate \
  --model /home/mashaobo/models/Meta-Llama-3.1-8B-Instruct-W8A8 \
  --corpus-text /tmp/nonl-wikitext2-test-first256.txt \
  --batch 4 --groups 16 --prompt-length 128 --tokens 32 \
  --output /tmp/nonlinear-w8-quality-repeat.json
```

同输入审计使用 `--groups 1 --tokens 5 --audit`。项目 GPU 回归
共 333 项通过，5 项预期失败。

## 浮点舍入归因

在正式的 64 个窗口上加跑一条控制路径。它用②的 PyTorch residual
add 和在线量化产生 INT8 码值及 scale，再调用预量化入口完成
整数 MMA 和输出恢复。它与①共享已折叠的权重，二者的完整 logits
对照用于检验显式加法和在线量化这两步。

每组的第一个 decode 步额外用真实激活做同输入投影审计。
PyTorch 独立计算 INT32 点积和平方和，然后用 FP64 计算
`D * s_w / sqrt(S / K + eps / s_x²)`，最后转成 FP16。
对照记录①、②和 FP64 参考之间的 FP16 ULP 距离。

控制路径和①在全部 1,984 个评分位置的 254,459,904 个 logits 上
逐位相同，NLL 和 PPL 差都为 0。原三路的 NLL 和 PPL 也完全复现。
16 组共核验 1,024 个同输入投影，激活 INT8 码值、scale、INT32
点积和平方和的差异数均为 0。①和②的 71,303,168 个 FP16 投影
元素中，69,278 个相异，其中 1,459 个相差超过 1 ULP。
①相对 FP64 参考最多差 1 ULP，②最多差 14 ULP。①和②最大的
单投影 RMSE 是 0.00005228，最大绝对差为 0.0078125。
这些对照将测得的差异定位到显式 FP32 反量化、RMSNorm、
浮点点积及最终 FP16 舍入，与整数投影及输出恢复之间的数值路径。
[控制实验与逐组审计](rounding_control.json)

使用上面的正式复现命令，保留 `--groups 16 --tokens 32` 并加上
`--audit --rounding-control`，将输出写到一个新的 JSON 文件。
