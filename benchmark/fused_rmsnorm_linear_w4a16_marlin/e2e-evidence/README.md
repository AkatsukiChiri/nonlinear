# Llama 3.1 8B AWQ 固定 BS 端到端验证

使用单张 RTX 3090、vLLM 0.8.5 V0、FP16、FlashAttention 和 AWQ-Marlin。
同一个模型实例在原生 vLLM 与融合 decoder 之间切换。两边使用同一 checkpoint、
请求、采样和 KV cache 配置，没有 CUDA Graph、chunked prefill、prefix cache、
推测解码或异步输出处理。原生方法在基线测量前恢复。

## 接入范围

- `FixedBatchLlamaDecode` 在模型加载后为指定 BS 重排每层 QKV 和 Gate-Up。
  布局本身依赖 BS，adapter 实例只绑定一个 BS。接口接受 1–4，正式结果为 4。
  所有请求同一轮加入、同步 decode，固定生成长度，关闭 EOS 提前结束。
  混合 prefill/decode 或 decode token 数偏离固定 BS 时立即报错。
- 纯 prefill 调用原生 decoder。纯 decode 时，首个 block 的 QKV 调用无
  residual 的融合路径，并把 embedding 作为残差流；后续 QKV 和所有 Gate-Up
  使用三步融合。每步仍由 vLLM 执行 RoPE、attention、KV cache、O/down 投影、
  MLP 激活、最终 norm、LM head 和采样。
- 每个融合投影持有自己的 workspace 和 locks。首次融合 decode 绑定 CUDA
  stream，后续拒绝其他 stream。运行中的并发融合 forward 会被拒绝。原生
  vLLM engine 也由同一个调用方串行驱动。依靠同 stream 的提交顺序复用
  scratch，无需在 decoder 层间增加显式同步。
- 原型保留原生权重供 prefill 和基线使用。BS=4 额外持有约 **2.32 GiB**
  打包权重和元数据，以及 **141.8 MiB** scratch 和锁（含按多分片预留、
  实际单分片路径跳过的容量）。

## 实测结果

正式运行观察到融合模式下 12 个原生 prefill 步、372 个融合 decode 步。
372 步均走过首层无 residual 的 QKV。真实激活来自首个融合 decode 步，
32 层 × 2 个投影。用同一份实际激活、residual 和权重计算原生 vLLM
参考，逐层比较，避免把上游差异算作单个融合核的误差。

| 真实激活对照 | 最大绝对误差 | 最大逐层 RMSE | 残差最大绝对误差 |
|---|---:|---:|---:|
| 首层 QKV，无 residual | 0.0078125 | 0.000333 | 0 |
| 全部 QKV | 0.015625 | 0.000415 | 0 |
| 全部 Gate-Up | 0.0078125 | 0.000408 | 0 |

- **生成**：4 个 128-token WikiText-2 提示，各贪心生成 32 个 token。
  所有生成 token ID 全序列一致。124 条同历史 decode logits 行的
  平均绝对误差为 **0.00282**，RMSE **0.00385**，最大绝对误差 **0.06445**。
- **质量**：WikiText-2 raw test 的 16 段固定文本，128 token 上下文、
  每段 31 个 decode 位置参与评分。对同一真实 token 历史 teacher forcing，
  排除 prefill 所预测的第一个续写 token。496 个 decode token 的 NLL
  为 **2.479395 → 2.479331**，PPL **11.93404 → 11.93328**，
  未强制前的 top-1 一致 **495/496**。这是固定上下文的小样本质量检查。
- [逐层误差、生成内容及逐批质量指标](llama31-awq-bs4.json)包括相对误差。
  近零参考容易放大最大相对误差，例如四组 teacher-forced logits 最大值约
  29.67（分母门槛 1e−3），因此同时保留绝对误差和 RMSE。

| 完整模型计时 | 原生 vLLM | 融合接入 | 加速 |
|---|---:|---:|---:|
| Decode 步 p50 | 19.39 ms | 16.47 ms | 1.18× |
| 请求批次总时间 p50 | 723.97 ms | 632.24 ms | 1.15× |
| Prefill 步 p50 | 119.57 ms | 119.38 ms | 约 1.00× |

每边预热一次，然后交替执行 6 轮，每轮 4 条 128-token 输入、
32-token 输出。Decode 汇总每边 186 步。计时为同步后的 engine.step
主机墙钟时间，请求批次总时间从已 token 化的请求入队计到最后同步和
结果收集。含 vLLM 调度与输出处理，排除模型加载、打包和 tokenizer。
诊断 observer、logits recorder 与 teacher forcing 只在正确性阶段启用。

## 复现

从仓库根目录运行。模型见 [快照的 checkpoint 元数据指纹](../snapshots/2026-11-27/checkpoint-metadata.sha256)。
准备 WikiText-2 raw test 前 256 行 UTF-8 文本，每行按原顺序以换行连接，
末尾不追加换行。测量输入文件 SHA-256 为
`1b4b60048d742d019d082eca9ab320ba5aef0b849ee8f419eea95a2cf09abbda`。
程序接收文本文件，不依赖 Arrow 或 datasets 包。

```bash
CUDA_VISIBLE_DEVICES=0 HF_HUB_OFFLINE=1 conda run -n nonl --no-capture-output python -m \
  benchmark.fused_rmsnorm_linear_w4a16_marlin.bench_llama_e2e \
  --model /path/to/Meta-Llama-3.1-8B-Instruct-AWQ-INT4 \
  --corpus-text /path/to/wikitext2-test-first256.txt \
  --batch 4 --prompt-length 128 --tokens 32 --groups 4 --repeats 6 \
  --output /tmp/llama31-e2e-new.json
```

[source.sha256](source.sha256)记录测试所用的接入、benchmark 和核心源码指纹。

GPU 回归结果为 **87 passed, 4 xfailed**。新增测试检查固定 BS、混合批次、
同 stream 复用、跨 stream 拒绝和基线恢复。4 个 xfail 来自既有 FP16 溢出测试。
