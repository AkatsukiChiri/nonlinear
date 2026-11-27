# 2026-11-27 可复现快照

[当前实现](../../CURRENT_STATUS.md) · [优化报告](../../OPTIMIZATION_REPORT.md)

源码位于包含本快照的 Git 提交。仓库根目录运行
`sha256sum -c benchmark/fused_rmsnorm_linear_w4a16_marlin/snapshots/2026-11-27/source.sha256`
可核对 CUDA、binding、Python、测试及 benchmark 文件。
[基线提交](base-revision.txt)记录快照整理前的 HEAD。

| 原始数据 | 范围 | 证据来源 |
|---|---|---|
| [rmsnorm-linear](rmsnorm-linear/) | 两步主线与 vLLM 配对，512 行，另有 QKV BS 4 的 32 行 N128/K16 对照 | 加入 residual 支持前的恢复版，35 样本 |
| [residual-three-path](residual-three-path/) | 三步主线、外置 Add + 两步主线、vLLM 同轮，512 行 | 当前 benchmark，36 样本 |
| [residual-two-path](residual-two-path/) | 三步主线与 vLLM 的先前双路径对照，512 行 | 历史 benchmark，35 样本；当前同名参数已改为三路径 |

CSV 保留采集时的原始字段及数值。GPU events 计时，关闭 CUDA Graph。三套数据
覆盖两个模型各 32 个 block 的 QKV、Gate-Up、BS 1–4。可在本目录运行
`sha256sum -c results.sha256` 校验 CSV。旧双路径原命令与当前三路相同，
但为 `--samples 35`，且当时的 `--residual-add` 只运行两条路径。旧双路径
和加入 residual 前的源码指纹没有在采集时记录，归档的源码校验针对当前快照。

## 复现当前两步和三步主线测试

从仓库根目录运行。使用 `nonl` 环境，按需设置 `CUDA_HOME` 和
`CUDA_VISIBLE_DEVICES`，第三个参数指定一个新的输出目录。

```bash
bash benchmark/fused_rmsnorm_linear_w4a16_marlin/snapshots/2026-11-27/reproduce.sh \
  /path/to/llama2-7b-hf /path/to/Meta-Llama-3.1-8B-Instruct-AWQ-INT4 \
  /path/to/new-results
```

Llama 2 从 Hugging Face FP16 checkpoint 现场生成 group-128 AWQ 布局的 W4
权重，Llama 3.1 使用现成 AWQ checkpoint。权重另行准备。
[checkpoint 指纹](checkpoint-metadata.sha256)覆盖配置和分片索引。
[环境记录](environment.txt)和 [GPU 信息](gpu.csv)采集于快照整理时。
快照源码经 `conda run -n nonl --no-capture-output pytest -q test/`
在 RTX 3090 上验证，62 项通过。
