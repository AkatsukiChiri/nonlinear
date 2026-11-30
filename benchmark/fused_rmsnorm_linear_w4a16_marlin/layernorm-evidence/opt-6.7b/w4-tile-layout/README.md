# OPT-6.7B 的 W4 主循环与 tile 布局

使用 RTX 3090、FP16、合成 group-128 AWQ W4 权重、Linear bias，
BS=1–4、seq=1。QKV 和 FC1 的 K 都为 4096，N 分别为 12288 和
16384。每次对照在同进程内测同一组权重值和激活，轮内交替采 250
次 eager，另测 32 次串行调用组成的 Graph。表内为候选相对主线的
eager p50 差值（候选减主线），覆盖各 batch 的三轮。

| 候选 | QKV 差值（µs） | FC1 差值（µs） | 原始数据 |
|---|---:|---:|---|
| N256，128 线程 | +1.95 至 +3.33 | +2.05 至 +4.13 | [CTA 线程数](tile-threads-k16.csv) |
| N256，512 线程 | +4.27 至 +10.30 | +8.03 至 +12.29 | [CTA 线程数](tile-threads-k16.csv) |
| warp 直接从激活构造 A fragment | +10.24 至 +12.34 | +13.31 至 +16.38 | [寄存器激活](register-activation.csv) |
| 12 个不等长 K 分片 | +1.02 至 +3.38 | +1.02 至 +4.59 | [分片](split12.csv) |
| W4 的两个 N8 fragment 交错 | −1.02 至 +0.06 | −1.02 至 +0.83 | [交错权重](interleaved-w4.csv) |
| 默认 L2 策略 | +3.58 至 +5.12 | +3.30 至 +6.03 | [权重复制](weight-copies.csv) |
| 取消尾部复制谓词 | −1.02 至 +1.02 | −0.80 至 +0.91 | [权重复制](weight-copies.csv) |
| N512，256 线程 | +3.09 至 +5.92 | +5.12 至 +7.17 | [更宽的 tile](stripe512.csv) |

这些候选通过数值对照。分片试验在 128 元素的 AWQ group 边界
切分，12 分片的 partial 空间减少四分之一。寄存器激活候选省
去 K 循环中发布 A tile 的屏障，同时让多个 warp 重读输入及
gamma。交错候选只改变 W4 的字节排列，每 lane 一次读取两个
N8 fragment，QKV 的 Graph 节省 0.13–0.92 µs，FC1 的 eager
没有稳定改善。上述候选均保留为试验，使用原有 W4 格式和主线
的 L2 evict-first 策略。

[对照脚本](compare_opt.py) · [控制组源码校验值](control-sources.txt)

在 BS=1–2 使用编译期 batch 后，FC1 eager 基本持平，QKV
只有 BS=2 的一轮省约 1.02 µs。将同一 CTA 的四个 K64 记录连续
存放后，FC1 的 BS=1–2 变化混合，BS=3–4 的 Graph 省 0.42–0.58 µs，
eager 改善至多 0.85 µs。这两个候选继续留在试验记录中。
[固定 batch](fixed-batch.csv) · [连续 K 记录](split-local-w4.csv)

在共享内存对激活和 gamma 双缓冲后，等待下一块权重的 CTA 屏障
也一起发布下一块激活，少一次循环内的同步。输出逐元素一致。该
候选的 QKV eager 慢 0.06–1.81 µs，FC1 慢 0–2.00 µs，保留
单缓冲激活。 [配对数据](double-buffer-a.csv) ·
[候选补丁](double-buffer-a.patch)

## FC1 的实测权重读取预算

探针读取融合算子实际使用的全部 W4 权重，并经 XOR 校验检查字节
覆盖。OPT QKV 和 FC1 都启用 Linear bias。FC1 在 GPU 1 独立启动
三次，每个 BS 分别取同轮 vLLM 基线的一半。

| BS | 达到 2× 的 eager 上限（µs） | stripe 读取 eager（µs） | 同轮差额（µs） | 当前融合超出上限（µs） |
|---:|---:|---:|---:|---:|
| 1 | 54.77–55.30 | 52.22 | 2.54–3.07 | 6.14–6.67 |
| 2 | 54.24–55.30 | 53.17–53.25 | 0.99–2.05 | 4.10–5.15 |
| 3 | 54.17–55.30 | 53.25–54.14 | 0.92–2.05 | 5.12–6.25 |
| 4 | 54.27–55.30 | 53.71–54.24 | 0.56–1.55 | 6.14–7.17 |

Nsight Compute 在另一张 RTX 3090 单独采集 BS=1 的两个探针节点。
连续读取节点测得 34.08 MB DRAM read、89.45% 峰值带宽，
stripe 读取为 33.51 MB、90.53%。表中的探针时延包含提交和少量
校验写回，只作为当前硬件与测试口径下的带宽参照。
QKV 同样采样一轮，四个 BS 的 2× 上限与对应 stripe 读取之间
还剩约 9.94–10.24 µs。

[FC1 第 1 轮](read-budget-fc1-1.csv) · [第 2 轮](read-budget-fc1-2.csv) ·
[第 3 轮](read-budget-fc1-3.csv) · [QKV](read-budget-qkv.csv) ·
[NCU](ncu-fc1-weight-read.csv) · [探针源码校验值](read-probe-sources.txt)

从仓库根目录可用以下命令复测，QKV 将 `opt-fc1` 改为 `opt-qkv`。

```bash
CUDA_VISIBLE_DEVICES=1 PYTHONPATH=. conda run -n nonl --no-capture-output python \
  benchmark/fused_rmsnorm_linear_w4a16_marlin/layernorm-evidence/weight-read-budget/bench_read_weights.py \
  --projection opt-fc1 --csv /tmp/opt-fc1-read-budget.csv
```
