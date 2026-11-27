# 当前实现与测量口径

当前性能主线是 W4A16 N−BS Marlin。从 FP16 输入 `[Batch, HiddenDim]` 或
`[Batch, 1, HiddenDim]` 计算输出，保持输入秩。设置 `dynamic_batch=BS` 启用
动态 B 列，支持 BS 1–8。RTX 3090 的调度及已归档测量覆盖 BS 1–4。

- 两步主线调用 `layer(x)`，单 kernel 完成 RMSNorm 和 Linear。
- 三步主线调用 `layer(x, residual)`，单 kernel 返回投影和 FP16 残差和。
  两个输入形状、dtype 和设备一致，且连续。kernel 内使用舍入后的 FP16
  残差和生成动态 B 列，输入保持原值。
- 构造时省略 `dynamic_batch` 会走平方行和全 1 列的历史实现，保留作历史对照。
  [早期基线说明](snapshots/2026-11-27/LEGACY_BASELINE.md)
- 单层基线为 vLLM AWQ-Marlin 前接 RMSNorm 或 fused Add + RMSNorm。
  三步测试同时纳入外置 PyTorch Add 后接无 residual 的 N−BS。

[可复现快照](snapshots/2026-11-27/README.md)保存源码标识、命令、环境和原始
CSV。[优化报告](OPTIMIZATION_REPORT.md)汇总逐模型、投影和 BS 的结果。
