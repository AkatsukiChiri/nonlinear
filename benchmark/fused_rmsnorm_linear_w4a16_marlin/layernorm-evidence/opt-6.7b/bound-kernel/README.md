# OPT-6.7B 独立 LayerNorm 预绑定 CUDA kernel

按 dtype 在准备阶段选择对齐与非对齐的两个 kernel 地址。每次仍从
当前 tensor 取数据指针，检查其地址对齐，再分配新的输出并提交到当前
CUDA stream。CUDA kernel 的 256 线程、FP32 两遍方差以及 affine
计算保持相同。地址和 CTA 尺寸的声明由 host/device 共用。

RTX 3090、FP16、K4096、BS=1–4、seq=1。三轮配对使用同一组
输入和参数，交替测 250 次 eager，再单独测 64 次串行调用的
Graph replay。以直接 Runtime 提交的上一版为控制：
BS=1 eager 的三轮差值为 −0.928、−0.144、0 µs，Graph 差值
在 0.003 µs 内。新增正确性用例在非默认 stream 使用同一计划
处理两个不同输入，检查两个输出的地址和数值。

[配对第 1 轮](paired-1.csv) · [第 2 轮](paired-2.csv) ·
[第 3 轮](paired-3.csv) · [配对脚本](compare_bound_kernel.py) ·
[保留补丁](bound-kernel.patch)

## 关闭 CUDA Graph 的独立进程复测

每轮在同一张 RTX 3090 上交替测量 vLLM OPT 使用的 PyTorch
`nn.LayerNorm` 和准备好的 CUDA 算子。前五轮每个路径采 200 次，
追加三轮每个路径采 350 次。延迟取 CUDA event 区间中位数，各轮分别计算加速比。

| BS | 优化版 p50（µs，八轮） | 前五轮加速 | 追加三轮加速 | 达到 2× |
|---:|---:|---:|---:|---:|
| 1 | 16.38–21.50 | 2.000–2.111× | 2.048–2.118× | 8/8 |
| 2 | 19.87–34.50 | 2.062–2.169× | 2.130–2.179× | 8/8 |
| 3 | 19.84–30.22 | 1.894–2.167× | 2.131–2.179× | 7/8 |
| 4 | 19.62–26.26 | 2.057–2.176× | 2.119–2.197× | 8/8 |

BS=3 第五轮为 57.248 → 30.224 µs，低于 2×。保留该轮数据。
全量 GPU 回归为 245 项通过、5 项预期失败。

- [前五轮 1](final-1.csv) · [2](final-2.csv) · [3](final-3.csv) ·
  [4](final-4.csv) · [5](final-5.csv)
- [追加三轮 1](standalone-1.csv) · [2](standalone-2.csv) ·
  [3](standalone-3.csv)
- [回归日志](final-tests.log) · [源码校验值](sources.txt)
