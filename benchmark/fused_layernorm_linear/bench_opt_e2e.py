"""Measure OPT W4A4 and W8A8 native and fused decode without CUDA Graph."""

from benchmark.fused_rmsnorm_linear_w4a4.bench_llama_e2e import main
from models.fused_layernorm_linear.opt_vllm import VllmOPTDecode


if __name__ == "__main__":
    main(VllmOPTDecode, description=__doc__)
