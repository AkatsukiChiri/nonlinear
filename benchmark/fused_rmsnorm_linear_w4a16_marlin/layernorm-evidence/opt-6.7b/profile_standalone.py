"""Capture BS=1 OPT LayerNorm eager launch boundaries with Nsight Systems."""

from functools import partial

import torch
from torch import nn

from layers.layernorm import prepare_layernorm


@torch.inference_mode()
def main() -> None:
    module = nn.LayerNorm(4096, device="cuda", dtype=torch.float16).eval()
    x = torch.randn(1, 4096, device="cuda", dtype=torch.float16)
    prepared = prepare_layernorm(module.weight, module.bias, module.eps)
    paths = {"vllm_opt_layernorm": partial(module, x), "prepared_cuda": partial(prepared, x)}
    start = torch.cuda.Event(enable_timing=True)
    end = torch.cuda.Event(enable_timing=True)
    for call in paths.values():
        for _ in range(20):
            start.record()
            call()
            end.record()
            end.synchronize()

    torch.cuda.cudart().cudaProfilerStart()
    for _ in range(30):
        for name, call in paths.items():
            with torch.cuda.nvtx.range(name):
                start.record()
                call()
                end.record()
                end.synchronize()
    torch.cuda.cudart().cudaProfilerStop()


if __name__ == "__main__":
    main()
