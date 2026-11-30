"""Capture the warmed OPT-6.7B FC1 split-K=16 baseline and fusion."""

import torch

from benchmark.fused_rmsnorm_linear_w4a16_marlin.bench_layernorm import make_paths


@torch.inference_mode()
def main() -> None:
    paths = make_paths(16384, 256, 4, 16, True, prepared=True)
    names = ("torch_ln_marlin", "ln_tensor_core")
    for name in names:
        for _ in range(20):
            paths[name]()
    torch.cuda.synchronize()
    torch.cuda.cudart().cudaProfilerStart()
    for sample in range(24):
        for name in names[::1 if sample % 2 == 0 else -1]:
            with torch.cuda.nvtx.range(name):
                paths[name]()
            torch.cuda.synchronize()
    torch.cuda.cudart().cudaProfilerStop()


if __name__ == "__main__":
    main()
