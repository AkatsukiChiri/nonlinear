"""OPT-6.7B standalone LayerNorm latency at hidden size 4096."""

import argparse
import csv
import importlib.util
from functools import partial
from pathlib import Path

import torch
from torch import nn

from benchmark.fused_rmsnorm_linear_w4a16_marlin.bench_layernorm import measure_graph
from benchmark.fused_rmsnorm_linear_w4a16_marlin.bench_rmsnorm_ablation import (
    measure_eager,
    measure_gpu,
)
from layers.layernorm import prepare_layernorm


@torch.inference_mode()
def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--csv", type=Path, required=True)
    parser.add_argument("--control", type=Path)
    parser.add_argument("--samples", type=int, default=200)
    parser.add_argument("--graph-repeats", type=int, default=0)
    args = parser.parse_args()
    control = None
    if args.control is not None:
        spec = importlib.util.spec_from_file_location(args.control.stem, args.control)
        assert spec is not None and spec.loader is not None
        control = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(control)
    torch.manual_seed(67)
    with args.csv.open("x", newline="") as file:
        writer = csv.writer(file)
        writer.writerow((
            "batch", "path", "eager_p50_us", "gpu_kernel_mean_us",
            "kernels_per_call", "graph_p50_us_per_call",
        ))
        for batch in (1, 2, 3, 4):
            # vLLM OPT instantiates nn.LayerNorm with PyTorch's default epsilon.
            module = nn.LayerNorm(4096, device="cuda", dtype=torch.float16).eval()
            module.weight.uniform_(0.5, 1.5)
            module.bias.normal_(std=0.05)
            x = torch.randn(batch, 4096, device="cuda", dtype=torch.float16)
            prepared = prepare_layernorm(module.weight, module.bias, module.eps)
            paths = {
                "vllm_opt_layernorm": partial(module, x),
                "prepared_cuda": partial(prepared, x),
            }
            if control is not None:
                paths["control_cuda"] = partial(
                    control.prepare_layernorm(module.weight, module.bias, module.eps), x,
                )
            torch.testing.assert_close(
                paths["prepared_cuda"](), paths["vllm_opt_layernorm"](), atol=1e-3, rtol=1e-3,
            )
            eager = measure_eager(paths, args.samples)
            graph = measure_graph(paths, args.samples, args.graph_repeats) if args.graph_repeats else {}
            for name, call in paths.items():
                gpu_us, count = measure_gpu(call, 40)
                writer.writerow((batch, name, eager[name], gpu_us, count, graph.get(name)))
            file.flush()


if __name__ == "__main__":
    main()
