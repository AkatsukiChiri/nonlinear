"""Capture a single Gate-Up Graph node from an explicitly selected extension."""

import importlib.util
from pathlib import Path
import sys

import torch

from benchmark.fused_rmsnorm_linear_w4a16_marlin.bench_layernorm import make_paths
from layers.fused_rmsnorm_linear_w4a16_marlin import cuda


def main() -> None:
    path = Path(sys.argv[1])
    stripe, split = map(int, sys.argv[2:4])
    specification = importlib.util.spec_from_file_location(path.stem, path)
    assert specification is not None and specification.loader is not None
    module = importlib.util.module_from_spec(specification)
    specification.loader.exec_module(module)
    cuda._EXTENSION = module
    with torch.inference_mode():
        torch.manual_seed(17)
        call = make_paths(28672, stripe, 4, split, False, prepared=True)["ln_stable"]
        expected = call()
        torch.cuda.synchronize()
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph):
            output = call()
        graph.replay()
        torch.cuda.synchronize()
        torch.testing.assert_close(output, expected, atol=0, rtol=0)
        torch.cuda.cudart().cudaProfilerStart()
        graph.replay()
        torch.cuda.synchronize()
        torch.cuda.cudart().cudaProfilerStop()


if __name__ == "__main__":
    main()
