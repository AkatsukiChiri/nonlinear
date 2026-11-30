"""Profile a single prepared N256/K2 Gate-Up LayerNorm Graph node."""

import torch

from benchmark.fused_rmsnorm_linear_w4a16_marlin.bench_layernorm import make_paths


def main() -> None:
    with torch.inference_mode():
        torch.manual_seed(17)
        path = make_paths(28672, 256, 4, 2, False, prepared=True)["ln_stable"]
        expected = path()
        torch.cuda.synchronize()
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph):
            output = path()
        graph.replay()
        torch.cuda.synchronize()
        torch.testing.assert_close(output, expected, atol=0, rtol=0)
        torch.cuda.cudart().cudaProfilerStart()
        graph.replay()
        torch.cuda.synchronize()
        torch.cuda.cudart().cudaProfilerStop()


if __name__ == "__main__":
    main()
