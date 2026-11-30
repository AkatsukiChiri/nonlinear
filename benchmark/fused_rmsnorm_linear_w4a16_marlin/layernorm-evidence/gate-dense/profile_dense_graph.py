import torch
from benchmark.fused_rmsnorm_linear_w4a16_marlin.bench_layernorm import make_paths

with torch.inference_mode():
    graphs = []
    for stable_only in (False, True):
        torch.manual_seed(17)
        paths = make_paths(28672, 256, 4, 2, False, stable_only=stable_only)
        for _ in range(10):
            paths["ln_stable"]()
        torch.cuda.synchronize()
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph):
            output = paths["ln_stable"]()
        graph.replay()
        torch.cuda.synchronize()
        # Keep the inputs and graph-owned output alive for the profile.
        graphs.append((graph, paths, output))
    torch.cuda.cudart().cudaProfilerStart()
    for graph, _, _ in graphs:
        graph.replay()
        torch.cuda.synchronize()
    torch.cuda.cudart().cudaProfilerStop()
