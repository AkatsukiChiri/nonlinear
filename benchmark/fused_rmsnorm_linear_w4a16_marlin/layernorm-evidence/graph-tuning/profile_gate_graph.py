import torch
from benchmark.fused_rmsnorm_linear_w4a16_marlin.bench_layernorm import make_paths

with torch.inference_mode():
    torch.manual_seed(17)
    paths = make_paths(28672, 128, 4, 1, False)
    graphs = []
    for name in ("torch_ln_marlin", "ln_stable"):
        call = paths[name]
        for _ in range(12):
            call()
        torch.cuda.synchronize()
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph):
            result = call()
        graph.replay()
        torch.cuda.synchronize()
        graphs.append(graph)
    torch.cuda.cudart().cudaProfilerStart()
    for graph in graphs:
        graph.replay()
        torch.cuda.synchronize()
    torch.cuda.cudart().cudaProfilerStop()
