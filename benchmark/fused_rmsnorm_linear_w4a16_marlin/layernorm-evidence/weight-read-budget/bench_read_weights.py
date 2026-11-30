"""Measure a packed-weight streaming reference and the full projection."""

import argparse
import csv
from functools import partial
from pathlib import Path

import torch
from torch.nn import functional as F
from torch.utils.cpp_extension import load

from benchmark.fused_rmsnorm_linear_w4a16_marlin.baseline import make_native_marlin
from benchmark.fused_rmsnorm_linear_w4a16_marlin.bench_layernorm import measure_graph
from benchmark.fused_rmsnorm_linear_w4a16_marlin.bench_rmsnorm_ablation import measure_eager
from layers.fused_rmsnorm_linear_w4a16_marlin.layernorm import FusedLayerNormLinearW4A16Marlin
from layers.fused_rmsnorm_linear_w4a16_marlin.packing import _pack_awq


# The order of CTA/warp checksums differs; XOR across the full array is invariant.
def reduce_checksum(values: torch.Tensor) -> torch.Tensor:
    while values.numel() > 1:
        if values.numel() % 2:
            values = F.pad(values, (0, 1))
        values = values[::2].bitwise_xor(values[1::2])
    return values


@torch.inference_mode()
def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--csv", type=Path, required=True)
    parser.add_argument(
        "--projection", choices=("gate-up", "qkv", "opt-qkv", "opt-fc1"),
        default="gate-up",
    )
    parser.add_argument("--profile", action="store_true")
    args = parser.parse_args()
    from vllm.model_executor.layers.quantization.utils.marlin_utils import apply_awq_marlin_linear
    from vllm.scalar_type import scalar_types

    probe = load(
        name="nonlinear_read_gate_weights",
        sources=[str(Path(__file__).with_name(name))
                 for name in ("read_weights.cu", "read_weights_binding.cpp")],
        extra_cuda_cflags=["-O3"],
    )
    k = 4096
    shapes = {
        "gate-up": ((28672, 2), (22016, 4)),
        "qkv": ((12288, 16),),
        "opt-qkv": ((12288, 16),),
        "opt-fc1": ((16384, 16),),
    }[args.projection]
    use_bias = args.projection.startswith("opt-")
    statistics = "stable" if args.projection == "gate-up" else "tensor_core"
    with args.csv.open("x", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(("out_dim", "batch", "split", "weight_bytes", "path", "eager_us", "graph_us"))
        for n, split in shapes:
            torch.manual_seed(17)
            codes = _pack_awq(torch.randint(16, (k, n), device="cuda", dtype=torch.uint8))
            zeros = _pack_awq(torch.full((k // 128, n), 8, device="cuda", dtype=torch.uint8))
            scales = torch.rand(k // 128, n, device="cuda", dtype=torch.float16) / 512
            gamma = torch.randn(k, device="cuda", dtype=torch.float16)
            beta = torch.randn_like(gamma) / 8
            bias = torch.randn(n, device="cuda", dtype=torch.float16) / 8 if use_bias else None
            native = make_native_marlin(codes, zeros, scales, 128)
            for batch in (1, 2, 3, 4):
                x = torch.randn(batch, k, device="cuda", dtype=torch.float16)
                layer = FusedLayerNormLinearW4A16Marlin(
                    codes, zeros, scales, gamma, beta, 1e-5, bias, dynamic_batch=batch,
                    stripe_n=256, split_k=split,
                )
                weights = layer.qweight
                stripes = weights.size(1) * 2 // 256
                checksum = torch.empty(stripes * split * 8, device="cuda", dtype=torch.int32)
                split_read = partial(probe.read_weights, weights, checksum, split, True)
                linear_read = partial(probe.read_weights, weights, checksum, split, False)
                split_read()
                split_checksum = checksum.clone()
                linear_read()
                expected_checksum = reduce_checksum(weights.view(torch.int32).flatten())
                torch.testing.assert_close(reduce_checksum(checksum), expected_checksum)
                torch.testing.assert_close(reduce_checksum(split_checksum), expected_checksum)

                def baseline() -> torch.Tensor:
                    normalized = F.layer_norm(x, (k,), gamma, beta, 1e-5)
                    return apply_awq_marlin_linear(
                        input=normalized, weight=native[0], weight_scale=native[1],
                        weight_zp=native[2], g_idx=native[3], g_idx_sort_indices=native[4],
                        workspace=native[5], quant_type=scalar_types.uint4,
                        output_size_per_partition=n, input_size_per_partition=k, bias=bias,
                    )

                paths = {
                    "baseline": baseline,
                    "fused": partial(layer.prepare_decode(statistics=statistics), x),
                    "linear_read": linear_read,
                    "stripe_read": split_read,
                }
                torch.testing.assert_close(paths["fused"](), baseline(), atol=3e-3, rtol=5e-3)
                if args.profile:
                    if batch == 1:
                        graphs = []
                        for call in (linear_read, split_read):
                            graph = torch.cuda.CUDAGraph()
                            with torch.cuda.graph(graph):
                                call()
                            graphs.append(graph)
                        torch.cuda.synchronize()
                        torch.cuda.cudart().cudaProfilerStart()
                        for graph in graphs:
                            graph.replay()
                            torch.cuda.synchronize()
                        torch.cuda.cudart().cudaProfilerStop()
                        return
                else:
                    eager = measure_eager(paths, 120)
                    graph = measure_graph(paths, 100, 32)
                    for name in paths:
                        writer.writerow((n, batch, split, weights.numel(), name, eager[name], graph[name]))
                    handle.flush()
                    print(f"N={n} BS={batch} split-K={split}: done", flush=True)


if __name__ == "__main__":
    main()
