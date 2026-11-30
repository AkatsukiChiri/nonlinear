"""Single-layer eager and GPU kernel timing for W4A16 LayerNorm decode."""

from __future__ import annotations

import argparse
import csv
import itertools
from collections.abc import Callable
from pathlib import Path

import torch
from torch.nn import functional as F

from benchmark.fused_rmsnorm_linear_w4a16_marlin.baseline import make_native_marlin
from benchmark.fused_rmsnorm_linear_w4a16_marlin.bench_rmsnorm_ablation import (
    PathCall,
    measure_eager,
    measure_gpu,
)
from layers.fused_rmsnorm_linear_w4a16_marlin.layer import FusedRMSNormLinearW4A16Marlin
from layers.fused_rmsnorm_linear_w4a16_marlin.layernorm import FusedLayerNormLinearW4A16Marlin
from layers.fused_rmsnorm_linear_w4a16_marlin.packing import _pack_awq


def measure_graph(
    paths: dict[str, PathCall], samples: int, repeats: int,
) -> dict[str, float]:
    """Time warm serial replay, reporting microseconds per captured call."""
    graphs: dict[str, torch.cuda.CUDAGraph] = {}
    for name, call in paths.items():
        expected = call()
        torch.cuda.synchronize()
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph):
            for _ in range(repeats):
                captured = call()
        graph.replay()
        torch.cuda.synchronize()
        torch.testing.assert_close(captured, expected, atol=0, rtol=0)
        graphs[name] = graph

    return {
        name: value / repeats
        for name, value in measure_eager(
            {name: graph.replay for name, graph in graphs.items()}, samples
        ).items()
    }


def make_paths(
    out_dim: int, stripe: int, batch: int, split: int, linear_bias: bool,
    *, prepared: bool = False, full_width: bool = False,
) -> dict[str, PathCall]:
    from vllm.model_executor.layers.quantization.utils.marlin_utils import apply_awq_marlin_linear
    from vllm.scalar_type import scalar_types

    k = 4096
    codes = torch.randint(0, 16, (k, out_dim), device="cuda", dtype=torch.uint8)
    zeros = torch.full((k // 128, out_dim), 8, device="cuda", dtype=torch.uint8)
    scales = torch.rand(zeros.shape, device="cuda", dtype=torch.float16) / 512
    gamma = torch.randn(k, device="cuda", dtype=torch.float16)
    beta = torch.randn_like(gamma) / 8
    bias = torch.randn(out_dim, device="cuda", dtype=torch.float16) / 8 if linear_bias else None
    x = torch.randn(batch, k, device="cuda", dtype=torch.float16)
    eps = 1e-5
    qweight, qzeros = _pack_awq(codes), _pack_awq(zeros)
    native = make_native_marlin(qweight, qzeros, scales, 128)
    ln = FusedLayerNormLinearW4A16Marlin(
        qweight, qzeros, scales, gamma, beta, eps, bias,
        stripe_n=stripe, dynamic_batch=batch, split_k=split, full_width=full_width,
    )

    def baseline() -> torch.Tensor:
        normalized = F.layer_norm(x, (k,), gamma, beta, eps)
        return apply_awq_marlin_linear(
            input=normalized, weight=native[0], weight_scale=native[1],
            weight_zp=native[2], g_idx=native[3], g_idx_sort_indices=native[4],
            workspace=native[5], quant_type=scalar_types.uint4,
            output_size_per_partition=out_dim, input_size_per_partition=k, bias=bias,
        )

    if full_width:
        launch = ln.prepare_decode() if prepared else ln

        def layernorm_split_vector() -> torch.Tensor:
            return launch(x)

        torch.testing.assert_close(
            layernorm_split_vector().float(), baseline().float(), atol=3e-3, rtol=5e-3,
        )
        return {"torch_ln_marlin": baseline, "ln_split_vector": layernorm_split_vector}

    stable_call = ln.prepare_decode() if prepared else None
    tc_call = ln.prepare_decode(statistics="tensor_core") if prepared else None

    def layernorm_stable() -> torch.Tensor:
        return stable_call(x) if stable_call is not None else ln(x, statistics="stable")

    def layernorm_tc() -> torch.Tensor:
        return tc_call(x) if tc_call is not None else ln(x, statistics="tensor_core")

    reference = baseline().float()
    paths: dict[str, Callable[[], torch.Tensor]] = {
        "torch_ln_marlin": baseline,
        "ln_stable": layernorm_stable,
        "ln_tensor_core": layernorm_tc,
    }
    if stripe <= 128:
        rms = FusedRMSNormLinearW4A16Marlin(
            qweight, qzeros, scales, gamma, eps, bias,
            stripe_n=stripe, dynamic_batch=batch, split_k=split,
        )

        def rmsnorm_tc() -> torch.Tensor:
            return rms(x)

        paths["rms_tensor_core"] = rmsnorm_tc
    for mode in ("ln_stable", "ln_tensor_core"):
        torch.testing.assert_close(paths[mode]().float(), reference, atol=3e-3, rtol=5e-3)
    return paths


@torch.inference_mode()
def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--csv", type=Path, required=True)
    parser.add_argument("--samples", type=int, default=100)
    parser.add_argument("--profile-samples", type=int, default=40)
    parser.add_argument("--linear-bias", action=argparse.BooleanOptionalAction)
    parser.add_argument("--model", choices=("llama2", "llama31", "opt-6.7b"), default="llama31")
    parser.add_argument("--projection", choices=("qkv", "gate-up", "fc1"))
    parser.add_argument("--stripes", type=int, nargs="+", choices=(32, 64, 128, 256))
    parser.add_argument("--batches", type=int, nargs="+", choices=range(1, 5), default=(1, 4))
    parser.add_argument("--splits", type=int, nargs="+", choices=(1, 2, 4, 8, 16), default=(1, 4))
    parser.add_argument(
        "--pair", choices=("stable", "tensor_core", "split_vector"),
        help="Time the independent LayerNorm baseline and only the selected fusion mode",
    )
    parser.add_argument(
        "--graph-repeats", type=int, default=0,
        help="Also time serial CUDA Graph replay with this many calls per graph",
    )
    parser.add_argument("--prepared", action="store_true",
                        help="Measure the pre-bound fixed-BS LayerNorm callable")
    args = parser.parse_args()
    if args.graph_repeats < 0:
        parser.error("--graph-repeats must be nonnegative")
    if min(args.samples, args.profile_samples) < 1:
        parser.error("sample counts must be positive")
    full_width = args.pair == "split_vector"
    if full_width:
        wide_tile = args.stripes == [256] and args.splits == [16]
        narrow_qkv = args.projection == "qkv" and args.stripes == [128] and args.splits == [4]
        if args.model != "opt-6.7b" or not (wide_tile or narrow_qkv):
            parser.error("split_vector requires OPT-6.7B N256/K16 or QKV N128/K4")
    model_shapes = {
        "llama2": (("qkv", 12288, 128), ("gate-up", 22016, 128)),
        "llama31": (("qkv", 6144, 64), ("gate-up", 28672, 128)),
        "opt-6.7b": (("qkv", 12288, 128), ("fc1", 16384, 128)),
    }
    linear_bias = args.linear_bias if args.linear_bias is not None else args.model == "opt-6.7b"
    layouts = [
        (f"{args.model}-{name}", n, stripe)
        for name, n, default_stripe in model_shapes[args.model]
        if args.projection is None or name == args.projection
        for stripe in args.stripes or (default_stripe,)
    ]
    if not layouts:
        parser.error(f"{args.model} has no {args.projection} projection in this benchmark")
    with args.csv.open("x", newline="") as file:
        writer = csv.writer(file)
        fields = (
            "shape", "batch", "tile_n", "split_k", "linear_bias", "path",
            "eager_p50_us", "gpu_kernel_mean_us", "kernels_per_call",
        )
        if args.graph_repeats:
            fields += ("graph_calls", "graph_p50_us_per_call")
        writer.writerow(fields)
        for (name, n, stripe), batch, split in itertools.product(layouts, args.batches, args.splits):
            torch.manual_seed(17)
            paths = make_paths(
                n, stripe, batch, split, linear_bias, prepared=args.prepared, full_width=full_width,
            )
            if args.pair is not None:
                names = ("torch_ln_marlin", f"ln_{args.pair}")
                paths = {mode: paths[mode] for mode in names}
            eager = measure_eager(paths, args.samples)
            graph = measure_graph(paths, args.samples, args.graph_repeats) if args.graph_repeats else {}
            for mode, call in paths.items():
                gpu_us, count = measure_gpu(call, args.profile_samples)
                row = (name, batch, stripe, split, linear_bias, mode,
                       eager[mode], gpu_us, count)
                if graph:
                    row += (args.graph_repeats, graph[mode])
                writer.writerow(row)
            file.flush()
            print(f"{name} BS={batch} N={stripe} split-K={split}: done", flush=True)


if __name__ == "__main__":
    main()
