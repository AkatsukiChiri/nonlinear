"""Compare OPT-6.7B LayerNorm projection candidates with shared prepared inputs."""

import argparse
import csv
from functools import partial
import importlib.util
from pathlib import Path
import sys
from types import ModuleType

import torch
from torch.nn import functional as F

from benchmark.fused_rmsnorm_linear_w4a16_marlin.baseline import make_native_marlin
from benchmark.fused_rmsnorm_linear_w4a16_marlin.bench_layernorm import measure_graph
from benchmark.fused_rmsnorm_linear_w4a16_marlin.bench_rmsnorm_ablation import measure_eager
from layers.fused_rmsnorm_linear_w4a16_marlin.layernorm import FusedLayerNormLinearW4A16Marlin
from layers.fused_rmsnorm_linear_w4a16_marlin.packing import _pack_awq


def load_extension(directory: Path) -> ModuleType:
    path = directory / "nonlinear_w4a16_marlin_sentinel.so"
    specification = importlib.util.spec_from_file_location(path.stem, path)
    assert specification is not None and specification.loader is not None
    module = importlib.util.module_from_spec(specification)
    specification.loader.exec_module(module)
    return module


@torch.inference_mode()
def main() -> None:
    from vllm.model_executor.layers.quantization.utils.marlin_utils import apply_awq_marlin_linear
    from vllm.scalar_type import scalar_types

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("control", type=Path)
    parser.add_argument("csv", type=Path)
    parser.add_argument("candidates", type=Path, nargs="+")
    parser.add_argument("--split", type=int, default=16)
    parser.add_argument("--alternate-split", type=int)
    parser.add_argument("--interleaved-w4", action="store_true")
    parser.add_argument("--split-local-w4", action="store_true")
    parser.add_argument("--alternate-stripe", type=int)
    parser.add_argument("--graph-repeats", type=int, default=0)
    args = parser.parse_args()
    if args.alternate_stripe is not None:
        from layers.fused_rmsnorm_linear_w4a16_marlin import layer as base_layer

        trial_packing = args.candidates[0] / "packing.py"
        specification = importlib.util.spec_from_file_location("opt_trial_packing", trial_packing)
        assert specification is not None and specification.loader is not None
        module = importlib.util.module_from_spec(specification)
        sys.modules[specification.name] = module
        specification.loader.exec_module(module)
        base_layer.pack_awq_sentinel_fragment = module.pack_awq_sentinel_fragment
    extensions = {"control": load_extension(args.control)}
    extensions.update({path.name: load_extension(path) for path in args.candidates})
    with args.csv.open("x", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(("projection", "batch", "trial", "path", "eager_us", "graph_us", "split"))
        for projection, out_dim in (("qkv", 12288), ("fc1", 16384)):
            k, stripe, split = 4096, 256, args.split
            torch.manual_seed(17)
            codes = _pack_awq(torch.randint(16, (k, out_dim), device="cuda", dtype=torch.uint8))
            zeros = _pack_awq(torch.full((k // 128, out_dim), 8, device="cuda", dtype=torch.uint8))
            scales = torch.rand(k // 128, out_dim, device="cuda", dtype=torch.float16) / 512
            gamma = torch.randn(k, device="cuda", dtype=torch.float16)
            beta = torch.randn_like(gamma) / 8
            bias = torch.randn(out_dim, device="cuda", dtype=torch.float16) / 8
            native = make_native_marlin(codes, zeros, scales, 128)
            for batch in range(1, 5):
                layer = FusedLayerNormLinearW4A16Marlin(
                    codes, zeros, scales, gamma, beta, 1e-5, bias,
                    dynamic_batch=batch, stripe_n=stripe, split_k=split,
                )
                x = torch.randn(batch, k, device="cuda", dtype=torch.float16)

                def baseline() -> torch.Tensor:
                    return apply_awq_marlin_linear(
                        input=F.layer_norm(x, (k,), gamma, beta, layer.eps),
                        weight=native[0], weight_scale=native[1],
                        weight_zp=native[2], g_idx=native[3], g_idx_sort_indices=native[4],
                        workspace=native[5], quant_type=scalar_types.uint4,
                        output_size_per_partition=out_dim, input_size_per_partition=k, bias=bias,
                    )

                paths = {"vllm": baseline}
                alternate_split = args.alternate_split or split
                alternate_stripe = args.alternate_stripe or stripe
                alternate_layer = layer
                if alternate_stripe != stripe:
                    alternate_layer = FusedLayerNormLinearW4A16Marlin(
                        codes, zeros, scales, gamma, beta, 1e-5, bias,
                        dynamic_batch=batch, stripe_n=alternate_stripe, split_k=split,
                    )
                alternate_weight = alternate_layer.qweight
                if args.interleaved_w4:
                    # [N16 tile, B half, lane, bytes] -> [N16 tile, lane, B half, bytes].
                    alternate_weight = (
                        alternate_weight.view(-1, 2, 32, 2)
                        .transpose(1, 2).contiguous().view_as(alternate_weight)
                    )
                if args.split_local_w4:
                    stripe_bytes = 64 * alternate_stripe // 2
                    stripes = alternate_layer.qweight.numel() // (k // 64 * stripe_bytes)
                    alternate_weight = (
                        alternate_weight.view(split, k // 64 // split, stripes, stripe_bytes)
                        .transpose(1, 2).contiguous().view_as(alternate_weight)
                    )
                alternate_workspace = alternate_layer.workspace
                if alternate_split > split:
                    entries = alternate_workspace.numel() * alternate_split // split
                    alternate_workspace = alternate_workspace.new_empty(entries)
                split_by_path = {"vllm": split}
                for name, extension in extensions.items():
                    is_control = name == "control"
                    plan = layer if is_control else alternate_layer
                    split_by_path[name] = split if is_control else alternate_split
                    paths[name] = partial(extension.prepare_layernorm_decode(
                        plan.gamma, plan.qweight if is_control else alternate_weight,
                        plan.zeros, plan.scales, out_dim, plan.stripe_n, plan.eps,
                        plan.workspace if is_control else alternate_workspace, plan.locks,
                        batch, split_by_path[name], False,
                        plan.mean_correction, plan.affine_offset,
                    ), x)
                control = paths["control"]()
                torch.testing.assert_close(control, baseline(), atol=3e-3, rtol=5e-3)
                for name in extensions.keys() - {"control"}:
                    candidate = paths[name]()
                    if alternate_stripe != stripe:
                        torch.testing.assert_close(candidate, baseline(), atol=3e-3, rtol=5e-3)
                    else:
                        tolerance = 0 if split_by_path[name] == split else 1e-3
                        torch.testing.assert_close(
                            candidate, control, atol=tolerance, rtol=tolerance,
                        )
                for trial in range(1, 4):
                    eager = measure_eager(paths, 250)
                    graph = (
                        measure_graph(paths, 100, args.graph_repeats)
                        if args.graph_repeats else {}
                    )
                    for name in paths:
                        writer.writerow((
                            projection, batch, trial, name, eager[name],
                            graph.get(name), split_by_path[name],
                        ))
                handle.flush()
                print(f"{projection} BS={batch} split-K={split}: done", flush=True)


if __name__ == "__main__":
    main()
