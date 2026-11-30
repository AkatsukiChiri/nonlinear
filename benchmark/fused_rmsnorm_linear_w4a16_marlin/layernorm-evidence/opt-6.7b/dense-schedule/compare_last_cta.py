"""Compare single-kernel LayerNorm statistics computed by the final CTA."""

import argparse
import csv
from functools import partial
import importlib.util
from pathlib import Path
from types import ModuleType

import torch
from torch.nn import functional as F

from benchmark.fused_rmsnorm_linear_w4a16_marlin.baseline import make_native_marlin
from benchmark.fused_rmsnorm_linear_w4a16_marlin.bench_layernorm import measure_graph
from benchmark.fused_rmsnorm_linear_w4a16_marlin.bench_rmsnorm_ablation import measure_eager
from layers.fused_rmsnorm_linear_w4a16_marlin.layernorm import FusedLayerNormLinearW4A16Marlin
from layers.fused_rmsnorm_linear_w4a16_marlin.packing import (
    _pack_awq,
    pack_awq_sentinel_fragment,
)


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
    parser.add_argument("--graph-repeats", type=int, default=0)
    parser.add_argument("--candidate-split", type=int, choices=(1, 4, 8, 12, 16), default=16)
    parser.add_argument("--candidate-stripe", type=int, default=256)
    parser.add_argument("--projection", choices=("qkv", "fc1"))
    parser.add_argument("--profile", action="store_true")
    parser.add_argument("--batches", type=int, nargs="+", choices=range(1, 5),
                        default=range(1, 5))
    args = parser.parse_args()
    extensions = {"control": load_extension(args.control)}
    extensions.update({folder.name: load_extension(folder) for folder in args.candidates})
    k, stripe, split = 4096, 256, 16
    eps = 1e-5
    with args.csv.open("x", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(("projection", "batch", "trial", "path", "eager_us", "graph_us", "split"))
        for projection, n in (("qkv", 12288), ("fc1", 16384)):
            if args.projection and projection != args.projection:
                continue
            torch.manual_seed(17)
            weight_codes = torch.randint(16, (k, n), device="cuda", dtype=torch.uint8)
            zero_codes = torch.full((k // 128, n), 8, device="cuda", dtype=torch.uint8)
            codes, zeros = _pack_awq(weight_codes), _pack_awq(zero_codes)
            scales = torch.rand(k // 128, n, device="cuda", dtype=torch.float16) / 512
            gamma = torch.randn(k, device="cuda", dtype=torch.float16)
            beta = torch.randn_like(gamma) / 8
            bias = torch.randn(n, device="cuda", dtype=torch.float16) / 8
            native = make_native_marlin(codes, zeros, scales, 128)
            dense = pack_awq_sentinel_fragment(
                codes, zeros, scales, stripe_n=stripe, reserved_columns=0,
            )
            alternate_dense = dense
            if args.candidate_stripe != stripe:
                alternate_dense = pack_awq_sentinel_fragment(
                    codes, zeros, scales, stripe_n=args.candidate_stripe, reserved_columns=0,
                )
            correction = torch.empty(n, device="cuda", dtype=torch.float32)
            for start in range(0, n, 1024):
                end = min(start + 1024, n)
                weight = (
                    (weight_codes[:, start:end].view(k // 128, 128, -1).half() -
                     zero_codes[:, None, start:end].half()) *
                    scales[:, None, start:end]
                ).view(k, -1).float()
                correction[start:end] = (weight * gamma.float()[:, None]).sum(dim=0)

            def baseline(value: torch.Tensor) -> torch.Tensor:
                return apply_awq_marlin_linear(
                    input=F.layer_norm(value, (k,), gamma, beta, eps),
                    weight=native[0], weight_scale=native[1],
                    weight_zp=native[2], g_idx=native[3], g_idx_sort_indices=native[4],
                    workspace=native[5], quant_type=scalar_types.uint4,
                    output_size_per_partition=n, input_size_per_partition=k, bias=bias,
                )

            for batch in args.batches:
                layer = FusedLayerNormLinearW4A16Marlin(
                    codes, zeros, scales, gamma, beta, eps, bias,
                    dynamic_batch=batch, stripe_n=stripe, split_k=split,
                )
                x = torch.randn(batch, k, device="cuda", dtype=torch.float16)
                dense_workspace = torch.empty(
                    split * batch * (n + 2 * (n // stripe)), device="cuda", dtype=torch.float32,
                )
                dense_locks = torch.zeros(n // stripe, device="cuda", dtype=torch.int32)
                alternate_workspace = dense_workspace
                alternate_locks = dense_locks
                if args.candidate_stripe != stripe:
                    alternate_workspace = dense_workspace.new_empty(
                        split * batch * (n + 2 * (n // args.candidate_stripe))
                    )
                    alternate_locks = dense_locks.new_zeros(n // args.candidate_stripe)
                launches = {}
                for name, extension in extensions.items():
                    uses_dense = name != "control"
                    alternate = name in ("schedule", "dense-wide-k8", "dense-n128", "dense-direct")
                    candidate_split = args.candidate_split if alternate else split
                    packing = (alternate_dense if alternate else dense) if uses_dense else layer
                    workspace = (alternate_workspace if alternate else dense_workspace)
                    locks = (alternate_locks if alternate else dense_locks)
                    launches[name] = extension.prepare_layernorm_decode(
                        gamma, packing.qweight, packing.zeros, packing.scales,
                        n, packing.stripe_n, eps, workspace if uses_dense else layer.workspace,
                        locks if uses_dense else layer.locks, batch, candidate_split, False,
                        layer.mean_correction if name == "control" else correction,
                        layer.affine_offset,
                    )
                unaligned = torch.empty(x.numel() + 1, device=x.device, dtype=x.dtype)
                unaligned = unaligned[1:].view_as(x)
                for value in (x, unaligned.copy_(x), torch.full_like(x, 2048)):
                    reference = baseline(value)
                    for launch in launches.values():
                        torch.testing.assert_close(
                            launch(value), reference, atol=3e-3, rtol=5e-3,
                        )
                assert not dense_locks.any().item() and not layer.locks.any().item()
                assert not alternate_locks.any().item()

                paths = {"vllm": partial(baseline, x)}
                paths.update({name: partial(launch, x) for name, launch in launches.items()})
                if args.profile:
                    selected = ("dense", "schedule")
                    for name in selected:
                        for _ in range(20):
                            paths[name]()
                    torch.cuda.synchronize()
                    start = torch.cuda.Event(enable_timing=True)
                    end = torch.cuda.Event(enable_timing=True)
                    torch.cuda.cudart().cudaProfilerStart()
                    for trial in range(30):
                        for name in selected[::1 if trial % 2 == 0 else -1]:
                            start.record()
                            with torch.cuda.nvtx.range(name):
                                paths[name]()
                            end.record()
                            end.synchronize()
                            writer.writerow((
                                projection, batch, trial, name,
                                start.elapsed_time(end) * 1e3, None,
                                args.candidate_split if name == "schedule" else split,
                            ))
                    torch.cuda.cudart().cudaProfilerStop()
                    return
                for trial in range(1, 4):
                    eager = measure_eager(paths, 250)
                    graph = (
                        measure_graph(paths, 100, args.graph_repeats)
                        if args.graph_repeats else {}
                    )
                    for name in paths:
                        writer.writerow((
                            projection, batch, trial, name, eager[name], graph.get(name),
                            args.candidate_split if name in ("schedule", "dense-wide-k8", "dense-n128", "dense-direct") else split,
                        ))
                handle.flush()
                print(f"{projection} BS={batch}: done", flush=True)


if __name__ == "__main__":
    main()
