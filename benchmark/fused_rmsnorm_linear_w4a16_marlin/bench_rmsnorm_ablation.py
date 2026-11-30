"""Eager CUDA-event timing and separate Kineto kernel timing for RMSNorm ablations."""

from __future__ import annotations

import argparse
import csv
import itertools
import random
import statistics
from collections.abc import Callable
from pathlib import Path

import torch

from benchmark.fused_rmsnorm_linear_w4a16_marlin.baseline import make_native_marlin
from layers.fused_rmsnorm_linear_w4a16_marlin.layer import FusedRMSNormLinearW4A16Marlin
from layers.fused_rmsnorm_linear_w4a16_marlin.packing import _pack_awq

PathCall = Callable[[], torch.Tensor]


def measure_eager(paths: dict[str, PathCall], samples: int) -> dict[str, float]:
    timings: dict[str, list[float]] = {name: [] for name in paths}
    for path in paths.values():
        for _ in range(10):
            path()
    torch.cuda.synchronize()
    start = torch.cuda.Event(enable_timing=True)
    end = torch.cuda.Event(enable_timing=True)
    rng = random.Random(123)
    for _ in range(samples):
        for name in rng.sample(list(paths), len(paths)):
            start.record()
            paths[name]()
            end.record()
            end.synchronize()
            timings[name].append(start.elapsed_time(end) * 1e3)
    return {name: statistics.median(values) for name, values in timings.items()}


def measure_gpu(path: PathCall, samples: int) -> tuple[float, float]:
    torch.cuda.synchronize()
    with torch.profiler.profile(
        activities=[torch.profiler.ProfilerActivity.CPU, torch.profiler.ProfilerActivity.CUDA],
    ) as profile:
        for _ in range(samples):
            path()
            torch.cuda.current_stream().synchronize()
    kernels = [
        event for event in profile.events()
        if event.device_type == torch.autograd.DeviceType.CUDA
    ]
    if not kernels or len(kernels) % samples:
        raise RuntimeError("Expected a stable number of CUDA activities per invocation")
    return sum(event.device_time_total for event in kernels) / samples, len(kernels) / samples


def make_paths(out_dim: int, stripe: int, batch: int) -> dict[str, PathCall]:
    from vllm.model_executor.layers.layernorm import RMSNorm
    from vllm.model_executor.layers.quantization.utils.marlin_utils import apply_awq_marlin_linear
    from vllm.scalar_type import scalar_types

    k = 4096
    w = torch.randint(0, 16, (k, out_dim), device="cuda", dtype=torch.uint8)
    z = torch.full((k // 128, out_dim), 8, device="cuda", dtype=torch.uint8)
    scales = torch.rand(z.shape, device="cuda", dtype=torch.float16) / 256
    gamma = torch.rand(k, device="cuda", dtype=torch.float16)
    x = torch.randn(batch, k, device="cuda", dtype=torch.float16)
    qweight = _pack_awq(w)
    qzeros = _pack_awq(z)
    native = make_native_marlin(qweight, qzeros, scales, 128)
    norm = RMSNorm(k, eps=1e-5, dtype=torch.float16).cuda()
    norm.weight.copy_(gamma)

    def vllm() -> torch.Tensor:
        return apply_awq_marlin_linear(
            input=norm(x), weight=native[0], weight_scale=native[1],
            weight_zp=native[2], g_idx=native[3], g_idx_sort_indices=native[4],
            workspace=native[5], quant_type=scalar_types.uint4,
            output_size_per_partition=out_dim, input_size_per_partition=k,
        )

    def bind(layer: FusedRMSNormLinearW4A16Marlin, vector: bool) -> PathCall:
        def call() -> torch.Tensor:
            return layer(x, vector_stats=vector)
        return call

    paths: dict[str, PathCall] = {"vllm": vllm}
    for split in (1, 4):
        layer = FusedRMSNormLinearW4A16Marlin(
            qweight, qzeros, scales, gamma, 1e-5, dynamic_batch=batch,
            stripe_n=stripe, split_k=split,
        )
        paths[f"tc_k{split}"] = bind(layer, False)
        paths[f"vector_k{split}"] = bind(layer, True)

    reference = vllm().float()
    for name, path in paths.items():
        torch.testing.assert_close(path().float(), reference, atol=2e-3, rtol=1e-2, msg=name)
    return paths


@torch.inference_mode()
def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--csv", type=Path, required=True)
    parser.add_argument("--samples", type=int, default=100)
    parser.add_argument("--profile-samples", type=int, default=40)
    args = parser.parse_args()
    if min(args.samples, args.profile_samples) < 1:
        parser.error("sample counts must be positive")
    shapes = (
        ("llama2-qkv", 12288, 128), ("llama2-gate-up", 22016, 128),
        ("llama31-qkv", 6144, 64), ("llama31-gate-up", 28672, 128),
    )
    torch.manual_seed(42)
    with args.csv.open("x", newline="") as file:
        writer = csv.writer(file)
        writer.writerow((
            "shape", "batch", "tile_n", "path", "eager_p50_us", "gpu_kernel_mean_us",
            "kernels_per_call",
        ))
        for (name, n, stripe), batch in itertools.product(shapes, (1, 4)):
            paths = make_paths(n, stripe, batch)
            eager = measure_eager(paths, args.samples)
            for path, call in paths.items():
                gpu_us, count = measure_gpu(call, args.profile_samples)
                writer.writerow((name, batch, stripe, path, eager[path], gpu_us, count))
            file.flush()
            print(f"{name} BS {batch}: done", flush=True)


if __name__ == "__main__":
    main()
