"""Compare the W4A4 residual fusion with stock vLLM paths on RTX 3090."""

from __future__ import annotations

import argparse
import functools
import json
import statistics
from collections.abc import Callable
from pathlib import Path

import torch

from benchmark.fused_rmsnorm_linear_w4a16_marlin.baseline import make_native_marlin
from benchmark.fused_rmsnorm_linear_w8a8.bench_decode import GROUPS, read_projection
from layers.fused_rmsnorm_linear_w4a16_marlin.packing import _pack_awq
from layers.fused_rmsnorm_linear_w4a4 import fused_w4a4, make_workspace, pack_weight


def measure(
    calls: dict[str, tuple[Callable[[], object], Callable[[], None]]], samples: int,
) -> dict[str, float]:
    start, end = (torch.cuda.Event(enable_timing=True) for _ in range(2))
    timings: dict[str, list[float]] = {name: [] for name in calls}
    names = list(calls)
    for sample in range(samples + 20):
        offset = sample % len(names)
        order = names[offset:] + names[:offset]
        if (sample // len(names)) % 2:
            order.reverse()
        for name in order:
            call, reset = calls[name]
            reset()
            start.record()
            call()
            end.record()
            end.synchronize()
            if sample >= 20:
                timings[name].append(start.elapsed_time(end) * 1000)
    return {name: statistics.median(times) for name, times in timings.items()}


@torch.inference_mode()
def benchmark(
    model: Path, layer: int, projection: str, batches: list[int], splits: list[int], samples: int,
) -> list[dict[str, str | int | float]]:
    from vllm import _custom_ops as ops
    from vllm.model_executor.layers.quantization.utils.marlin_utils import apply_awq_marlin_linear
    from vllm.scalar_type import scalar_types

    weights, gamma = read_projection(model, layer, projection)
    eps = json.loads((model / "config.json").read_text())["rms_norm_eps"]
    width, hidden = weights.shape
    folded = weights.float() * gamma.float()
    del weights
    scales = (folded.abs().amax(dim=1) * (2 / 15)).clamp_min(1e-4).half().float()
    codes = (folded / scales[:, None]).round_().clamp_(-8, 7).to(torch.int8)
    del folded
    weight = pack_weight(codes)
    awq = _pack_awq((codes + 8).T)
    zeros = _pack_awq(torch.full(
        (hidden // 128, width), 8, device=weight.device, dtype=torch.int8,
    ))
    group_scales = scales.half().expand(hidden // 128, -1).contiguous()
    marlin = make_native_marlin(awq, zeros, group_scales, 128)
    unit = torch.ones_like(gamma)
    rng = torch.Generator(device="cuda").manual_seed(63)
    results = []
    for batch in batches:
        x = torch.randn(batch, hidden, dtype=torch.float16, device="cuda", generator=rng)
        skip = torch.randn(x.shape, dtype=x.dtype, device=x.device, generator=rng)
        x_buffer, skip_buffer = torch.empty_like(x), torch.empty_like(skip)

        def reset() -> None:
            x_buffer.copy_(x)
            skip_buffer.copy_(skip)

        def noop() -> None:
            pass

        def native_w4a16() -> torch.Tensor:
            ops.fused_add_rms_norm(x_buffer, skip_buffer, unit, eps)
            return apply_awq_marlin_linear(
                input=x_buffer, weight=marlin[0], weight_scale=marlin[1], weight_zp=marlin[2],
                g_idx=marlin[3], g_idx_sort_indices=marlin[4], workspace=marlin[5],
                quant_type=scalar_types.uint4, output_size_per_partition=width,
                input_size_per_partition=hidden,
            )

        def native_w8a8() -> torch.Tensor:
            q, sx = ops.rms_norm_dynamic_per_token_quant(
                x_buffer, unit, eps, torch.int8, residual=skip_buffer,
            )
            return ops.cutlass_scaled_mm(q, codes.T, sx, scales[:, None], x.dtype)

        calls = {
            "vllm_w4a16_us": (native_w4a16, reset),
            "vllm_w8a8_us": (native_w8a8, reset),
        }
        z = x + skip
        z32 = z.float()
        sx = (z32.abs().amax(dim=-1, keepdim=True) * (2 / 15)).clamp(1e-4, 1e4)
        q = (z32 / sx).round().clamp(-8, 7)
        w = codes.float() * scales[:, None]
        expected = (torch.nn.functional.rms_norm(q * sx, (hidden,), eps=eps) @ w.T).half()
        baseline = (torch.nn.functional.rms_norm(z32, (hidden,), eps=eps) @ w.T).half()
        reset()
        observed = native_w4a16()
        if torch.nn.functional.cosine_similarity(observed.float(), baseline.float()).min() < .9999:
            raise RuntimeError("The vLLM Marlin weights disagree with the matched reference")
        del w
        for split in splits:
            workspace = make_workspace(x, weight, split) if split > 1 else None
            projection_fn = functools.partial(
                fused_w4a4, x, weight, scales, residual=skip, split_k=split, workspace=workspace,
                eps=eps,
            )
            out, residual = projection_fn()
            torch.testing.assert_close(out, expected, atol=1e-3, rtol=1e-3)
            torch.testing.assert_close(residual, z, atol=0, rtol=0)
            calls[f"split_{split}_us"] = (projection_fn, noop)
        row = {"projection": projection, "batch": batch, "hidden": hidden, "width": width,
               **measure(calls, samples)}
        print(row, flush=True)
        results.append(row)
    return results


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--layer", type=int, default=0)
    parser.add_argument("--projections", nargs="+", choices=GROUPS, default=list(GROUPS))
    parser.add_argument("--batches", nargs="+", type=int, choices=range(1, 9), default=[1, 2, 3, 4])
    parser.add_argument("--splits", nargs="+", type=int, default=[2, 4, 8])
    parser.add_argument("--samples", type=int, default=200)
    args = parser.parse_args()
    if args.output.exists() or args.samples < 1:
        parser.error("Use a fresh output path and a positive sample count")
    import vllm

    rows = []
    for projection in args.projections:
        rows.extend(benchmark(args.model, args.layer, projection, args.batches,
                              args.splits, args.samples))
    with args.output.open("x") as handle:
        json.dump({"device": torch.cuda.get_device_name(), "vllm": vllm.__version__,
                   "cuda_graph": False, "model": str(args.model), "layer": args.layer,
                   "samples": args.samples, "rows": rows}, handle, indent=2)
        handle.write("\n")


if __name__ == "__main__":
    main()
