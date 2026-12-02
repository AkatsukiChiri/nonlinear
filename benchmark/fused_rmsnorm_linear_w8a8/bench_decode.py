"""Compare eager RMSNorm + Linear decode with inline and up-front quantization."""

from __future__ import annotations

import argparse
import csv
import importlib.metadata
import json
import statistics
from collections.abc import Callable
from functools import partial
from pathlib import Path

import torch
from safetensors import safe_open

from benchmark.fused_rmsnorm_linear_w4a16_marlin.baseline import make_native_marlin
from layers.fused_rmsnorm_linear_w4a16_marlin.layer import FusedRMSNormLinearW4A16Marlin
from layers.fused_rmsnorm_linear_w4a16_marlin.packing import quantize_weight_to_awq_groupwise
from layers.fused_rmsnorm_linear_w8a8 import (
    compact_w8a8_weight,
    fused_w8a8,
    fused_w8a8_prequantized,
    make_workspace,
    pack_w8a8_weight,
    quantize_w8a8,
)

GROUPS = {
    "qkv": ("input_layernorm", ("self_attn.q_proj", "self_attn.k_proj", "self_attn.v_proj")),
    "gate_up": ("post_attention_layernorm", ("mlp.gate_proj", "mlp.up_proj")),
}


def read_projection(
    model: Path, layer: int, projection: str,
) -> tuple[torch.Tensor, torch.Tensor]:
    index = json.loads((model / "model.safetensors.index.json").read_text())["weight_map"]
    norm, names = GROUPS[projection]
    prefix = f"model.layers.{layer}."

    def read(name: str) -> torch.Tensor:
        name = prefix + name + ".weight"
        with safe_open(model / index[name], framework="pt", device="cpu") as shard:
            return shard.get_tensor(name).cuda().half()

    return torch.cat([read(name) for name in names]), read(norm)


def measure(
    paths: dict[str, Callable[[], torch.Tensor]], warmup: int, samples: int,
) -> dict[str, float]:
    for fn in paths.values():
        for _ in range(warmup):
            fn()
    torch.cuda.synchronize()
    start, end = (torch.cuda.Event(enable_timing=True) for _ in range(2))
    timings: dict[str, list[float]] = {name: [] for name in paths}
    names = list(paths)
    for index in range(samples):
        offset = index % len(names)
        order = names[offset:] + names[:offset]
        if (index // len(names)) % 2:
            order.reverse()
        for name in order:
            start.record()
            paths[name]()
            end.record()
            end.synchronize()
            timings[name].append(start.elapsed_time(end) * 1000)
    results = {name: statistics.median(values) for name, values in timings.items()}
    results["online_over_supplied_us"] = statistics.median(
        actual - supplied for actual, supplied in
        zip(timings["w8_online_us"], timings["w8_supplied_token_us"])
    )
    for mode in ("offline", "online"):
        results[f"prequant_minus_inline_{mode}_us"] = statistics.median(
            prequant - inline for prequant, inline in
            zip(timings[f"w8_prequant_{mode}_us"], timings[f"w8_{mode}_us"])
        )
    return results


@torch.inference_mode()
def benchmark_projection(
    args: argparse.Namespace, projection: str, eps: float,
) -> list[dict[str, str | int | float]]:
    from vllm import _custom_ops as ops
    from vllm.model_executor.layers.quantization.utils.marlin_utils import apply_awq_marlin_linear
    from vllm.scalar_type import scalar_types

    weights, gamma = read_projection(args.model, args.layer, projection)
    width, hidden = weights.shape
    w4, zeros, scales = quantize_weight_to_awq_groupwise(weights)
    native = make_native_marlin(w4, zeros, scales, 128)
    folded = weights.float() * gamma.float()
    w8_scale = (folded.abs().amax().reshape(1) * (2.0 / 255.0)).clamp_min_(1e-8)
    w8 = (folded / w8_scale).round_().clamp_(-128, 127).to(torch.int8)
    w8_packed = w8 if args.w8_raw else pack_w8a8_weight(w8)
    w8_kernel_weight = w8_packed
    w8_weight_bytes = w8_packed.numel() * w8_packed.element_size()
    if args.w8_compact:
        w8_kernel_weight = compact_w8a8_weight(w8)
        w8_weight_bytes = (
            w8_kernel_weight.payload.numel()
            + w8_kernel_weight.offsets.numel() * w8_kernel_weight.offsets.element_size()
        )
    w8_splits = args.w8_splits
    if w8_splits is None:
        w8_splits = 4
        if not args.w8_raw and projection == "gate_up":
            w8_splits = 5 if args.w8_compact else 2
        w8_splits = min(w8_splits, (hidden + 63) // 64)
    del folded, weights

    rng = torch.Generator(device="cuda").manual_seed(42)
    calibration = torch.randn(256, hidden, dtype=torch.float16, device="cuda", generator=rng)
    calibrated = calibration.float().abs().amax().reshape(1) * (2.0 / 255.0)
    del calibration
    rows = []
    unit_gamma = torch.ones_like(gamma)
    for batch in args.batches:
        x = torch.randn(batch, hidden, dtype=torch.float16, device="cuda", generator=rng)
        row_scale = x.float().abs().amax(dim=-1) * (2.0 / 255.0)
        w4_stripe = args.w4_stripe or (64 if projection == "qkv" else 128)
        w4_splits = args.w4_splits
        if w4_splits is None:
            w4_splits = 4 if projection == "qkv" else (8 if batch <= 2 else 1)
        fused4 = FusedRMSNormLinearW4A16Marlin(
            w4, zeros, scales, gamma, eps, stripe_n=w4_stripe,
            dynamic_batch=batch, split_k=w4_splits,
        ).eval()
        workspace = (
            make_workspace(x, w8_kernel_weight, w8_splits) if w8_splits > 1 else None
        )
        run8 = partial(fused_w8a8, x, w8_kernel_weight, w8_scale, eps=eps,
                       split_k=w8_splits, workspace=workspace)
        norm_out = torch.empty_like(x)

        def prequantized(scale: torch.Tensor | None = None) -> torch.Tensor:
            codes, activation_scales = quantize_w8a8(x, scale)
            return fused_w8a8_prequantized(
                codes, w8_packed, w8_scale, activation_scales, output_dtype=x.dtype,
                eps=eps, split_k=w8_splits, workspace=workspace,
            )

        def vllm8() -> torch.Tensor:
            quantized, activation_scales = ops.rms_norm_dynamic_per_token_quant(
                x, unit_gamma, eps, torch.int8,
            )
            return ops.cutlass_scaled_mm(
                quantized, w8.T, activation_scales, w8_scale, x.dtype,
            )

        def vllm4() -> torch.Tensor:
            ops.rms_norm(norm_out, x, gamma, eps)
            return apply_awq_marlin_linear(
                input=norm_out, weight=native[0], weight_scale=native[1], weight_zp=native[2],
                g_idx=native[3], g_idx_sort_indices=native[4], workspace=native[5],
                quant_type=scalar_types.uint4, output_size_per_partition=width,
                input_size_per_partition=hidden,
            )

        paths = {
            "w8_offline_us": partial(run8, calibrated),
            "w8_online_us": run8,
            "w8_prequant_offline_us": partial(prequantized, calibrated),
            "w8_prequant_online_us": prequantized,
            "vllm_w8_us": vllm8,
            "w4_fused_us": partial(fused4, x),
            "vllm_w4_us": vllm4,
            "w8_supplied_token_us": partial(run8, row_scale),
        }
        outputs = {name: fn() for name, fn in paths.items()}
        assert all(
            out.shape == (batch, width) and out.isfinite().all().item()
            for out in outputs.values()
        )
        torch.testing.assert_close(
            outputs["w8_online_us"], outputs["w8_supplied_token_us"], atol=0, rtol=0,
        )
        for mode in ("offline", "online"):
            torch.testing.assert_close(
                outputs[f"w8_prequant_{mode}_us"], outputs[f"w8_{mode}_us"], atol=0, rtol=0,
            )
        w4_cosine = torch.nn.functional.cosine_similarity(
            outputs["w4_fused_us"].float(), outputs["vllm_w4_us"].float(),
        ).min().item()
        if w4_cosine < 0.999:
            raise RuntimeError(f"W4A16 fused and vLLM outputs disagree (cosine {w4_cosine})")
        row = {
            "model": args.model.name, "layer": args.layer, "projection": projection,
            "batch": batch, "hidden": hidden, "width": width, "w8_split_k": w8_splits,
            "w8_layout": "compact" if args.w8_compact else ("raw" if args.w8_raw else "packed"),
            "w4_split_k": w4_splits, "w4_stripe": w4_stripe,
            "vllm_version": importlib.metadata.version("vllm"),
            "vllm_w8_backend": "rms_norm_dynamic_per_token_quant+cutlass_scaled_mm",
            **measure(paths, args.warmup, args.samples),
            "w8_online_weight_bytes": w8_weight_bytes,
        }
        print(row, flush=True)
        rows.append(row)
    return rows


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", type=Path, required=True, help="dense Llama HF checkpoint")
    parser.add_argument("--csv", type=Path, required=True)
    parser.add_argument("--layer", type=int, default=0)
    parser.add_argument("--projections", nargs="+", choices=GROUPS, default=list(GROUPS))
    parser.add_argument("--batches", nargs="+", type=int, choices=range(1, 9), default=[1, 2, 3, 4])
    parser.add_argument("--w8-splits", type=int, help="override the per-projection W8 split-K")
    layouts = parser.add_mutually_exclusive_group()
    layouts.add_argument("--w8-raw", action="store_true", help="use the original W8 weight layout")
    layouts.add_argument("--w8-compact", action="store_true", help="use lossless compact W8 storage")
    parser.add_argument("--w4-splits", type=int)
    parser.add_argument("--w4-stripe", type=int, choices=[32, 64, 128])
    parser.add_argument("--warmup", type=int, default=30)
    parser.add_argument("--samples", type=int, default=200)
    args = parser.parse_args()
    if args.samples < 1 or args.warmup < 0 or args.layer < 0:
        parser.error("require samples > 0, warmup >= 0, and layer >= 0")
    if args.csv.exists():
        parser.error("CSV output already exists")
    eps = json.loads((args.model / "config.json").read_text())["rms_norm_eps"]
    with args.csv.open("x", newline="") as report:
        writer = None
        for projection in args.projections:
            rows = benchmark_projection(args, projection, eps)
            if writer is None:
                writer = csv.DictWriter(report, fieldnames=list(rows[0]))
                writer.writeheader()
            writer.writerows(rows)
            report.flush()


if __name__ == "__main__":
    main()
